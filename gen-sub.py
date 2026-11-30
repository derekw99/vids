#!/usr/bin/env python3
"""Burn transcript subtitles into a video; optionally replace the audio with TTS.

Usage:
    python3 gen-sub.py infile.mp4 infile_trans.txt
    python3 gen-sub.py -v infile.mp4 infile_trans.txt
    python3 gen-sub.py -v infile.mp4 infile_trans-en.txt

Always writes a video with subtitles at the bottom of the frame:
    infile-sub.mp4

With -v, also generates a male TTS track and replaces the original audio:
    infile-sub_ch.mp4   (Chinese transcript)
    infile-sub_en.mp4   (English transcript)

When a keyword is written as "English (中文)", the voice (if -v) reads the
English and the subtitle keeps both.

Each subtitle stays up for its own end time ([start --> end] cues) or a
reading-speed estimate, capped by --max-sub-seconds and the next cue, so it
does not linger through long silences.

Note: existing output .mp4/.srt files are overwritten without asking.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transcript as tr

SAMPLE_RATE = 22050
EN_VOICE = "Eddy (English (US))"
ZH_VOICE = "Eddy (Chinese (China mainland))"

# "seal script (篆书)" — drop the Chinese for TTS.
ZH_PAREN_RE = re.compile(r"\s*[\(（][\u4e00-\u9fff·•、\s]{1,40}[\)）]")
# "篆书 (seal script)" — drop the English for Chinese TTS.
EN_PAREN_RE = re.compile(
    r"([\u4e00-\u9fff]{1,20})\s*[\(（][A-Za-z][^\)）]{0,60}[\)）]"
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# On-screen time for a subtitle when the transcript has no end time:
# estimated from reading speed, clamped to [SUB_MIN_S, max_sub_seconds], and
# never past the next cue. Stops a line lingering through long silent stretches.
SUB_MIN_S = 1.2
SUB_MAX_S = 7.0
CJK_CHARS_PER_S = 4.5
LATIN_WORDS_PER_S = 2.8
SUB_PAD_S = 0.6


def probe_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        tr.die(f"ffprobe failed on {path}:\n{result.stderr}")
    try:
        return float(result.stdout.strip())
    except ValueError:
        tr.die(f"Could not read duration of {path}")


def looks_english(path: Path, cues: list[tr.Cue]) -> bool:
    if tr.is_english_transcript_name(path):
        return True
    cjk = 0
    latin = 0
    for cue in cues:
        cjk += len(CJK_RE.findall(cue.text))
        latin += len(re.findall(r"[A-Za-z]", cue.text))
    if cjk == 0 and latin == 0:
        return tr.is_english_transcript_name(path)
    return latin >= cjk


def subtitle_and_tts_text(text: str, english: bool, keywords: list[str], kw_en: dict[str, str]) -> tuple[str, str]:
    """Return (subtitle_text, tts_text)."""
    sub = text.strip()
    if english:
        # Ensure keywords still present as "English (中文)" if the transcript
        # already used that form; TTS drops the Chinese parenthetical.
        tts = ZH_PAREN_RE.sub("", sub)
        tts = re.sub(r"[ \t]{2,}", " ", tts).strip()
        return sub, tts

    # Chinese: optionally annotate keywords in the subtitle with English.
    if keywords:
        annotated = sub

        def annot_repl(match: re.Match[str]) -> str:
            zh = match.group(0)
            en = kw_en.get(tr.convert_script(zh, "simplified"), "")
            if not en or f"({en})" in match.string:
                return zh
            return f"{zh} ({en})"

        variants = sorted(
            {w for word in keywords for w in (word, tr.convert_script(word, "simplified")) if w},
            key=len,
            reverse=True,
        )
        if variants:
            pattern = "|".join(re.escape(v) for v in variants)
            annotated = re.sub(pattern, annot_repl, sub)
            annotated = re.sub(r"\)([\u4e00-\u9fff])", r") \1", annotated)
        sub = annotated
    tts = EN_PAREN_RE.sub(r"\1", sub)
    tts = re.sub(r"[ \t]{2,}", " ", tts).strip()
    return sub, tts


def estimate_display_seconds(text: str) -> float:
    cjk = len(CJK_RE.findall(text))
    words = len(re.findall(r"[A-Za-z0-9']+", text))
    return SUB_PAD_S + cjk / CJK_CHARS_PER_S + words / LATIN_WORDS_PER_S


def subtitle_end(
    start: float,
    end: float | None,
    next_start: float,
    text: str,
    max_seconds: float = SUB_MAX_S,
) -> float:
    """End time for one subtitle cue.

    Uses the transcript's own end time when present ([start --> end] lines),
    else a reading-speed estimate; clamps to [SUB_MIN_S, max_seconds] and to
    the next cue's start.
    """
    max_seconds = max(SUB_MIN_S, max_seconds)
    if end is not None and end > start:
        dur = end - start
    else:
        dur = estimate_display_seconds(text)
    dur = min(max(dur, SUB_MIN_S), max_seconds)
    out = start + dur
    if next_start > start:
        out = min(out, next_start)
    return max(out, start + 0.4)


def make_silence(path: Path, seconds: float) -> None:
    seconds = max(0.01, seconds)
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={SAMPLE_RATE}:cl=mono",
            "-t",
            f"{seconds:.4f}",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        tr.die(f"ffmpeg silence failed:\n{result.stderr}")


def tts_to_wav(text: str, voice: str, wav_path: Path) -> None:
    if not text.strip():
        make_silence(wav_path, 0.15)
        return
    aiff_path = wav_path.with_suffix(".aiff")
    cmd = ["say", "-v", voice, "-o", str(aiff_path), text]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=90
        )
    except subprocess.TimeoutExpired:
        print(f"  warning: say timed out on {text[:40]!r}; using silence", file=sys.stderr)
        make_silence(wav_path, 0.4)
        return
    if result.returncode != 0 or not aiff_path.exists():
        print(
            f"  warning: say failed ({result.stderr.strip() or result.returncode}); using silence",
            file=sys.stderr,
        )
        make_silence(wav_path, 0.4)
        return
    conv = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(aiff_path),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        capture_output=True,
        text=True,
    )
    aiff_path.unlink(missing_ok=True)
    if conv.returncode != 0:
        tr.die(f"ffmpeg could not convert TTS audio:\n{conv.stderr}")


def fit_wav(src: Path, dst: Path, max_seconds: float) -> None:
    """Speed up audio with atempo so it fits in max_seconds, if needed."""
    dur = probe_duration(src)
    if dur <= 0:
        shutil.copyfile(src, dst)
        return
    if dur <= max_seconds + 0.04 or max_seconds <= 0.05:
        shutil.copyfile(src, dst)
        return
    ratio = dur / max(max_seconds, 0.05)
    # atempo accepts 0.5–2.0; chain filters for larger speedups.
    tempos: list[float] = []
    remaining = ratio
    while remaining > 2.0 + 1e-6:
        tempos.append(2.0)
        remaining /= 2.0
    tempos.append(max(remaining, 1.01))
    filt = ",".join(f"atempo={t:.4f}" for t in tempos)
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-filter:a",
            filt,
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"  warning: atempo failed; using unstretched clip", file=sys.stderr)
        shutil.copyfile(src, dst)


def concat_wavs(paths: list[Path], outfile: Path) -> None:
    list_path = outfile.with_suffix(".concat.txt")
    lines = []
    for p in paths:
        escaped = str(p).replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            str(outfile),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        tr.die(f"ffmpeg concat failed:\n{result.stderr}")


def write_srt(cues_sub: list[tuple[float, float, str]], path: Path) -> None:
    blocks: list[str] = []
    for i, (start, end, text) in enumerate(cues_sub, start=1):
        if end <= start:
            end = start + 0.5
        blocks.append(
            f"{i}\n{tr.format_timestamp_ms(start)} --> {tr.format_timestamp_ms(end)}\n{text}\n"
        )
    path.write_text("\n".join(blocks) + "\n", encoding="utf-8")


def escape_subtitles_path(path: Path) -> str:
    """Escape a path for ffmpeg's subtitles= filter."""
    text = str(path)
    text = text.replace("\\", "\\\\")
    text = text.replace(":", r"\:")
    text = text.replace("'", r"\'")
    return text


def subtitle_force_style() -> str:
    # Alignment 2 = bottom-center. PingFang SC covers simplified Chinese on macOS.
    return (
        "Alignment=2,FontName=PingFang SC,FontSize=22,Bold=0,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H80000000,"
        "BorderStyle=1,Outline=2,Shadow=0,MarginV=40,MarginL=40,MarginR=40"
    )


def output_video_path(
    video: Path, replace_voice: bool, english: bool, override: Path | None
) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    if replace_voice:
        tag = "_en" if english else "_ch"
        return video.with_name(f"{video.stem}-sub{tag}{video.suffix}")
    return video.with_name(f"{video.stem}-sub{video.suffix}")


def render_video(
    video: Path,
    srt: Path,
    outfile: Path,
    duration: float,
    audio: Path | None,
) -> None:
    """Re-encode video with burned-in bottom subtitles; optional replacement audio."""
    vf = (
        f"subtitles='{escape_subtitles_path(srt)}'"
        f":force_style='{subtitle_force_style()}'"
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video),
    ]
    if audio is not None:
        cmd += ["-i", str(audio)]
    cmd += [
        "-t",
        f"{duration:.4f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
    ]
    if audio is not None:
        cmd += [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ]
    else:
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(video),
            ],
            capture_output=True,
            text=True,
        )
        if "audio" in (probe.stdout or ""):
            cmd += ["-c:a", "copy"]
        else:
            cmd += ["-an"]
    cmd.append(str(outfile))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Retry without a named font if libass cannot find PingFang SC.
        vf_plain = (
            f"subtitles='{escape_subtitles_path(srt)}'"
            ":force_style='Alignment=2,FontSize=22,Outline=2,Shadow=0,MarginV=40'"
        )
        cmd[cmd.index("-vf") + 1] = vf_plain
        result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tr.die(f"ffmpeg subtitle burn-in failed:\n{result.stderr}")


def load_keyword_map(md_path: Path | None) -> tuple[list[str], dict[str, str]]:
    # Import via file path because the module name contains a hyphen.
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "trans_to_eng", here / "trans-to-eng.py"
    )
    if spec is None or spec.loader is None:
        return [], {}
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keywords: list[str] = []
    kw_en: dict[str, str] = dict(mod.KEYWORD_EN)
    if md_path and md_path.exists():
        hints = tr.parse_hints(md_path)
        keywords = list(hints.keywords)
        for word in keywords:
            simple = tr.convert_script(word, "simplified")
            kw_en[simple] = mod.translate_keyword(word, kw_en)
    return keywords, kw_en


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Burn subtitles into infile-sub.mp4; with -v also replace audio (infile-sub_ch/_en.mp4)."
    )
    parser.add_argument("video", type=Path, help="Input video (e.g. infile.mp4)")
    parser.add_argument(
        "transcript",
        type=Path,
        help="Timestamped transcript (infile_trans.txt or infile_trans-en.txt)",
    )
    parser.add_argument(
        "-v",
        action="store_true",
        dest="replace_voice",
        help="Generate male TTS and replace the original audio track.",
    )
    parser.add_argument(
        "--md",
        type=Path,
        default=None,
        help="Sidecar markdown with Keywords (default: infile.md)",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="macOS 'say' voice name (default: Eddy, language-matched). Only used with -v.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output mp4 path (an existing file is overwritten)",
    )
    parser.add_argument(
        "--max-sub-seconds",
        type=float,
        default=SUB_MAX_S,
        help=f"Longest time one subtitle stays on screen (default {SUB_MAX_S:g}s).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    video = args.video.expanduser().resolve()
    transcript_path = args.transcript.expanduser().resolve()
    if not video.is_file():
        tr.die(f"Video not found: {video}")
    if not transcript_path.is_file():
        tr.die(f"Transcript not found: {transcript_path}")
    tr.which_or_die("ffmpeg", "Install it with: brew install ffmpeg")
    tr.which_or_die("ffprobe", "Install it with: brew install ffmpeg")
    if args.replace_voice:
        tr.which_or_die("say", "macOS say is required for TTS (-v)")

    cues = tr.parse_cues(transcript_path.read_text(encoding="utf-8"))
    if not cues:
        tr.die(f"No timestamped cues in {transcript_path}")

    english = looks_english(transcript_path, cues)
    outfile = output_video_path(video, args.replace_voice, english, args.output)
    srt_path = outfile.with_suffix(".srt")
    video_dur = probe_duration(video)
    md_path = (
        args.md.expanduser().resolve()
        if args.md
        else tr.find_sidecar_md(video, transcript_path)
    )
    keywords, kw_en = load_keyword_map(md_path)

    mode = "English" if english else "Chinese"
    extra = f", replacing audio with TTS" if args.replace_voice else ", original audio"
    print(f"{mode} subtitles{extra}", file=sys.stderr)
    if md_path:
        print(f"Keywords from {md_path}: {', '.join(keywords) or '(none)'}", file=sys.stderr)

    prepared: list[tuple[float, str, str]] = []
    cue_ends: list[float | None] = []
    for cue in cues:
        sub, tts = subtitle_and_tts_text(cue.text, english, keywords, kw_en)
        if sub:
            prepared.append((cue.start, sub, tts))
            cue_ends.append(cue.end)
    if not prepared:
        tr.die("Transcript has no spoken text")

    n = len(prepared)
    srt_cues: list[tuple[float, float, str]] = []
    for i, (start, sub, _tts) in enumerate(prepared):
        next_start = prepared[i + 1][0] if i + 1 < n else video_dur
        end = subtitle_end(start, cue_ends[i], next_start, sub, args.max_sub_seconds)
        srt_cues.append((start, end, sub))
    write_srt(srt_cues, srt_path)
    print(f"Wrote {srt_path}")

    aligned: Path | None = None
    with tempfile.TemporaryDirectory(prefix="gen-sub-") as tmp:
        tmp_path = Path(tmp)
        if args.replace_voice:
            voice = args.voice or (EN_VOICE if english else ZH_VOICE)
            print(f"  TTS voice={voice!r}", file=sys.stderr)
            pieces: list[Path] = []
            cursor = 0.0
            for i, (start, _sub, tts) in enumerate(prepared):
                next_start = prepared[i + 1][0] if i + 1 < n else video_dur
                if start > cursor + 0.01:
                    sil = tmp_path / f"sil_{i:04d}.wav"
                    make_silence(sil, start - cursor)
                    pieces.append(sil)
                    cursor = start
                elif start < cursor - 0.01:
                    start = cursor

                print(f"  TTS {i + 1}/{n} @ {tr.format_timestamp(start)}", file=sys.stderr)
                raw_wav = tmp_path / f"raw_{i:04d}.wav"
                fit = tmp_path / f"cue_{i:04d}.wav"
                tts_to_wav(tts, voice, raw_wav)
                available = max(0.2, next_start - start)
                fit_wav(raw_wav, fit, available)
                dur = probe_duration(fit)
                pieces.append(fit)
                cursor = start + dur

            if cursor < video_dur - 0.01:
                tail = tmp_path / "tail.wav"
                make_silence(tail, video_dur - cursor)
                pieces.append(tail)

            mixed = tmp_path / "dub.wav"
            concat_wavs(pieces, mixed)
            aligned = tmp_path / "dub_aligned.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(mixed),
                    "-t",
                    f"{video_dur:.4f}",
                    "-af",
                    f"apad=whole_dur={video_dur:.4f}",
                    "-c:a",
                    "pcm_s16le",
                    str(aligned),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        print("Burning subtitles into video ...", file=sys.stderr)
        render_video(video, srt_path, outfile, video_dur, aligned)

    print(f"Wrote {outfile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
