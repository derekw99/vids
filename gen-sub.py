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

Bilingual mode (Chinese above English, original audio kept, no TTS):
    python3 gen-sub.py infile.mp4 --zh chinese.txt --en english.txt
writes infile_sub-zh-en.mp4 plus infile_sub-zh-en.zh.srt, .en.srt and
.bilingual.srt. The two transcripts must have the same [HH:MM:SS] cues;
blank cues are skipped. Existing outputs are not overwritten unless
--overwrite is given, and the input video is never modified.

Note: existing output .mp4/.srt files are overwritten without asking.
"""

from __future__ import annotations

import argparse
import math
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
        "-nostdin",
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
    result = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        # Retry without a named font if libass cannot find PingFang SC.
        vf_plain = (
            f"subtitles='{escape_subtitles_path(srt)}'"
            ":force_style='Alignment=2,FontSize=22,Outline=2,Shadow=0,MarginV=40'"
        )
        cmd[cmd.index("-vf") + 1] = vf_plain
        result = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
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


# ---------------------------------------------------------------------------
# Bilingual mode: --zh CHINESE.txt --en ENGLISH.txt
# Burns Chinese (top) and English (bottom) into a new MP4 and keeps the
# original audio (stream copy). Writes zh / en / bilingual .srt sidecars.
# ---------------------------------------------------------------------------

BI_SUFFIX = "_sub-zh-en"
BI_ZH_WRAP = 24          # max display width units per Chinese line (CJK char = 1), zh size 100
BI_EN_WRAP = 46          # max characters per English line, en size 80
BI_MAX_LINES = 2         # lines per language per block; longer cues are split into sequential chunks
BI_CHUNK_MIN_S = 1.0     # do not split a cue into pieces shorter than this
BI_HOLD_MAX_S = 20.0     # hold a cue until the next one unless the gap is longer than this
BI_SILENCE_CAP_S = 12.0  # longest a cue lingers into a gap longer than BI_HOLD_MAX_S
BI_MIN_SHOW_S = 1.0      # try to keep a cue up at least this long
BI_FINAL_MIN_S = 3.0     # final cue with no trailing blank: at least this long (short phrase)
BI_FINAL_MAX_S = 12.0    # final cue with no trailing blank: at most this long
BI_FINAL_ENDS_FILE = Path.home() / ".vid-render-queue" / "final-ends.tsv"
BI_GAP_S = 0.08          # tiny gap before the next cue when extending a short one
ASS_FONT_CANDIDATES = [
    ("PingFang SC", None),
    ("Hiragino Sans GB", "/System/Library/Fonts/Hiragino Sans GB.ttc"),
    ("Heiti SC", "/System/Library/Fonts/STHeiti Medium.ttc"),
    ("Arial Unicode MS", "/Library/Fonts/Arial Unicode.ttf"),
]

BI_TS_RE = re.compile(
    r"^\[(\d{1,2}):(\d{2}):(\d{2})(?:[.,](\d{1,3}))?"
    r"(?:\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})(?:[.,](\d{1,3}))?)?\]\s?(.*)$"
)


def _bi_seconds(h: str, m: str, s: str, frac: str | None) -> float:
    value = int(h) * 3600 + int(m) * 60 + int(s)
    if frac:
        value += int(frac) / (10 ** len(frac))
    return float(value)


def bi_parse(path: Path) -> list[tuple[float, float | None, str, int]]:
    """Parse '[HH:MM:SS] text' lines, keeping blank cues. Returns (start, end, text, lineno)."""
    cues: list[tuple[float, float | None, str, int]] = []
    bad: list[str] = []
    text = path.read_text(encoding="utf-8-sig")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        m = BI_TS_RE.match(line)
        if not m:
            if cues and not line.startswith("["):
                # continuation line: append to the previous cue
                s, e, t, ln = cues[-1]
                cues[-1] = (s, e, (t + " " + line).strip(), ln)
            else:
                bad.append(f"  line {lineno}: {raw}")
            continue
        start = _bi_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
        end = _bi_seconds(m.group(5), m.group(6), m.group(7), m.group(8)) if m.group(5) else None
        cues.append((start, end, m.group(9).strip(), lineno))
    if bad:
        tr.die(f"{path.name}: {len(bad)} line(s) without a [HH:MM:SS] timestamp:\n" + "\n".join(bad[:10]))
    if not cues:
        tr.die(f"No timestamped cues in {path}")
    return cues


def bi_check_alignment(
    zh: list[tuple[float, float | None, str, int]],
    en: list[tuple[float, float | None, str, int]],
    zh_path: Path,
    en_path: Path,
) -> None:
    problems: list[str] = []
    if len(zh) != len(en):
        problems.append(f"cue counts differ: {zh_path.name} has {len(zh)}, {en_path.name} has {len(en)}")
    for i, (a, b) in enumerate(zip(zh, en), start=1):
        if abs(a[0] - b[0]) > 0.001:
            problems.append(
                f"cue {i}: {zh_path.name} line {a[3]} [{tr.format_timestamp(a[0])}] vs "
                f"{en_path.name} line {b[3]} [{tr.format_timestamp(b[0])}]"
            )
            if len(problems) >= 10:
                break
    for name, cues in ((zh_path.name, zh), (en_path.name, en)):
        for i in range(1, len(cues)):
            if cues[i][0] < cues[i - 1][0] - 0.001:
                problems.append(
                    f"{name}: cue {i + 1} (line {cues[i][3]}) goes back in time: "
                    f"[{tr.format_timestamp(cues[i - 1][0])}] -> [{tr.format_timestamp(cues[i][0])}]"
                )
                break
    if problems:
        tr.die("Chinese and English transcripts do not align:\n  " + "\n  ".join(problems))
    one_sided = [i for i, (a, b) in enumerate(zip(zh, en), start=1) if bool(a[2]) != bool(b[2])]
    if one_sided:
        print(
            f"  warning: {len(one_sided)} cue(s) blank in only one language (kept): "
            + ", ".join(map(str, one_sided[:10])),
            file=sys.stderr,
        )


def _join_zh(a: str, b: str) -> str:
    if not a:
        return b
    if not b:
        return a
    if a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum():
        return a + " " + b
    return a + b


def _join_en(a: str, b: str) -> str:
    if not a:
        return b
    if not b:
        return a
    return a + " " + b


def bi_floor_centisecond(seconds: float) -> float:
    """Latest ASS/SRT centisecond at or before seconds (never rounds past a cut)."""
    return math.floor(seconds * 100.0 + 1e-6) / 100.0


def bi_apply_hard_cap(events: list[dict], cap: float) -> tuple[list[dict], int]:
    """End every subtitle by cap. Keep late cues by folding them into the previous cue.

    If there is no previous cue, show the late cue for up to 0.1 s immediately
    before the cap. The cap is rounded down to a centisecond, the precision of ASS.
    """
    limit = bi_floor_centisecond(cap)
    limit_cs = int(round(limit * 100))
    out: list[dict] = []
    folded = 0
    if limit_cs <= 0:
        tr.die("The subtitle end cap must be at least 0.01 s after the start of the video.")

    def tiny_start() -> float:
        return max(0, limit_cs - 10) / 100.0

    for ev in events:
        ev["end"] = min(ev["end"], limit)
        start_cs = int(round(ev["start"] * 100))
        if ev["start"] >= limit or start_cs >= limit_cs:
            if out:
                prev = out[-1]
                prev["zh"] = _join_zh(prev["zh"], ev["zh"])
                prev["en"] = _join_en(prev["en"], ev["en"])
                prev["end"] = limit
                prev["hard_cap"] = limit
                folded += 1
                continue
            ev["start"] = tiny_start()
            ev["end"] = limit
        else:
            if ev["end"] <= ev["start"] or int(round(ev["end"] * 100)) <= start_cs:
                ev["end"] = limit
        ev["hard_cap"] = limit
        out.append(ev)
    return out, folded


def bi_build_events(
    zh: list[tuple[float, float | None, str, int]],
    en: list[tuple[float, float | None, str, int]],
    video_dur: float,
    max_seconds: float | None,
    end_at: float | None = None,
    final_end: float | None = None,
) -> tuple[list[dict], dict]:
    """Pair cues, drop blank ones, merge same-timestamp duplicates, compute end times."""
    stats = {"total": len(zh), "blank": 0, "merged_duplicates": 0, "extended_short": 0,
             "blank_ended": 0, "final_rule": ""}
    events: list[dict] = []
    # Timeline of every cue start (blank included) so a blank cue can end the previous subtitle.
    all_starts = [c[0] for c in zh]
    n = len(zh)
    for i in range(n):
        z, e = zh[i][2], en[i][2]
        if not z and not e:
            stats["blank"] += 1
            continue
        start = zh[i][0]
        # next cue start after this one (blank or not), and next non-blank cue start
        next_any = all_starts[i + 1] if i + 1 < n else video_dur
        next_text = video_dur
        for j in range(i + 1, n):
            if zh[j][2] or en[j][2]:
                next_text = zh[j][0]
                break
        explicit_end = zh[i][1] if zh[i][1] is not None else en[i][1]
        if events and abs(events[-1]["start"] - start) < 0.001:
            prev = events[-1]
            prev["zh"] = _join_zh(prev["zh"], z)
            prev["en"] = _join_en(prev["en"], e)
            prev["next_any"] = next_any
            prev["next_text"] = next_text
            prev["idx"] = i
            if explicit_end is not None:
                prev["explicit_end"] = explicit_end
            stats["merged_duplicates"] += 1
            continue
        events.append(
            {
                "start": start,
                "zh": z,
                "en": e,
                "next_any": next_any,
                "next_text": next_text,
                "explicit_end": explicit_end,
                "idx": i,
            }
        )

    # Timing: each cue stays up until the next displayed cue, so a sentence that is
    # still being spoken is not cut off by a reading-speed cap. Only when the gap to
    # the next cue is long (a pause, or the end of the video) is the cue capped, at
    # --max-sub-seconds if given, else BI_SILENCE_CAP_S (never below its reading time).
    hold_max = BI_HOLD_MAX_S
    silence_cap = max_seconds if max_seconds is not None else BI_SILENCE_CAP_S
    for k, ev in enumerate(events):
        start = ev["start"]
        limit = ev["next_text"]
        read = max(estimate_display_seconds(ev["zh"]), estimate_display_seconds(ev["en"]), SUB_MIN_S)
        if ev["explicit_end"] is not None and ev["explicit_end"] > start:
            end = ev["explicit_end"]
        elif limit > start and limit - start <= hold_max:
            end = limit
        else:
            end = start + max(read, silence_cap)
            if limit > start:
                end = min(end, limit)
        if limit > start:
            end = min(end, limit)
        if end - start < BI_MIN_SHOW_S and limit - start > end - start:
            end = min(limit, start + BI_MIN_SHOW_S)
            stats["extended_short"] += 1
        if end <= start:
            end = start + 0.5
        if video_dur > start:
            end = min(end, video_dur)
        ev["end"] = end

    # Blank cues as end markers.
    # (a) A mid-lecture cue whose next cue is blank, where that blank is followed by a
    #     long gap (> BI_HOLD_MAX_S until the next shown cue or the video end), ends at
    #     the blank. Short mid-lecture blanks keep the old behavior.
    # (b) The final cue ends at the first blank cue after it, if there is one.
    # In both cases the cue stays up at least BI_MIN_SHOW_S when there is room.
    def blank_after(ev):
        j = ev["idx"] + 1
        if j < n and not zh[j][2] and not en[j][2]:
            return zh[j][0]
        return None

    for k, ev in enumerate(events):
        start = ev["start"]
        b = blank_after(ev)
        if b is None or b <= start or ev["explicit_end"] is not None:
            continue
        if k < len(events) - 1:
            gap_after_blank = ev["next_text"] - b
            if gap_after_blank <= BI_HOLD_MAX_S:
                continue
        new_end = max(b, min(start + BI_MIN_SHOW_S, ev["end"]))
        if new_end < ev["end"]:
            ev["end"] = new_end
            stats["blank_ended"] += 1
            if k == len(events) - 1:
                stats["final_rule"] = "trailing blank"
        elif k == len(events) - 1:
            # Trailing blank is later than the default end: keep the default end for now,
            # then apply the text-length duration below.
            stats["final_rule"] = "late trailing blank"

    # (c) Final cue with no trailing blank: duration from text length,
    #     clamped to [BI_FINAL_MIN_S, BI_FINAL_MAX_S].
    if events and stats["final_rule"] in ("", "late trailing blank"):
        ev = events[-1]
        start = ev["start"]
        if stats["final_rule"] != "trailing blank" and ev["explicit_end"] is None:
            read = max(estimate_display_seconds(ev["zh"]), estimate_display_seconds(ev["en"]))
            dur = min(max(read, BI_FINAL_MIN_S), BI_FINAL_MAX_S)
            end = start + dur
            if video_dur > start:
                end = min(end, video_dur)
            if end < ev["end"]:
                ev["end"] = end
            stats["final_rule"] = "text length"
        elif not stats["final_rule"]:
            stats["final_rule"] = "unchanged"

    # (d) --end-at caps every subtitle end; later cues are preserved below.
    if end_at is not None:
        for ev in events:
            ev["end"] = min(ev["end"], end_at)
        stats["end_at_dropped"] = 0
    # (e) Explicit final end (scene cut to the closing slideshow): the final cue ends
    #     exactly there, overriding the trailing-blank and text-length rules, at most
    #     BI_FINAL_MAX_S after its start. The cut is a hard cap with no minimum duration.
    if final_end is not None and events:
        ev = events[-1]
        start = ev["start"]
        end = min(final_end, start + BI_FINAL_MAX_S)
        if video_dur > start:
            end = min(end, video_dur)
        ev["end"] = end
        stats["final_rule"] = f"explicit final end {final_end:.3f}s"
    caps = [c for c in (end_at, final_end) if c is not None]
    if caps and events:
        events, folded = bi_apply_hard_cap(events, min(caps))
        if folded:
            stats["cap_folded"] = folded
            print(f"  warning: {folded} subtitle(s) starting at or after the end cap folded into the previous subtitle",
                  file=sys.stderr)
    stats["shown"] = len(events)
    return events, stats


def bi_parse_time(text: str) -> float | None:
    m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)", text.strip())
    if not m:
        return None
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def bi_lookup_final_end(video: Path, map_path: Path) -> float | None:
    """Find the video's final-subtitle end in a TSV map: '<folder>/<stem>' <TAB> 'HH:MM:SS.sss'."""
    if not map_path.is_file():
        return None
    key = f"{video.parent.name}/{video.stem}"
    for raw in map_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t") if "\t" in line else line.rsplit(None, 1)
        if len(parts) != 2:
            continue
        name, value = parts[0].strip(), parts[1].strip()
        if name == key or name == video.stem:
            t = bi_parse_time(value)
            if t is None:
                print(f"  warning: bad final end {value!r} for {name} in {map_path}; ignored", file=sys.stderr)
            return t
    return None


# --- Closing slideshow detection (bilingual mode) -------------------------------
BI_SLIDE_IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".gif")
BI_SLIDE_MIN_TAIL_S = 3.0     # slideshow must last at least this long
BI_SLIDE_MAX_TAIL_S = 90.0    # ... and at most this long
BI_SLIDE_MLT_TOL_S = 0.1      # mlt timeline must match the video duration within this


def _mlt_seconds(text: str | None) -> float | None:
    if text is None:
        return None
    parts = [float(x) for x in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def bi_slideshow_from_mlt(video: Path, video_dur: float) -> tuple[float | None, str]:
    """Start of the closing slideshow from the Shotcut project <stem>.mlt beside the video."""
    import xml.etree.ElementTree as ET

    mlt = video.with_suffix(".mlt")
    if not mlt.is_file():
        return None, f"no {mlt.name}"
    try:
        root = ET.parse(mlt).getroot()
    except ET.ParseError as exc:
        return None, f"{mlt.name}: cannot parse ({exc})"
    prof = root.find("profile")
    if prof is None:
        return None, f"{mlt.name}: no profile"
    try:
        frame = float(prof.get("frame_rate_den", "1")) / float(prof.get("frame_rate_num", "25"))
    except (TypeError, ValueError, ZeroDivisionError):
        frame = 0.04
    tractor = root.find("tractor")
    if tractor is None:
        return None, f"{mlt.name}: no tractor"
    total = (_mlt_seconds(tractor.get("out")) or 0.0) + frame
    if abs(total - video_dur) > BI_SLIDE_MLT_TOL_S:
        return None, f"{mlt.name}: timeline {total:.3f}s differs from video {video_dur:.3f}s"

    resources: dict[str, str] = {}
    for pr in list(root.iter("producer")) + list(root.iter("chain")):
        resources[pr.get("id")] = next(
            (x.text or "" for x in pr.findall("property") if x.get("name") == "resource"), ""
        )
    playlists = {pl.get("id"): pl for pl in root.iter("playlist")}
    found: list[float] = []
    for track in tractor.findall("track"):
        if track.get("hide") in ("video", "both"):
            continue
        pl = playlists.get(track.get("producer"))
        if pl is None or pl.get("id") in ("main_bin", "background"):
            continue
        pos = 0.0
        items: list[tuple[float, str]] = []
        for c in pl:
            if c.tag == "blank":
                pos += _mlt_seconds(c.get("length")) or 0.0
            elif c.tag == "entry":
                res = resources.get(c.get("producer"), "")
                items.append((pos, res))
                pos += (_mlt_seconds(c.get("out")) or 0.0) - (_mlt_seconds(c.get("in")) or 0.0) + frame
            elif c.tag == "transition":
                return None, f"{mlt.name}: transitions inside playlist {pl.get('id')}"
        if abs(pos - total) > BI_SLIDE_MLT_TOL_S or len(items) < 2:
            continue
        # Trailing run of still images after video clips.
        k = len(items)
        while k > 0 and items[k - 1][1].lower().endswith(BI_SLIDE_IMAGE_EXT):
            k -= 1
        if k == len(items) or k == 0:
            continue
        if items[k - 1][1].lower().endswith(BI_SLIDE_IMAGE_EXT):
            continue
        start = items[k][0]
        tail = total - start
        if not (BI_SLIDE_MIN_TAIL_S <= tail <= BI_SLIDE_MAX_TAIL_S):
            continue
        if start < video_dur * 0.5:
            continue
        found.append(start)
    if not found:
        return None, f"{mlt.name}: no closing image slideshow found"
    if max(found) - min(found) > 0.05:
        return None, f"{mlt.name}: conflicting slideshow starts {found}"
    return found[0], f"{mlt.name}"


def _bi_gray_frames(video: Path, start: float, dur: float, w: int = 192, h: int = 108) -> list[bytes]:
    res = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-i", str(video), "-t", f"{dur:.3f}",
         "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
        capture_output=True, stdin=subprocess.DEVNULL,
    )
    buf = res.stdout
    n = len(buf) // (w * h)
    return [buf[i * w * h:(i + 1) * w * h] for i in range(n)]


def _bi_diff(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / max(1, len(a))


def bi_slideshow_from_picture(video: Path, video_dur: float, last_start: float, fps: float = 25.0) -> tuple[float | None, str]:
    """Conservative picture fallback: a hard cut at/after the final cue, followed by still slides to the end."""
    s0 = max(0.0, min(last_start - 2.0, video_dur - 120.0))
    frames = _bi_gray_frames(video, s0, video_dur - s0 + 1.0)
    if len(frames) < 50:
        return None, "picture: too few frames decoded"
    diffs = [_bi_diff(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    times = [s0 + (i + 1) / fps for i in range(len(diffs))]
    cuts = [i for i, d in enumerate(diffs) if d > 20.0 and times[i] >= last_start - 0.05]
    if not cuts:
        return None, "picture: no hard cut after the final cue"
    first = cuts[0]
    t_cut = times[first]
    if t_cut - last_start > 20.0:
        return None, f"picture: first cut {t_cut:.2f}s is more than 20 s after the final cue"
    tail = video_dur - t_cut
    if not (BI_SLIDE_MIN_TAIL_S <= tail <= BI_SLIDE_MAX_TAIL_S):
        return None, f"picture: tail {tail:.1f}s not a plausible slideshow length"
    # Every later hard cut must also be a slide change, and frames between cuts must be still.
    bounds = [first] + [i for i in cuts if i > first] + [len(diffs)]
    for a, b in zip(bounds, bounds[1:]):
        seg = diffs[a + 1:b] if b < len(diffs) else diffs[a + 1:]
        if b - a < int(1.5 * fps) and b != len(diffs):
            return None, "picture: cuts too close together for slides"
        if seg and sorted(seg)[len(seg) // 2] > 1.5:
            return None, "picture: motion between cuts after the candidate"
    if len(bounds) < 3:
        return None, "picture: no slide change after the candidate cut"
    return t_cut, "picture"


def bi_detect_slideshow(video: Path, video_dur: float, last_start: float) -> tuple[float | None, str]:
    t, why = bi_slideshow_from_mlt(video, video_dur)
    if t is not None:
        # The .mlt cut remains a hard cap even if some cues start after it.
        return t, why
    t2, why2 = bi_slideshow_from_picture(video, video_dur, last_start)
    if t2 is not None:
        return t2, f"picture fallback ({why})"
    return None, f"{why}; {why2}"


LATIN_RUN_RE = re.compile(r"[A-Za-z0-9]+(?:[.'\u2019\-][A-Za-z0-9]+)*")


def _disp_width(ch: str) -> float:
    return 1.0 if ord(ch) > 0x2E80 else 0.5


def _text_width(text: str) -> float:
    return sum(_disp_width(c) for c in text)


ZH_BREAK_AFTER = "，。！？；：、,.;:!?）)》」』…"
ZH_NO_LINE_START = ZH_BREAK_AFTER + "”’"
SHORT_LINE_WIDTH = 4.0   # a last line narrower than this (CJK chars) counts as a short fragment


def zh_tokens(text: str) -> list[str]:
    """Split Chinese text into unbreakable tokens: Latin words/numbers stay whole."""
    tokens: list[str] = []
    i = 0
    while i < len(text):
        m = LATIN_RUN_RE.match(text, i)
        if m:
            tokens.append(m.group(0))
            i = m.end()
        else:
            tokens.append(text[i])
            i += 1
    return tokens


def _zh_break_ok(tokens: list[str], k: int) -> bool:
    """May a line break fall between tokens[k-1] and tokens[k]?"""
    if k <= 0 or k >= len(tokens):
        return False
    nxt = tokens[k]
    if nxt[0] in ZH_NO_LINE_START:
        return False
    # keep a Latin word attached to directly adjacent Chinese? no restriction, but
    # never split inside a Latin run (tokens already keep runs whole)
    return True


def wrap_zh(text: str, width: float = BI_ZH_WRAP) -> list[str]:
    text = " ".join(text.split()) if text.isascii() else text.strip()
    if not text:
        return []
    if _text_width(text) <= width:
        return [text]
    tokens = zh_tokens(text)
    n = len(tokens)
    cum = [0.0]
    for t in tokens:
        cum.append(cum[-1] + _text_width(t))
    total = cum[-1]
    nlines = max(2, math.ceil(total / width - 1e-9))
    target = total / nlines

    def line_w(a: int, b: int) -> float:
        return cum[b] - cum[a]

    # dynamic programming: choose nlines-1 breaks minimizing deviation from equal widths
    INF = float("inf")
    best = [[INF] * (n + 1) for _ in range(nlines + 1)]
    prev = [[-1] * (n + 1) for _ in range(nlines + 1)]
    best[0][0] = 0.0
    for ln in range(1, nlines + 1):
        for b in range(1, n + 1):
            if ln < nlines and not _zh_break_ok(tokens, b):
                continue
            if ln == nlines and b != n:
                continue
            for a in range(ln - 1, b):
                if best[ln - 1][a] == INF:
                    continue
                if ln > 1 and not _zh_break_ok(tokens, a):
                    continue
                w = line_w(a, b)
                if w > width + 1e-9:
                    continue
                cost = best[ln - 1][a] + (w - target) ** 2
                # prefer breaks after punctuation
                if b < n and tokens[b - 1][-1] in ZH_BREAK_AFTER:
                    cost -= 1.5
                if cost < best[ln][b]:
                    best[ln][b] = cost
                    prev[ln][b] = a
    if best[nlines][n] == INF:
        # fallback: greedy by tokens (e.g. a single Latin word wider than the line)
        lines: list[str] = []
        cur = ""
        for t in tokens:
            if cur and _text_width(cur + t) > width and t[0] not in ZH_NO_LINE_START:
                lines.append(cur.strip())
                cur = t
            else:
                cur += t
        if cur.strip():
            lines.append(cur.strip())
        return lines
    cuts = [n]
    b = n
    for ln in range(nlines, 0, -1):
        b = prev[ln][b]
        cuts.append(b)
    cuts.reverse()
    return ["".join(tokens[a:b]).strip() for a, b in zip(cuts, cuts[1:]) if "".join(tokens[a:b]).strip()]


def wrap_en(text: str, width: int = BI_EN_WRAP) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    words = text.split(" ")
    if len(text) <= width:
        return [text]
    nlines = max(2, math.ceil(len(text) / width))
    # balanced wrap: minimize squared deviation from equal line lengths, lines <= width
    n = len(words)
    wl = [len(w) for w in words]
    INF = float("inf")
    while True:
        target = (len(text) + (nlines - 1)) / nlines
        best = [[INF] * (n + 1) for _ in range(nlines + 1)]
        prev = [[-1] * (n + 1) for _ in range(nlines + 1)]
        best[0][0] = 0.0
        for ln in range(1, nlines + 1):
            for b in range(1, n + 1):
                if ln == nlines and b != n:
                    continue
                for a in range(ln - 1, b):
                    if best[ln - 1][a] == INF:
                        continue
                    seg = sum(wl[a:b]) + (b - a - 1)
                    if seg > width and b - a > 1:
                        continue
                    cost = best[ln - 1][a] + (seg - target) ** 2
                    if b < n and words[b - 1][-1] in ",.;:!?":
                        cost -= 4.0
                    if cost < best[ln][b]:
                        best[ln][b] = cost
                        prev[ln][b] = a
        if best[nlines][n] != INF:
            break
        nlines += 1
        if nlines > n:
            return [text]
    cuts = [n]
    b = n
    for ln in range(nlines, 0, -1):
        b = prev[ln][b]
        cuts.append(b)
    cuts.reverse()
    return [" ".join(words[a:b]) for a, b in zip(cuts, cuts[1:])]


def _srt_time(seconds: float) -> str:
    return tr.format_timestamp_ms(seconds)


def _zh_units(text: str) -> list[str]:
    """Split Chinese into units: punctuation-terminated pieces, further split at spaces."""
    units: list[str] = []
    cur = ""
    for ch in text:
        cur += ch
        if ch in ZH_BREAK_AFTER or ch == " ":
            units.append(cur)
            cur = ""
    if cur:
        units.append(cur)
    # very long unit without punctuation: split near the middle, but only between
    # tokens so Latin words and numbers stay whole
    out: list[str] = []
    stack = list(units)
    while stack:
        u = stack.pop(0)
        if _text_width(u) > BI_ZH_WRAP * BI_MAX_LINES:
            toks = zh_tokens(u)
            if len(toks) > 1:
                half = _text_width(u) / 2
                acc = 0.0
                k = 1
                for idx, t in enumerate(toks):
                    acc += _text_width(t)
                    if acc >= half:
                        k = max(1, idx + 1) if acc - half < half - (acc - _text_width(t)) else max(1, idx)
                        break
                k = min(max(1, k), len(toks) - 1)
                stack.insert(0, "".join(toks[k:]))
                stack.insert(0, "".join(toks[:k]))
                continue
        out.append(u)
    return [u for u in out if u]


def _en_units(text: str) -> list[str]:
    import re as _re
    parts = _re.split(r"(?<=[,.;:!?])\s+", " ".join(text.split()))
    out: list[str] = []
    for u in parts:
        while len(u) > BI_EN_WRAP * BI_MAX_LINES and " " in u:
            words = u.split(" ")
            k = len(words) // 2
            out.append(" ".join(words[:k]) + " ")
            u = " ".join(words[k:])
        out.append(u + ("" if u.endswith(" ") else " "))
    return [u for u in out if u.strip()]


def _group_units(units: list[str], n: int, weight) -> list[str]:
    """Group consecutive units into n chunks of roughly equal weight."""
    if n <= 1 or len(units) <= 1:
        return ["".join(units)]
    n = min(n, len(units))
    total = sum(weight(u) for u in units)
    chunks: list[str] = []
    cur: list[str] = []
    acc = 0.0
    for i, u in enumerate(units):
        cur.append(u)
        acc += weight(u)
        remaining_units = len(units) - i - 1
        chunks_left = n - len(chunks) - 1
        if chunks_left > 0 and (acc >= total * (len(chunks) + 1) / n or remaining_units <= chunks_left):
            chunks.append("".join(cur))
            cur = []
    if cur:
        chunks.append("".join(cur))
    return chunks


def bi_split_long(events: list[dict]) -> tuple[list[dict], int]:
    """Split cues that need more than BI_MAX_LINES lines in either language into
    sequential chunks, splitting Chinese and English together and sharing the
    cue's time in proportion to text length. Wording is not changed."""
    import math

    out: list[dict] = []
    split_count = 0
    for ev in events:
        zl = wrap_zh(ev["zh"])
        el = wrap_en(ev["en"])
        n = max(math.ceil(len(zl) / BI_MAX_LINES), math.ceil(len(el) / BI_MAX_LINES), 1)
        dur = ev["end"] - ev["start"]
        if n > 1:
            n = min(n, max(1, int(dur // BI_CHUNK_MIN_S)))
        if n <= 1:
            out.append(ev)
            continue
        zu = _zh_units(ev["zh"]) if ev["zh"] else []
        eu = _en_units(ev["en"]) if ev["en"] else []
        # both languages need enough units to split into n pieces
        if ev["zh"] and ev["en"]:
            n = min(n, len(zu), len(eu))
        elif ev["zh"]:
            n = min(n, len(zu))
        else:
            n = min(n, len(eu))
        if n <= 1:
            out.append(ev)
            continue
        zc = [c.strip() for c in _group_units(zu, n, lambda u: sum(_disp_width(c) for c in u))] if zu else [""] * n
        ec = [c.strip() for c in _group_units(eu, n, lambda u: float(len(u)))] if eu else [""] * n
        if len(zc) != len(ec):
            out.append(ev)
            continue
        weights = [max(1.0, sum(_disp_width(c) for c in z) + 0.5 * len(e)) for z, e in zip(zc, ec)]
        tot = sum(weights)
        t = ev["start"]
        for i, (z, e, w) in enumerate(zip(zc, ec, weights)):
            piece = dict(ev)
            piece["zh"], piece["en"] = z, e
            piece["start"] = t
            t = ev["end"] if i == len(zc) - 1 else t + dur * w / tot
            piece["end"] = t
            out.append(piece)
        split_count += 1
    return out, split_count


def bi_write_srts(events: list[dict], base: Path) -> list[Path]:
    paths = {
        "zh": base.with_name(base.name + ".zh.srt"),
        "en": base.with_name(base.name + ".en.srt"),
        "bilingual": base.with_name(base.name + ".bilingual.srt"),
    }
    blocks: dict[str, list[str]] = {"zh": [], "en": [], "bilingual": []}
    counters = {"zh": 0, "en": 0, "bilingual": 0}
    for ev in events:
        zl = wrap_zh(ev["zh"])
        el = wrap_en(ev["en"])
        timing = f"{_srt_time(ev['start'])} --> {_srt_time(ev['end'])}"
        for key, lines in (("zh", zl), ("en", el), ("bilingual", zl + el)):
            if not lines:
                continue
            counters[key] += 1
            blocks[key].append(f"{counters[key]}\n{timing}\n" + "\n".join(lines) + "\n")
    for key, path in paths.items():
        path.write_text("\n".join(blocks[key]) + "\n", encoding="utf-8")
    return [paths["zh"], paths["en"], paths["bilingual"]]


def _ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    s, cs = divmod(cs_total, 100)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def bi_pick_font(requested: str | None) -> str:
    if requested:
        return requested
    for name, path in ASS_FONT_CANDIDATES:
        if path is None:
            try:
                res = subprocess.run(["fc-list", name, "file"], capture_output=True, text=True, timeout=20)
                if res.returncode == 0 and res.stdout.strip():
                    return name
            except (OSError, subprocess.TimeoutExpired):
                pass
            # PingFang is an on-demand system font; check the asset folders too.
            assets = Path("/System/Library/AssetsV2")
            if name == "PingFang SC" and assets.is_dir() and any(assets.glob("*/**/PingFang.ttc")):
                return name
        elif Path(path).exists():
            return name
    return "Hiragino Sans GB"


def bi_write_ass(
    events: list[dict],
    path: Path,
    width: int,
    height: int,
    font: str,
    zh_size: int,
    en_size: int,
    box: bool,
    margin_v_1080: int = 36,
    align: int = 2,
) -> None:
    scale = height / 1080.0
    zh_size = int(round(zh_size * scale))
    en_size = int(round(en_size * scale))
    outline = max(2.0, 3.2 * scale)
    margin_v = int(round(margin_v_1080 * scale))
    margin_lr = int(round(width * 0.06))  # text area ~88% of frame width
    if box:
        border_style = 3
        # libass draws the BorderStyle=3 box in OutlineColour; &HA0 alpha ~ 37% transparent black.
        back = "&H30000000"  # dark box, ~81% opaque
        outline_colour = "&H30000000"
        outline = max(4.0, 12 * scale)
    else:
        border_style = 1
        back = "&H80000000"
        outline_colour = "&H00000000"
        outline = max(2.5, 4.0 * scale)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Bi,{font},{zh_size},&H00FFFFFF,&H000000FF,{outline_colour},{back},0,0,0,0,100,100,0,0,{border_style},{outline:.1f},0,{align},{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for ev in events:
        zl = [_ass_escape(x) for x in wrap_zh(ev["zh"])]
        el = [_ass_escape(x) for x in wrap_en(ev["en"])]
        parts = []
        if zl:
            parts.append("\\N".join(zl))
        if el:
            parts.append(f"{{\\fs{en_size}}}" + "\\N".join(el))
        text = "\\N".join(parts)
        lines.append(f"Dialogue: 0,{_ass_time(ev['start'])},{_ass_time(ev['end'])},Bi,,0,0,0,,{text}\n")
    path.write_text("".join(lines), encoding="utf-8")


def bi_probe_video(video: Path) -> tuple[int, int, float]:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:stream_side_data=rotation", "-of", "json", str(video)],
        capture_output=True, text=True,
    )
    import json

    try:
        st = json.loads(res.stdout)["streams"][0]
        w, h = int(st["width"]), int(st["height"])
    except Exception:
        tr.die(f"Could not read video size of {video}")
    return w, h, probe_duration(video)


def bi_check_libass() -> None:
    res = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    if not re.search(r"\bass\b", res.stdout):
        tr.die("This ffmpeg has no libass 'ass' filter, so subtitles cannot be burned in. Install ffmpeg with libass (brew install ffmpeg).")


def bi_source_video_bitrate(video: Path) -> int:
    for entries in ("stream=bit_rate", "format=bit_rate"):
        cmd = ["ffprobe", "-v", "error"]
        if entries.startswith("stream"):
            cmd += ["-select_streams", "v:0"]
        cmd += ["-show_entries", entries, "-of", "default=nw=1:nk=1", str(video)]
        res = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        try:
            value = int(res.stdout.strip().splitlines()[0])
            if value > 0:
                return value
        except (ValueError, IndexError):
            continue
    return 0


def bi_free_bytes(path: Path) -> int:
    usage = shutil.disk_usage(path)
    return usage.free


# ---------------------------------------------------------------------------
# Scroll layout (--layout scroll): one Chinese line + one English line.
# A line that fits stays centered; a longer line starts left-aligned, holds,
# scrolls left until its end is visible, and holds briefly at the end.
# ---------------------------------------------------------------------------

SCROLL_ZH_SIZE = 90          # Chinese size at 1080p in scroll layout (stacked layout uses 100)
SCROLL_EN_SIZE = 80
SCROLL_LIBASS_SCALE = 1.4    # libass renders PingFang at Fontsize / 1.4 of the em (calibrated)
SCROLL_BOTTOM_GAP = 10       # px at 1080p between the box bottom and the frame bottom
SCROLL_BOX_PAD_X = 18
SCROLL_BOX_PAD_Y = 8
SCROLL_LINE_GAP = 4
SCROLL_HOLD_START_S = 0.8
SCROLL_HOLD_END_S = 0.6
SCROLL_AREA_FRAC = 0.88      # text area width as a fraction of the frame
PINGFANG_TTC = "/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"


class TextMeasurer:
    """Advance-width measurement using fontTools when available, else a calibrated estimate."""

    def __init__(self, font_name: str):
        self.tables = None
        self.font_name = font_name
        if font_name == "PingFang SC" and Path(PINGFANG_TTC).exists():
            try:
                from fontTools.ttLib import TTCollection
                f = TTCollection(PINGFANG_TTC).fonts[3]
                self.tables = (f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm)
            except Exception:
                self.tables = None

    def width(self, text: str, size: float) -> float:
        if self.tables:
            cmap, hmtx, upem = self.tables
            total = 0
            missing = hmtx[".notdef"][0] if ".notdef" in hmtx.metrics else upem
            for ch in text:
                g = cmap.get(ord(ch))
                total += hmtx[g][0] if g else missing
            return total / upem * size / SCROLL_LIBASS_SCALE
        # fallback estimate: CJK = size/1.4, Latin ~ 0.52 of that
        return sum((size if ord(c) > 0x2E80 else size * 0.52) for c in text) / SCROLL_LIBASS_SCALE


def scroll_plan(text_w: float, area_w: float, duration: float) -> dict:
    """Return scroll timing for one line. distance 0 means static."""
    if text_w <= area_w + 1:
        return {"scroll": False, "distance": 0.0, "hold_start": 0.0, "scroll_time": 0.0, "speed": 0.0}
    distance = text_w - area_w
    hold_start = min(SCROLL_HOLD_START_S, duration * 0.2)
    hold_end = min(SCROLL_HOLD_END_S, duration * 0.15)
    scroll_time = max(0.2, duration - hold_start - hold_end)
    return {"scroll": True, "distance": distance, "hold_start": hold_start,
            "scroll_time": scroll_time, "speed": distance / scroll_time}


def _ass_ms(seconds: float) -> int:
    return max(0, int(round(seconds * 1000)))


def bi_write_ass_scroll(
    events: list[dict],
    path: Path,
    width: int,
    height: int,
    font: str,
    zh_size: int,
    en_size: int,
    box: bool,
) -> dict:
    scale = height / 1080.0
    zh_px = zh_size * scale
    en_px = en_size * scale
    area_l = width * (1 - SCROLL_AREA_FRAC) / 2
    area_r = width - area_l
    area_w = area_r - area_l
    meas = TextMeasurer(font)

    # Line boxes: libass Fontsize corresponds to (winAscent+winDescent)=1.4 em,
    # so the rendered line height is about the Fontsize. Use it for placement.
    zh_h = zh_px
    en_h = en_px
    gap = SCROLL_LINE_GAP * scale
    pad_y = SCROLL_BOX_PAD_Y * scale
    bottom_gap = SCROLL_BOTTOM_GAP * scale
    box_bottom = height - bottom_gap
    box_top = box_bottom - (pad_y * 2 + zh_h + gap + en_h)
    zh_top = box_top + pad_y
    en_top = zh_top + zh_h + gap
    zh_mid = zh_top + zh_h / 2
    en_mid = en_top + en_h / 2
    box_l = area_l - SCROLL_BOX_PAD_X * scale
    box_r = area_r + SCROLL_BOX_PAD_X * scale

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Box,{font},{int(zh_px)},&H30000000,&H30000000,&H30000000,&H30000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: Zh,{font},{int(round(zh_px))},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: En,{font},{int(round(en_px))},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    out = [header]
    stats = {"zh_scroll": 0, "en_scroll": 0, "zh_lines": 0, "en_lines": 0,
             "zh_speeds": [], "en_speeds": [], "measured": "fontTools" if meas.tables else "estimate"}
    clip = f"\\clip({area_l:.0f},{box_top - 4:.0f},{area_r:.0f},{box_bottom + 4:.0f})"
    for ev in events:
        t0, t1 = ev["start"], ev["end"]
        dur = max(0.1, t1 - t0)
        st, et = _ass_time(t0), _ass_time(t1)
        if box:
            w_box = box_r - box_l
            h_box = box_bottom - box_top
            draw = (f"{{\\an7\\pos({box_l:.0f},{box_top:.0f})\\p1}}"
                    f"m 0 0 l {w_box:.0f} 0 l {w_box:.0f} {h_box:.0f} l 0 {h_box:.0f}{{\\p0}}")
            out.append(f"Dialogue: 0,{st},{et},Box,,0,0,0,,{draw}\n")
        for lang, text, size, mid, style in (
            ("zh", " ".join(ev["zh"].split()), zh_px, zh_mid, "Zh"),
            ("en", " ".join(ev["en"].split()), en_px, en_mid, "En"),
        ):
            if not text:
                continue
            stats[f"{lang}_lines"] += 1
            tw = meas.width(text, size)
            plan = scroll_plan(tw, area_w, dur)
            esc = _ass_escape(text)
            if not plan["scroll"]:
                tags = f"{{\\an5\\pos({width / 2:.0f},{mid:.0f}){clip}}}"
            else:
                stats[f"{lang}_scroll"] += 1
                stats[f"{lang}_speeds"].append(plan["speed"])
                x_start = area_l
                x_end = area_l - plan["distance"]
                ms1 = _ass_ms(plan["hold_start"])
                ms2 = _ass_ms(plan["hold_start"] + plan["scroll_time"])
                tags = f"{{\\an4\\move({x_start:.0f},{mid:.0f},{x_end:.0f},{mid:.0f},{ms1},{ms2}){clip}}}"
            out.append(f"Dialogue: 1,{st},{et},{style},,0,0,0,,{tags}{esc}\n")
    path.write_text("".join(out), encoding="utf-8")
    return stats


# Default yellow style: no box, soft yellow text, black outline and a subtle shadow.
BI_YELLOW_ASS = "&H004DE1FF"   # #FFE14D (ASS colours are &HAABBGGRR)
BI_WHITE_ASS = "&H00FFFFFF"
BI_YELLOW_OUTLINE = 3.5        # px at 1080p
BI_YELLOW_SHADOW = 2.0         # px at 1080p
BI_YELLOW_SHADOW_COLOUR = "&H80000000"  # black, 50% transparent


def bi_apply_yellow_style(path: Path, height: int, en_white: bool = False) -> None:
    """Restyle an existing bilingual ASS file; keep its text, sizes, positions and scrolling."""
    scale = height / 1080.0
    out = []
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        body = line.rstrip("\n")
        if body.startswith("Style: "):
            fields = body[len("Style: "):].split(",")
            # Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour,
            # Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle,
            # BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
            if fields[0] in ("Zh", "En", "Bi"):
                fields[3] = BI_WHITE_ASS if (en_white and fields[0] == "En") else BI_YELLOW_ASS
                fields[5] = "&H00000000"
                fields[6] = BI_YELLOW_SHADOW_COLOUR
                fields[15] = "1"
                fields[16] = f"{max(1.0, BI_YELLOW_OUTLINE * scale):.1f}"
                fields[17] = f"{max(1.0, BI_YELLOW_SHADOW * scale):.1f}"
                body = "Style: " + ",".join(fields)
        elif body.startswith("Dialogue: "):
            fields = body.split(",", 9)
            if fields[3] == "Box":
                continue
            text = fields[9]
            if en_white and fields[3] == "Bi":
                # Stacked layout: English part is inline after {\fs...}.
                m = re.search(r"\{\\fs\d+\}", text)
                if m:
                    text = text[:m.end()] + "{\\1c&HFFFFFF&}" + text[m.end():]
            # Expand only the vertical clipping so the outline and shadow are not cut off.
            def expand(m):
                x1, y1, x2, y2 = (int(v) for v in m.groups())
                return f"\\clip({x1},{max(0, y1 - 4)},{x2},{min(height, y2 + 4)})"
            text = re.sub(r"\\clip\((\d+),(\d+),(\d+),(\d+)\)", expand, text)
            fields[9] = text
            body = ",".join(fields)
        out.append(body + ("\n" if line.endswith("\n") else ""))
    path.write_text("".join(out), encoding="utf-8")


def run_bilingual(args: argparse.Namespace) -> int:
    video = args.video.expanduser().resolve()
    zh_path = args.zh.expanduser().resolve()
    en_path = args.en.expanduser().resolve()
    if not video.is_file():
        tr.die(f"Video not found: {video}")
    for p, label in ((zh_path, "Chinese"), (en_path, "English")):
        if not p.is_file():
            tr.die(f"{label} transcript not found: {p}")
    if args.replace_voice:
        tr.die("Bilingual mode (--zh/--en) keeps the original audio; do not combine it with -v.")
    tr.which_or_die("ffmpeg", "Install it with: brew install ffmpeg")
    tr.which_or_die("ffprobe", "Install it with: brew install ffmpeg")
    bi_check_libass()

    outfile = (
        args.output.expanduser().resolve()
        if args.output
        else video.with_name(f"{video.stem}{BI_SUFFIX}{video.suffix}")
    )
    if outfile == video:
        tr.die("Output path is the input video; refusing to overwrite the original.")
    base = outfile.with_suffix("")
    sidecars = [base.with_name(base.name + s) for s in (".zh.srt", ".en.srt", ".bilingual.srt")]
    ass_keep = base.with_name(base.name + ".ass")
    existing = [p for p in [outfile, *sidecars] if p.exists()]
    if existing and not args.overwrite:
        tr.die("Refusing to overwrite existing file(s):\n  " + "\n  ".join(map(str, existing))
               + "\nMove them away or pass --overwrite.")

    zh = bi_parse(zh_path)
    en = bi_parse(en_path)
    bi_check_alignment(zh, en, zh_path, en_path)
    width, height, video_dur = bi_probe_video(video)
    final_end = getattr(args, "final_end_s", None)
    if final_end is None and not getattr(args, "no_final_ends_file", False):
        map_path = args.final_ends_file.expanduser() if getattr(args, "final_ends_file", None) else BI_FINAL_ENDS_FILE
        final_end = bi_lookup_final_end(video, map_path)
        if final_end is not None:
            print(f"  final subtitle end from {map_path}: {final_end:.3f}s", file=sys.stderr)
    if (final_end is None and getattr(args, "end_at_s", None) is None
            and not getattr(args, "no_auto_slideshow_end", False)):
        pre_events, _ = bi_build_events(zh, en, video_dur, args.max_sub_seconds)
        if pre_events:
            det, why = bi_detect_slideshow(video, video_dur, pre_events[-1]["start"])
            if det is not None:
                final_end = det
                print(f"  closing slideshow starts at {det:.3f}s ({why}); final subtitle ends there", file=sys.stderr)
            else:
                print(f"  closing slideshow not detected ({why}); keeping default final timing", file=sys.stderr)
    events, stats = bi_build_events(zh, en, video_dur, args.max_sub_seconds, getattr(args, "end_at_s", None), final_end)
    if final_end is not None and events:
        print(f"  final subtitle ends at {events[-1]['end']:.3f}s ({stats['final_rule']})", file=sys.stderr)
    if not events:
        tr.die("No non-blank cues to show.")
    if events[0]["start"] > video_dur + 0.5:
        tr.die(f"First cue starts at {events[0]['start']:.1f}s, after the video ends ({video_dur:.1f}s).")
    render_dur = video_dur
    if args.clip_seconds:
        render_dur = min(video_dur, args.clip_seconds)
    late = [ev for ev in events if ev["start"] >= render_dur - 0.05
            and not ("hard_cap" in ev and not args.clip_seconds and ev["end"] <= video_dur + 0.5)]
    if late:
        print(f"  warning: {len(late)} subtitle(s) start after the rendered part ends ({render_dur:.1f}s); dropped", file=sys.stderr)
        events = [ev for ev in events if ev["start"] < render_dur - 0.05]
    if args.layout != "scroll":
        if args.zh_size is None:
            args.zh_size = 100
        if args.en_size is None:
            args.en_size = 80
    if args.layout == "scroll":
        events, n_split = events, 0  # scroll layout keeps each cue whole
    else:
        events, n_split = bi_split_long(events)
    if n_split:
        print(f"  {n_split} long cue(s) split into sequential chunks; {len(events)} subtitle blocks", file=sys.stderr)
    font = bi_pick_font(args.font)
    print(
        f"Bilingual subtitles: {stats['total']} cues, {stats['blank']} blank skipped, "
        f"{stats['merged_duplicates']} same-timestamp cue(s) merged, {stats['shown']} subtitles; "
        f"{width}x{height}, {video_dur:.1f}s, font {font}",
        file=sys.stderr,
    )

    need = int(video.stat().st_size * 1.6) + 200_000_000
    free = bi_free_bytes(outfile.parent)
    if free < need:
        tr.die(f"Not enough free disk space: {free / 1e9:.1f} GB free, about {need / 1e9:.1f} GB needed.")

    written = bi_write_srts(events, base)
    for p in written:
        print(f"Wrote {p}")
    ass_path = ass_keep
    align = {"bottom": 2, "bottom-left": 1, "bottom-right": 3, "top": 8}[args.position]
    if args.layout == "scroll":
        zh_size = args.zh_size if args.zh_size is not None else SCROLL_ZH_SIZE
        en_size = args.en_size if args.en_size is not None else SCROLL_EN_SIZE
        sstats = bi_write_ass_scroll(events, ass_path, width, height, font, zh_size, en_size, not args.no_box)
        for lang in ("zh", "en"):
            sp = sorted(sstats[f"{lang}_speeds"])
            if sp:
                med = sp[len(sp) // 2]
                print(f"  scroll {lang}: {sstats[f'{lang}_scroll']}/{sstats[f'{lang}_lines']} lines scroll; "
                      f"speed median {med:.0f} px/s, max {sp[-1]:.0f} px/s", file=sys.stderr)
            else:
                print(f"  scroll {lang}: no lines need scrolling", file=sys.stderr)
    else:
        bi_write_ass(events, ass_path, width, height, font, args.zh_size, args.en_size,
                     not args.no_box, args.margin_v, align)
    style = getattr(args, "style", "yellow")
    if style in ("yellow", "yellow-white"):
        bi_apply_yellow_style(ass_path, height, en_white=(style == "yellow-white"))
    if args.srt_only:
        ass_path.unlink(missing_ok=True)
        return 0

    partial = outfile.with_name(f".{outfile.stem}.partial{outfile.suffix}")
    if args.encoder == "auto":
        encoders = ["h264_videotoolbox", "libx264"] if sys.platform == "darwin" else ["libx264"]
    else:
        encoders = [args.encoder]
    vf = f"ass='{escape_subtitles_path(ass_path)}'"
    bitrate = args.video_bitrate
    if bitrate == "auto":
        src_br = bi_source_video_bitrate(video)
        # Re-encoding loses a little quality, so aim slightly above the source bitrate.
        target = int(src_br * 1.15) if src_br else 3_500_000
        target = min(max(target, 2_500_000), 12_000_000)
        bitrate = str(target)
    print(f"  video bitrate: {bitrate}", file=sys.stderr)
    last_err = ""
    ok = False
    try:
        for enc in encoders:
            cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-stats", "-y",
                   "-i", str(video)]
            if args.clip_seconds:
                cmd += ["-t", f"{args.clip_seconds:.3f}"]
            cmd += ["-vf", vf, "-map", "0:v:0", "-map", "0:a?", "-c:v", enc]
            if enc == "h264_videotoolbox":
                cmd += ["-b:v", bitrate, "-profile:v", "high", "-allow_sw", "1"]
            else:
                cmd += ["-crf", "18", "-preset", "medium"]
            cmd += ["-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(partial)]
            print(f"Burning bilingual subtitles with {enc} ...", file=sys.stderr)
            res = subprocess.run(cmd, stdin=subprocess.DEVNULL)
            if res.returncode == 0 and partial.exists() and partial.stat().st_size > 0:
                ok = True
                break
            last_err = f"{enc} failed (exit {res.returncode})"
            print(f"  {last_err}", file=sys.stderr)
            partial.unlink(missing_ok=True)
        if not ok:
            tr.die(f"ffmpeg subtitle burn-in failed: {last_err}")
        partial.replace(outfile)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Wrote {ass_path}")
    print(f"Wrote {outfile}")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Burn subtitles into infile-sub.mp4; with -v also replace audio (infile-sub_ch/_en.mp4)."
    )
    parser.add_argument("video", type=Path, help="Input video (e.g. infile.mp4)")
    parser.add_argument(
        "transcript",
        type=Path,
        nargs="?",
        default=None,
        help="Timestamped transcript (infile_trans.txt or infile_trans-en.txt). Omit it in bilingual mode.",
    )
    parser.add_argument("--zh", type=Path, default=None,
                        help="Bilingual mode: Chinese transcript ([HH:MM:SS] cues). Use with --en.")
    parser.add_argument("--en", type=Path, default=None,
                        help="Bilingual mode: English transcript with the same cues as --zh.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Bilingual mode: allow replacing an existing output MP4/SRT (never the input).")
    parser.add_argument("--srt-only", action="store_true",
                        help="Bilingual mode: write the .srt sidecars only, do not render video.")
    parser.add_argument("--encoder", default="auto", choices=["auto", "h264_videotoolbox", "libx264"],
                        help="Bilingual mode: video encoder (auto: h264_videotoolbox on macOS, else libx264).")
    parser.add_argument("--video-bitrate", default="auto",
                        help="Bilingual mode: h264_videotoolbox bitrate, e.g. 4M (default auto: 1.15x the source video bitrate).")
    parser.add_argument("--font", default=None,
                        help="Bilingual mode: subtitle font (default: PingFang SC, else Hiragino Sans GB).")
    parser.add_argument("--layout", default="scroll", choices=["stacked", "scroll"],
                        help="Bilingual mode: scroll (default, one line per language, long lines scroll left) or stacked (wrapped lines, long cues split).")
    parser.add_argument("--zh-size", type=int, default=None, help="Bilingual mode: Chinese font size at 1080p (default 90 in scroll layout, 100 in stacked layout).")
    parser.add_argument("--en-size", type=int, default=None, help="Bilingual mode: English font size at 1080p (default 80).")
    parser.add_argument("--style", default="yellow", choices=["box", "yellow", "yellow-white"],
                        help="Bilingual mode: yellow (default, no box, soft yellow #FFE14D text with black outline and shadow), yellow-white (same, with white English), or box (white text on a dark box).")
    parser.add_argument("--no-box", action="store_true",
                        help="Bilingual mode: with --style box, white text with a black outline instead of the dark box.")
    parser.add_argument("--margin-v", type=int, default=36,
                        help="Bilingual mode: distance from the bottom (or top with --position top) edge, in pixels at 1080p (default 36).")
    parser.add_argument("--position", default="bottom", choices=["bottom", "bottom-left", "bottom-right", "top"],
                        help="Bilingual mode: subtitle placement (default bottom, centered).")
    parser.add_argument("--clip-seconds", type=float, default=None,
                        help="Bilingual mode: render only the first N seconds (for a quick test).")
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
        default=None,
        help=f"Longest time one subtitle stays on screen (default {SUB_MAX_S:g}s; bilingual mode: "
             f"only limits cues before a pause longer than {BI_HOLD_MAX_S:g}s, default {BI_SILENCE_CAP_S:g}s).",
    )
    parser.add_argument(
        "--end-at",
        default=None,
        metavar="HH:MM:SS",
        help="Bilingual mode: no subtitle is shown after this time (e.g. where a closing slideshow starts).",
    )
    parser.add_argument(
        "--final-end",
        default=None,
        metavar="HH:MM:SS.sss",
        help="Bilingual mode: end the final subtitle at this time (e.g. the cut to the closing slideshow). Overrides the final-ends map.",
    )
    parser.add_argument(
        "--final-ends-file",
        type=Path,
        default=None,
        help=f"Bilingual mode: TSV map of final subtitle ends (default {BI_FINAL_ENDS_FILE}).",
    )
    parser.add_argument(
        "--no-auto-slideshow-end",
        action="store_true",
        help="Bilingual mode: do not detect the closing slideshow start (from the .mlt or the picture) to end the final subtitle.",
    )
    parser.add_argument(
        "--no-final-ends-file",
        action="store_true",
        help="Bilingual mode: do not read the final-ends map.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.max_sub_seconds is None and not (args.zh or args.en):
        args.max_sub_seconds = SUB_MAX_S
    args.final_end_s = None
    if getattr(args, "final_end", None) is not None:
        if not (args.zh or args.en):
            tr.die("--final-end is only supported in bilingual mode (--zh/--en).")
        args.final_end_s = bi_parse_time(args.final_end)
        if args.final_end_s is None:
            tr.die(f"Bad --final-end value {args.final_end!r}; use HH:MM:SS.sss or MM:SS.")
    args.end_at_s = None
    if args.end_at is not None:
        if not (args.zh or args.en):
            tr.die("--end-at is only supported in bilingual mode (--zh/--en).")
        m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)", args.end_at.strip())
        if not m:
            tr.die(f"Bad --end-at value {args.end_at!r}; use HH:MM:SS or MM:SS.")
        args.end_at_s = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    if args.zh or args.en:
        if not (args.zh and args.en):
            tr.die("Bilingual mode needs both --zh CHINESE.txt and --en ENGLISH.txt")
        if args.transcript is not None:
            tr.die("Bilingual mode takes --zh/--en; do not also pass a positional transcript.")
        return run_bilingual(args)
    if args.transcript is None:
        tr.die("Missing transcript. Usage: gen-sub.py VIDEO TRANSCRIPT, or gen-sub.py VIDEO --zh ZH.txt --en EN.txt")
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
