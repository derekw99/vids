#!/usr/bin/env python3
"""Extract a transcript from a video file.

Usage:
    python3 transcript.py infile.mp4

Writes infile_trans.txt next to the input video. Uses an embedded subtitle
track when one exists; otherwise transcribes the audio with Whisper.

If infile.md sits next to the video, its language, topic, common words, and
keywords are used to set the language, seed Whisper's prompt, and (for
Simplified/Traditional Chinese) normalize the script.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

WHISPER_MODELS = {
    "tiny": "ggml-tiny.bin",
    "tiny.en": "ggml-tiny.en.bin",
    "base": "ggml-base.bin",
    "base.en": "ggml-base.en.bin",
    "small": "ggml-small.bin",
    "small.en": "ggml-small.en.bin",
    "medium": "ggml-medium.bin",
    "medium.en": "ggml-medium.en.bin",
    "large": "ggml-large-v3.bin",
    "large-v1": "ggml-large-v1.bin",
    "large-v2": "ggml-large-v2.bin",
    "large-v3": "ggml-large-v3.bin",
    "large-v3-turbo": "ggml-large-v3-turbo.bin",
    "turbo": "ggml-large-v3-turbo.bin",
}

MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{filename}"
MODEL_CACHE = Path.home() / ".cache" / "whisper-cpp"

# Whisper's previous-text prompt is capped at n_text_ctx/2 tokens (224 on base).
PROMPT_CHAR_LIMIT = 200

# Anti-loop: Whisper can get stuck repeating one phrase (especially on
# silence, music, or brush-stroke noise). Process short windows with no
# previous-text context so a hallucination cannot run away.
WHISPER_CHUNK_MS = 180_000
WHISPER_OVERLAP_MS = 2_000
WHISPER_MAX_REPEAT_RUN = 2

LANG_CODE_ALIASES = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "zh": "zh",
    "chi": "zh",
    "zho": "zh",
    "chinese": "zh",
    "mandarin": "zh",
    "putonghua": "zh",
    "中文": "zh",
    "汉语": "zh",
    "漢語": "zh",
    "普通话": "zh",
    "普通話": "zh",
    "国语": "zh",
    "國語": "zh",
    "ja": "ja",
    "jp": "ja",
    "japanese": "ja",
    "日本語": "ja",
    "日语": "ja",
    "ko": "ko",
    "kr": "ko",
    "korean": "ko",
    "한국어": "ko",
    "韩语": "ko",
    "韓語": "ko",
    "fr": "fr",
    "french": "fr",
    "de": "de",
    "german": "de",
    "es": "es",
    "spanish": "es",
    "it": "it",
    "italian": "it",
    "pt": "pt",
    "portuguese": "pt",
    "ru": "ru",
    "russian": "ru",
}

HINT_KEY_ALIASES = {
    "language": "language",
    "lang": "language",
    "语言": "language",
    "語言": "language",
    "topic": "topic",
    "subject": "topic",
    "主题": "topic",
    "主題": "topic",
    "commonwords": "common_words",
    "commonword": "common_words",
    "words": "common_words",
    "常用词": "common_words",
    "常用詞": "common_words",
    "keywords": "keywords",
    "keyword": "keywords",
    "关键词": "keywords",
    "關鍵詞": "keywords",
    "关键字": "keywords",
    "關鍵字": "keywords",
}


def die(message: str, code: int = 1) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


def which_or_die(name: str, hint: str) -> str:
    path = shutil.which(name)
    if not path:
        die(f"{name} not found on PATH. {hint}")
    return path


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, **kwargs)


def output_path_for(infile: Path) -> Path:
    return infile.with_name(f"{infile.stem}_trans.txt")


def sidecar_md_path(infile: Path) -> Path:
    return infile.with_suffix(".md")


@dataclass
class TranscriptHints:
    source: Path | None = None
    language_label: str | None = None
    language_code: str | None = None
    script: str | None = None  # "simplified" | "traditional" | None
    topic: str | None = None
    common_words: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)

    def glossary_terms(self) -> list[str]:
        seen: set[str] = set()
        terms: list[str] = []
        for term in [*self.keywords, *self.common_words]:
            if term not in seen:
                seen.add(term)
                terms.append(term)
        return terms


def _normalize_hint_key(raw: str) -> str:
    key = raw.strip().lower()
    key = re.sub(r"[\s_\-]+", "", key)
    return HINT_KEY_ALIASES.get(key, "")


def split_terms(value: str) -> list[str]:
    parts = re.split(r"[,，、;；|/]+", value)
    return [p.strip() for p in parts if p.strip()]


def interpret_language(label: str | None) -> tuple[str | None, str | None]:
    """Map a language label to (whisper_code, script)."""
    if not label:
        return None, None
    raw = label.strip()
    if not raw:
        return None, None
    lowered = raw.lower()
    compact = re.sub(r"[\s_\-()]+", "", lowered)

    script: str | None = None
    if any(
        token in compact
        for token in (
            "simplified",
            "zhcn",
            "zhhans",
            "hans",
            "简体",
        )
    ):
        script = "simplified"
    elif any(
        token in compact
        for token in (
            "traditional",
            "zhtw",
            "zhhant",
            "zhhk",
            "hant",
            "繁体",
            "繁體",
        )
    ):
        script = "traditional"

    if compact in ("zhcn", "zhhans", "zh-hans".replace("-", "")):
        return "zh", script or "simplified"
    if compact in ("zhtw", "zhhk", "zhhant", "zh-hant".replace("-", "")):
        return "zh", script or "traditional"

    code = LANG_CODE_ALIASES.get(lowered) or LANG_CODE_ALIASES.get(compact)
    if code:
        if code == "zh" and script is None and "chinese" in lowered:
            # "Chinese" without simplified/traditional: still zh, no conversion.
            return "zh", script
        return code, script

    # "Simplified Chinese" / "Chinese (Simplified)" already set script above.
    if script and any(token in compact for token in ("chinese", "中文", "汉语", "漢語", "zh")):
        return "zh", script

    if re.fullmatch(r"[a-z]{2}([_\-][a-z]+)?", lowered):
        return lowered.split("-")[0].split("_")[0], script
    return None, script


def parse_hints(md_path: Path) -> TranscriptHints:
    hints = TranscriptHints(source=md_path)
    text = md_path.read_text(encoding="utf-8-sig")
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("#").strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key_raw, value = line.split(":", 1)
        field_name = _normalize_hint_key(key_raw)
        value = value.strip()
        if not field_name or not value:
            continue
        if field_name == "language":
            hints.language_label = value
            code, script = interpret_language(value)
            hints.language_code = code
            hints.script = script
        elif field_name == "topic":
            hints.topic = value
        elif field_name == "common_words":
            hints.common_words = split_terms(value)
        elif field_name == "keywords":
            hints.keywords = split_terms(value)
    return hints


def load_hints(infile: Path, md_arg: Path | None) -> TranscriptHints | None:
    path = md_arg.expanduser().resolve() if md_arg else sidecar_md_path(infile)
    if not path.exists():
        if md_arg is not None:
            die(f"Metadata file not found: {path}")
        return None
    if not path.is_file():
        die(f"Metadata path is not a file: {path}")
    hints = parse_hints(path)
    print(f"Using sidecar metadata: {path}", file=sys.stderr)
    if hints.language_label:
        extra = f" -> {hints.language_code}" if hints.language_code else ""
        script = f", {hints.script}" if hints.script else ""
        print(f"  language: {hints.language_label}{extra}{script}", file=sys.stderr)
    if hints.topic:
        print(f"  topic: {hints.topic}", file=sys.stderr)
    if hints.common_words:
        print(f"  common words: {', '.join(hints.common_words)}", file=sys.stderr)
    if hints.keywords:
        print(f"  keywords: {', '.join(hints.keywords)}", file=sys.stderr)
    return hints


def topic_extra_terms(hints: TranscriptHints) -> list[str]:
    """Domain words implied by the .md topic, used for correction and prompting."""
    blob = " ".join(
        x for x in (hints.topic, *hints.keywords, *hints.common_words) if x
    )
    extra: list[str] = []
    if any(k in blob for k in ("中国画", "山水", "书法", "Chinese Painting", "篆书", "笔")):
        extra = [
            "小篆",
            "大篆",
            "隶书",
            "行书",
            "楷书",
            "草书",
            "笔画",
            "笔划",
            "笔法",
            "起笔",
            "落笔",
            "收笔",
            "行笔",
            "用笔",
            "笔墨",
        ]
    return extra


def build_initial_prompt(hints: TranscriptHints | None) -> str | None:
    """Build a Whisper previous-text prompt that looks like domain speech."""
    if hints is None:
        return None
    chunks: list[str] = []
    if hints.script == "simplified":
        chunks.append("以下是普通话简体中文。")
    elif hints.script == "traditional":
        chunks.append("以下是國語繁體中文。")
    if hints.topic:
        topic = hints.topic.strip()
        chunks.append(f"这一课讲{topic}。")
    words = list(dict.fromkeys([*hints.common_words, *topic_extra_terms(hints)]))
    if words:
        chunks.append("常说" + "、".join(words) + "。")
    if hints.keywords:
        chunks.append("专有名词：" + "、".join(hints.keywords) + "。")
    prompt = "".join(chunks).strip()
    if not prompt:
        return None
    if len(prompt) > PROMPT_CHAR_LIMIT:
        prompt = prompt[-PROMPT_CHAR_LIMIT:]
    return prompt


def convert_script(text: str, script: str | None) -> str:
    if not text or script not in ("simplified", "traditional"):
        return text
    try:
        import zhconv  # type: ignore
    except ImportError:
        print(
            "Warning: zhconv is not installed; Chinese script was not normalized.\n"
            "  python3 -m pip install --user zhconv",
            file=sys.stderr,
        )
        return text
    target = "zh-cn" if script == "simplified" else "zh-tw"
    return zhconv.convert(text, target)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _pinyin_join(text: str) -> str | None:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return None
    return "".join(lazy_pinyin(text, style=Style.TONE3))


def apply_pinyin_glossary(text: str, terms: list[str]) -> str:
    """Replace same-length spans whose pinyin is the glossary term (or 1–2 off).

    Catches ASR homophones: 撞输/状书 -> 篆书, 比化 -> 笔画, 用比 -> 用笔.
    """
    glossary = [t for t in dict.fromkeys(terms) if len(t) >= 2]
    if not glossary or not text:
        return text
    py_term = {t: _pinyin_join(t) for t in glossary}
    if not any(py_term.values()):
        return text
    glossary.sort(key=len, reverse=True)

    def max_dist(term: str) -> int:
        # 2-char: dist 1 (撞输~篆书) but not 2 (对比≠落笔).
        return 1 if len(term) <= 2 else 2

    def fix_body(body: str) -> str:
        chars = list(body)
        used = [False] * len(chars)
        for term in glossary:
            target_py = py_term.get(term)
            if not target_py:
                continue
            n = len(term)
            i = 0
            while i <= len(chars) - n:
                if any(used[i : i + n]):
                    i += 1
                    continue
                window = "".join(chars[i : i + n])
                if window == term:
                    for j in range(n):
                        used[i + j] = True
                    i += n
                    continue
                win_py = _pinyin_join(window)
                if not win_py:
                    i += 1
                    continue
                if _levenshtein(win_py, target_py) <= max_dist(term):
                    chars[i : i + n] = list(term)
                    for j in range(n):
                        used[i + j] = True
                    i += n
                    continue
                i += 1
        return "".join(chars)

    out_lines: list[str] = []
    for line in text.split("\n"):
        prefix = ""
        body = line
        if line.startswith("[") and "]" in line:
            cut = line.index("]") + 1
            prefix = line[:cut]
            body = line[cut:]
            if body.startswith(" "):
                prefix += " "
                body = body[1:]
        out_lines.append(prefix + fix_body(body))
    return "\n".join(out_lines)


def apply_char_confusions(text: str, terms: list[str]) -> str:
    """Map common ASR character swaps using glossary items (笔/比, 字/日)."""
    if not text:
        return text
    replacements: list[tuple[str, str]] = []
    term_set = set(terms)
    for term in terms:
        if "笔" in term and len(term) >= 2:
            wrong = term.replace("笔", "比")
            if wrong != term:
                replacements.append((wrong, term))
        if "书" in term and len(term) >= 2:
            for ch in "输术述舒熟树":
                wrong = term.replace("书", ch)
                if wrong != term:
                    replacements.append((wrong, term))
    if "字" in term_set:
        replacements.extend(
            [
                ("这几个日", "这几个字"),
                ("写几个日", "写几个字"),
                ("几个日", "几个字"),
                ("这些日", "这些字"),
                ("这个日", "这个字"),
                ("的日的", "的字的"),
                ("日的结构", "字的结构"),
                ("日开始", "字开始"),
            ]
        )
    # Longest first so 这几个日 wins over 几个日.
    replacements.sort(key=lambda pair: len(pair[0]), reverse=True)
    out_lines: list[str] = []
    for line in text.split("\n"):
        if line.startswith("[") and "]" in line:
            cut = line.index("]") + 1
            prefix, body = line[:cut], line[cut:]
            if body.startswith(" "):
                prefix += " "
                body = body[1:]
        else:
            prefix, body = "", line
        for wrong, right in replacements:
            body = body.replace(wrong, right)
        out_lines.append(prefix + body)
    return "\n".join(out_lines)


def correction_terms(hints: TranscriptHints) -> list[str]:
    return list(
        dict.fromkeys(
            [*hints.keywords, *hints.common_words, *topic_extra_terms(hints)]
        )
    )


def apply_glossary(text: str, terms: list[str]) -> str:
    """Replace same-length near-misses of glossary terms (Hamming distance 1).

    Helps recover proper nouns Whisper almost got right, e.g. 甲谷文 -> 甲骨文.
    Two-character terms are only corrected when the intended character is
    itself a one-character glossary word (e.g. 用比 -> 用笔 when 笔 is listed).
    """
    unique = list(dict.fromkeys(terms))
    glossary = sorted((t for t in unique if len(t) >= 2), key=len, reverse=True)
    if not glossary or not text:
        return text

    def allowed_miss(window: str, term: str) -> bool:
        diffs = [(a, b) for a, b in zip(window, term) if a != b]
        if len(diffs) != 1:
            return False
        if len(term) >= 3:
            return True
        # 2-char: only the common 比/笔 ASR swap (用比 -> 用笔).
        got, intended = diffs[0]
        return intended == "笔" and got == "比"

    def fix_body(body: str) -> str:
        chars = list(body)
        used = [False] * len(chars)
        for term in glossary:
            n = len(term)
            i = 0
            while i <= len(chars) - n:
                if any(used[i : i + n]):
                    i += 1
                    continue
                window = "".join(chars[i : i + n])
                if window == term:
                    for j in range(n):
                        used[i + j] = True
                    i += n
                    continue
                if allowed_miss(window, term):
                    chars[i : i + n] = list(term)
                    for j in range(n):
                        used[i + j] = True
                    i += n
                    continue
                i += 1
        return "".join(chars)

    out_lines: list[str] = []
    for line in text.split("\n"):
        prefix = ""
        body = line
        if line.startswith("[") and "]" in line:
            cut = line.index("]") + 1
            prefix = line[:cut]
            body = line[cut:]
            if body.startswith(" "):
                prefix += " "
                body = body[1:]
        out_lines.append(prefix + fix_body(body))
    return "\n".join(out_lines)


def polish_transcript(text: str, hints: TranscriptHints | None) -> str:
    if not text or hints is None:
        return text
    terms = correction_terms(hints)
    text = convert_script(text, hints.script)
    text = apply_char_confusions(text, terms)
    text = apply_glossary(text, terms)
    text = apply_pinyin_glossary(text, terms)
    return text


def leading_silence_seconds(path: Path, inspect_s: float = 180.0) -> float:
    """Return duration of digital/near-silence at the start of the media, else 0."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return 0.0
    result = run(
        [
            ffmpeg,
            "-hide_banner",
            "-t",
            str(inspect_s),
            "-i",
            str(path),
            "-af",
            "silencedetect=noise=-32dB:d=0.35",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    log = result.stderr or ""
    starts: list[float] = []
    ends: list[float] = []
    for line in log.splitlines():
        if "silence_start:" in line:
            try:
                starts.append(float(line.split("silence_start:")[1].split()[0]))
            except ValueError:
                continue
        if "silence_end:" in line:
            try:
                raw = line.split("silence_end:")[1]
                ends.append(float(raw.split("|")[0].strip()))
            except ValueError:
                continue
    if starts and starts[0] <= 0.5 and ends:
        return max(0.0, ends[0])
    return 0.0


def ai_correct_transcript(text: str, hints: TranscriptHints | None) -> str:
    """Optional LLM pass (XAI_API_KEY) to fix remaining Chinese ASR errors."""
    key = os.environ.get("XAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key or not text.strip():
        if not key:
            print(
                "  --ai skipped: set XAI_API_KEY to enable Grok correction",
                file=sys.stderr,
            )
        return text
    base = (
        "https://api.x.ai/v1"
        if os.environ.get("XAI_API_KEY")
        else "https://api.openai.com/v1"
    )
    model = "grok-4.5" if "x.ai" in base else "gpt-4o-mini"
    vocab: list[str] = []
    if hints:
        vocab = correction_terms(hints)
        if hints.topic:
            vocab.insert(0, hints.topic)
    system = (
        "You correct Simplified Chinese speech-to-text from a lecture. "
        "Keep every [HH:MM:SS] timestamp exactly. Do not add, drop, merge, or "
        "reorder lines. Do not translate. Fix homophones and likely ASR errors. "
        "Prefer these domain words when the audio could match them: "
        + "、".join(vocab)
        + "。"
        if vocab
        else "You correct Simplified Chinese ASR. Keep timestamps. Do not translate."
    )
    lines = text.splitlines()
    out: list[str] = []
    batch_size = 25
    import json as _json
    import urllib.request as _req

    for i in range(0, len(lines), batch_size):
        batch = lines[i : i + batch_size]
        payload = _json.dumps(
            {
                "model": model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": "Correct this transcript. Return only the lines:\n"
                        + "\n".join(batch),
                    },
                ],
            }
        ).encode("utf-8")
        request = _req.Request(
            f"{base}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        print(
            f"  AI correcting lines {i + 1}–{i + len(batch)}/{len(lines)}",
            file=sys.stderr,
        )
        try:
            with _req.urlopen(request, timeout=90) as resp:
                data = _json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            fixed = [ln.rstrip() for ln in content.splitlines() if ln.strip()]
            if len(fixed) == len(batch):
                out.extend(fixed)
            else:
                print("  warning: AI line count mismatch; keeping original batch", file=sys.stderr)
                out.extend(batch)
        except Exception as exc:
            print(f"  warning: AI correction failed ({exc}); keeping original", file=sys.stderr)
            out.extend(batch)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def ffprobe_streams(ffprobe: str, infile: Path) -> list[dict]:
    result = run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type,codec_name",
            "-of",
            "json",
            str(infile),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        die(f"ffprobe failed:\n{result.stderr.strip() or result.stdout.strip()}")
    data = json.loads(result.stdout or "{}")
    return data.get("streams") or []


def extract_subtitles(ffmpeg: str, infile: Path) -> str | None:
    result = run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(infile),
            "-map",
            "0:s:0",
            "-f",
            "srt",
            "pipe:1",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    text = result.stdout.strip()
    return text or None


def srt_to_transcript(srt: str) -> str:
    """Turn SRT cues into a readable timestamped transcript."""
    lines: list[str] = []
    block: list[str] = []
    for raw in srt.replace("\r\n", "\n").split("\n"):
        if raw.strip() == "":
            _flush_srt_block(block, lines)
            block = []
        else:
            block.append(raw)
    _flush_srt_block(block, lines)
    return "\n".join(lines).strip() + ("\n" if lines else "")


def _flush_srt_block(block: list[str], lines: list[str]) -> None:
    if not block:
        return
    # Typical SRT: index, timestamp, text...
    rest = block
    if rest[0].strip().isdigit():
        rest = rest[1:]
    if not rest:
        return
    timestamp = ""
    if "-->" in rest[0]:
        start = rest[0].split("-->")[0].strip()
        # 00:00:01,000 -> 00:00:01
        timestamp = start.replace(",", ".").split(".")[0]
        rest = rest[1:]
    text = " ".join(part.strip() for part in rest if part.strip())
    if not text:
        return
    if timestamp:
        lines.append(f"[{timestamp}] {text}")
    else:
        lines.append(text)


def extract_audio(ffmpeg: str, infile: Path, wav_path: Path) -> None:
    result = run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(infile),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        die(f"ffmpeg failed to extract audio:\n{result.stderr.strip()}")
    if wav_path.stat().st_size == 0:
        die("Extracted audio is empty; the video may have no audio track.")


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_timestamp_ms(seconds: float) -> str:
    """SRT timestamp: HH:MM:SS,mmm"""
    ms_total = max(0, int(round(seconds * 1000)))
    s, ms = divmod(ms_total, 1000)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_timestamp(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h = "0"
        m, s = parts
    else:
        return float(parts[0])
    return int(h) * 3600 + int(m) * 60 + float(s)


CUE_RE = re.compile(
    r"^\[(\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?)(?:\s*-->\s*(\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?))?\]\s*(.*)$"
)


@dataclass
class Cue:
    start: float
    end: float | None
    text: str


def parse_cues(text: str) -> list[Cue]:
    cues: list[Cue] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        m = CUE_RE.match(line.strip())
        if m:
            start = parse_timestamp(m.group(1))
            end = parse_timestamp(m.group(2)) if m.group(2) else None
            cues.append(Cue(start, end, m.group(3).strip()))
        elif cues:
            cues[-1].text = (cues[-1].text + " " + line.strip()).strip()
    return cues


def format_cue_line(start: float, text: str) -> str:
    return f"[{format_timestamp(start)}] {text}"


def cues_to_transcript(cues: list[Cue]) -> str:
    lines = [format_cue_line(c.start, c.text) for c in cues if c.text.strip()]
    return ("\n".join(lines) + "\n") if lines else ""


_REPEAT_NOISE_RE = re.compile(r"[\s\.,，。！？!?、；;：:\"'“”‘’…—\-]+")


def _repeat_key(text: str) -> str:
    return _REPEAT_NOISE_RE.sub("", text)


def collapse_repeat_cues(
    cues: list[Cue], max_run: int = WHISPER_MAX_REPEAT_RUN
) -> list[Cue]:
    """Drop runaway identical cues (Whisper hallucination loops)."""
    if not cues:
        return cues
    out: list[Cue] = []
    prev = ""
    run = 0
    dropped = 0
    for cue in cues:
        key = _repeat_key(cue.text)
        if key and key == prev:
            run += 1
            if run > max_run:
                dropped += 1
                continue
        else:
            run = 1 if key else 0
            prev = key
        out.append(cue)
    if dropped:
        print(
            f"  dropped {dropped} repeated hallucination cue(s)",
            file=sys.stderr,
        )
    return out


def srt_to_cues(srt: str) -> list[Cue]:
    cues: list[Cue] = []
    blocks = re.split(r"\n\s*\n", srt.replace("\r\n", "\n").strip())
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if lines[0].strip().isdigit():
            lines = lines[1:]
        if not lines or "-->" not in lines[0]:
            continue
        left, right = lines[0].split("-->", 1)
        start = parse_timestamp(left.strip())
        end = parse_timestamp(right.strip())
        text = " ".join(part.strip() for part in lines[1:] if part.strip())
        if text:
            cues.append(Cue(start, end, text))
    return cues


def media_duration_seconds(path: Path) -> float:
    result = run(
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
        die(f"ffprobe failed on {path}:\n{result.stderr}")
    try:
        return float(result.stdout.strip())
    except ValueError:
        die(f"Could not read duration of {path}")


def apply_chunk_offset(cues: list[Cue], offset_sec: float) -> list[Cue]:
    """whisper.cpp -ot may emit timestamps relative to the window."""
    if not cues or offset_sec <= 0:
        return cues
    if cues[0].start + 1.0 >= offset_sec:
        return cues
    for cue in cues:
        cue.start += offset_sec
        if cue.end is not None:
            cue.end += offset_sec
    return cues


def transcript_base_stem(path: Path) -> str:
    """'lecture_trans-en.txt' / 'lecture_trans.txt' -> 'lecture'."""
    stem = path.stem
    for end in ("_trans-en", "-trans-en", "_trans_en", "-trans_en", "_trans", "-trans"):
        if stem.endswith(end):
            return stem[: -len(end)]
    if stem.endswith(("-en", "_en")):
        return stem[:-3]
    return stem


def english_transcript_path(path: Path) -> Path:
    stem = path.stem
    if stem.endswith("-en") or stem.endswith("_en"):
        return path
    return path.with_name(stem + "-en" + path.suffix)


def find_sidecar_md(*paths: Path) -> Path | None:
    for path in paths:
        if path is None:
            continue
        if path.suffix.lower() == ".md" and path.exists():
            return path
        direct = path.with_suffix(".md")
        if direct.exists():
            return direct
        candidate = path.with_name(transcript_base_stem(path) + ".md")
        if candidate.exists():
            return candidate
    return None


def is_english_transcript_name(path: Path) -> bool:
    stem = path.stem.lower()
    return stem.endswith("-en") or stem.endswith("_en") or "trans-en" in stem or "trans_en" in stem


def download_model(filename: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = MODEL_URL.format(filename=filename)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading Whisper model {filename} ...", file=sys.stderr)

    last_pct = -1

    def hook(block_num: int, block_size: int, total: int) -> None:
        nonlocal last_pct
        if total <= 0:
            return
        got = min(block_num * block_size, total)
        pct = int(got * 100 / total)
        if pct == last_pct and got < total:
            return
        last_pct = pct
        mb = got / (1024 * 1024)
        total_mb = total / (1024 * 1024)
        print(f"\r  {mb:.1f}/{total_mb:.1f} MB ({pct}%)", end="", file=sys.stderr, flush=True)

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=hook)
        print(file=sys.stderr)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        die(f"Failed to download {url}: {exc}")
    tmp.replace(dest)


def ensure_model(model: str) -> Path:
    key = model.lower()
    if key not in WHISPER_MODELS:
        known = ", ".join(WHISPER_MODELS)
        die(f"Unknown model {model!r}. Choose one of: {known}")
    filename = WHISPER_MODELS[key]
    path = MODEL_CACHE / filename
    if not path.exists():
        download_model(filename, path)
    return path


def find_whisper_cli() -> str | None:
    return shutil.which("whisper-cli") or shutil.which("whisper-cpp")


def _whisper_cmd(
    cli: str,
    audio: Path,
    model_path: Path,
    prefix: Path,
    language: str | None,
    prompt: str | None,
    offset_ms: int,
    duration_ms: int,
) -> list[str]:
    cmd = [
        cli,
        "-m",
        str(model_path),
        "-f",
        str(audio),
        "-osrt",
        "-otxt",
        "-of",
        str(prefix),
        "-pp",
        "-t",
        str(os.cpu_count() or 4),
        "-l",
        language or "auto",
        # 0 = do not feed previous decoded text back in (stops repeat loops).
        "-mc",
        "0",
        "--suppress-nst",
        "--no-speech-thold",
        "0.7",
        "-ot",
        str(offset_ms),
        "-d",
        str(duration_ms),
    ]
    if prompt:
        cmd.extend(["--prompt", prompt, "--carry-initial-prompt"])
    return cmd


def _cues_from_whisper_output(prefix: Path) -> list[Cue]:
    srt_path = prefix.with_suffix(".srt")
    if srt_path.exists():
        srt = srt_path.read_text(encoding="utf-8", errors="replace")
        cues = srt_to_cues(srt)
        if cues:
            return cues
    txt_path = prefix.with_suffix(".txt")
    if txt_path.exists():
        body = txt_path.read_text(encoding="utf-8", errors="replace")
        return parse_cues(body)
    return []


def transcribe_whisper_window(
    cli: str,
    audio: Path,
    model_path: Path,
    language: str | None,
    prompt: str | None,
    offset_ms: int,
    duration_ms: int,
    timeout: float,
) -> list[Cue]:
    with tempfile.TemporaryDirectory(prefix="whisper-chunk-") as tmp:
        prefix = Path(tmp) / "transcript"
        cmd = _whisper_cmd(
            cli,
            audio,
            model_path,
            prefix,
            language,
            prompt,
            offset_ms,
            duration_ms,
        )
        try:
            result = subprocess.run(cmd, timeout=timeout)
        except subprocess.TimeoutExpired:
            print(
                f"  warning: whisper-cli timed out on "
                f"{offset_ms / 1000:.0f}s–{(offset_ms + duration_ms) / 1000:.0f}s; skipping window",
                file=sys.stderr,
            )
            return []
        if result.returncode != 0:
            print(
                f"  warning: whisper-cli exit {result.returncode} on "
                f"{offset_ms / 1000:.0f}s window; skipping",
                file=sys.stderr,
            )
            return []
        cues = _cues_from_whisper_output(prefix)
    return collapse_repeat_cues(apply_chunk_offset(cues, offset_ms / 1000.0))


def transcribe_whisper_cpp(
    audio: Path,
    model_path: Path,
    language: str | None,
    prompt: str | None = None,
    chunk_ms: int = WHISPER_CHUNK_MS,
    on_progress: Callable[[str], None] | None = None,
) -> str:
    cli = find_whisper_cli()
    if not cli:
        return ""
    duration_s = media_duration_seconds(audio)
    duration_ms = max(1, int(duration_s * 1000))
    lead_s = leading_silence_seconds(audio)
    lead_ms = int(lead_s * 1000) if lead_s >= 1.0 else 0
    if lead_ms:
        print(
            f"  skipping {lead_s:.2f}s leading silence; timestamps follow the video clock",
            file=sys.stderr,
        )
    if chunk_ms <= 0:
        chunk_ms = duration_ms
    overlap = WHISPER_OVERLAP_MS if chunk_ms < duration_ms else 0
    all_cues: list[Cue] = []
    offset = lead_ms
    chunk_i = 0
    remain_ms = max(1, duration_ms - offset)
    n_chunks = max(1, (remain_ms + chunk_ms - overlap - 1) // max(chunk_ms - overlap, 1))
    while offset < duration_ms:
        window = min(chunk_ms, duration_ms - offset)
        chunk_i += 1
        print(
            f"  window {chunk_i}/{n_chunks}: "
            f"{offset / 1000:.0f}s–{(offset + window) / 1000:.0f}s / {duration_s:.0f}s",
            file=sys.stderr,
        )
        # CPU base/small: a few minutes per 3 min of audio. Bound the hang.
        timeout = max(180.0, (window / 1000.0) * 10.0)
        cues = transcribe_whisper_window(
            cli,
            audio,
            model_path,
            language,
            prompt,
            offset,
            window,
            timeout,
        )
        if offset > 0 and overlap:
            cutoff = (offset + overlap / 2) / 1000.0
            cues = [c for c in cues if c.start >= cutoff]
        all_cues.extend(cues)
        all_cues.sort(key=lambda c: c.start)
        all_cues = collapse_repeat_cues(all_cues)
        text = cues_to_transcript(all_cues)
        if on_progress and text.strip():
            on_progress(text)
        if window < chunk_ms:
            break
        offset += chunk_ms - overlap
    return cues_to_transcript(collapse_repeat_cues(all_cues))


def transcribe_openai_whisper(
    media: Path,
    model: str,
    language: str | None,
    prompt: str | None = None,
) -> str:
    try:
        import whisper  # type: ignore
    except ImportError:
        return ""

    print(f"Loading OpenAI Whisper model {model!r} ...", file=sys.stderr)
    wmodel = whisper.load_model(model)
    kwargs: dict = {
        "verbose": False,
        # Prevent the previous-phrase feedback loop that repeats one line forever.
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.7,
        "compression_ratio_threshold": 2.2,
    }
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["initial_prompt"] = prompt
    print(f"Transcribing {media} ...", file=sys.stderr)
    result = wmodel.transcribe(str(media), **kwargs)
    lines: list[str] = []
    for seg in result.get("segments") or []:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        ts = format_timestamp(float(seg.get("start") or 0))
        lines.append(f"[{ts}] {text}")
    if lines:
        return "\n".join(lines) + "\n"
    text = (result.get("text") or "").strip()
    return (text + "\n") if text else ""


def transcribe_audio(
    infile: Path,
    audio: Path,
    model: str,
    language: str | None,
    prompt: str | None = None,
    chunk_ms: int = WHISPER_CHUNK_MS,
    on_progress: Callable[[str], None] | None = None,
) -> str:
    if find_whisper_cli():
        model_path = ensure_model(model)
        print(f"Transcribing with whisper.cpp ({model}) ...", file=sys.stderr)
        if prompt:
            print(f"  initial prompt: {prompt}", file=sys.stderr)
        text = transcribe_whisper_cpp(
            audio,
            model_path,
            language,
            prompt,
            chunk_ms=chunk_ms,
            on_progress=on_progress,
        )
        if text.strip():
            return text
        print("whisper.cpp produced no text; trying other backends.", file=sys.stderr)

    text = transcribe_openai_whisper(infile, model, language, prompt)
    if text.strip():
        return text

    if find_whisper_cli() is None:
        die(
            "No Whisper backend found.\n"
            "Install one of:\n"
            "  brew install whisper-cpp\n"
            "  python3 -m pip install openai-whisper\n"
        )
    return ""


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract a transcript from a video into infile_trans.txt."
    )
    parser.add_argument(
        "infile",
        type=Path,
        help="Input video file (e.g. infile.mp4)",
    )
    parser.add_argument(
        "--model",
        default="base",
        help="Whisper model name (default: base). Ignored if subtitles are used.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language code (e.g. en, zh). Overrides infile.md if both are set.",
    )
    parser.add_argument(
        "--md",
        type=Path,
        default=None,
        help="Sidecar metadata markdown (default: infile.md next to the video).",
    )
    parser.add_argument(
        "--force-asr",
        action="store_true",
        help="Ignore embedded subtitles and always transcribe audio.",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=int,
        default=WHISPER_CHUNK_MS // 1000,
        help="Transcribe in N-second windows to contain Whisper loops (0 = whole file).",
    )
    parser.add_argument(
        "--ai",
        action="store_true",
        help="After ASR, ask Grok (XAI_API_KEY) to fix remaining Chinese errors using the .md vocabulary.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    infile: Path = args.infile.expanduser().resolve()
    if not infile.exists():
        die(f"Input file not found: {infile}")
    if not infile.is_file():
        die(f"Not a file: {infile}")

    ffmpeg = which_or_die("ffmpeg", "Install it with: brew install ffmpeg")
    ffprobe = which_or_die("ffprobe", "Install it with: brew install ffmpeg")

    outfile = output_path_for(infile)
    hints = load_hints(infile, args.md)
    language = args.language or (hints.language_code if hints else None)
    prompt = build_initial_prompt(hints)

    streams = ffprobe_streams(ffprobe, infile)
    kinds = {s.get("codec_type") for s in streams}

    if not args.force_asr and "subtitle" in kinds:
        print("Found embedded subtitles; extracting ...", file=sys.stderr)
        srt = extract_subtitles(ffmpeg, infile)
        if srt:
            text = polish_transcript(srt_to_transcript(srt), hints)
            outfile.write_text(text, encoding="utf-8")
            print(f"Wrote {outfile}")
            return 0
        print("Subtitle extraction failed; falling back to speech-to-text.", file=sys.stderr)

    if "audio" not in kinds:
        die(f"No audio or subtitle stream in {infile}")

    def save_progress(raw: str) -> None:
        outfile.write_text(polish_transcript(raw, hints), encoding="utf-8")

    chunk_ms = args.chunk_seconds * 1000 if args.chunk_seconds > 0 else 0

    with tempfile.TemporaryDirectory(prefix="transcript-") as tmp:
        wav = Path(tmp) / "audio.wav"
        print("Extracting audio ...", file=sys.stderr)
        extract_audio(ffmpeg, infile, wav)
        text = transcribe_audio(
            infile,
            wav,
            args.model,
            language,
            prompt,
            chunk_ms=chunk_ms,
            on_progress=save_progress,
        )

    if not text.strip():
        print(
            "Warning: transcription is empty (no speech detected?).",
            file=sys.stderr,
        )
        text = ""
    else:
        text = polish_transcript(text, hints)
        if args.ai:
            text = ai_correct_transcript(text, hints)
            text = polish_transcript(text, hints)

    outfile.write_text(text, encoding="utf-8")
    print(f"Wrote {outfile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
