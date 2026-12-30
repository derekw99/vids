#!/usr/bin/env python3
"""Extract a transcript from a video file.

Usage:
    python3 transcript.py infile.mp4
    python3 transcript.py --asr grok infile.mp4     # Grok Voice Transcribe 2.0
    python3 transcript.py --asr whisper infile.mp4  # local Whisper
    python3 transcript.py --asr paraformer infile.mp4  # local FunASR Paraformer-zh

Writes infile_trans.txt next to the input video. Uses an embedded subtitle
track when one exists; otherwise transcribes the audio.

Default ASR is Grok Voice Transcribe 2.0 when XAI_API_KEY is set, else Whisper.
If infile.md sits next to the video, its language, topic, common words, and
keywords are used as STT keyterms / Whisper prompt, and (for
Simplified/Traditional Chinese) to normalize the script.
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
import uuid
import urllib.error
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

GROK_STT_URL = "https://api.x.ai/v1/stt"
GROK_STT_MODEL = "grok-voice-transcribe-2.0"
GROK_STT_MAX_KEYTERMS = 100
GROK_STT_KEYTERM_CHARS = 50
# Languages that accept format=true (Inverse Text Normalization). zh is transcribed
# but is not in this formatting table — pass language=zh without format.
STT_FORMAT_LANGUAGES = {
    "ar",
    "cs",
    "da",
    "nl",
    "en",
    "fil",
    "fr",
    "de",
    "hi",
    "id",
    "it",
    "ja",
    "ko",
    "mk",
    "ms",
    "fa",
    "pl",
    "pt",
    "ro",
    "ru",
    "es",
    "sv",
    "th",
    "tr",
    "vi",
}

# whisper.cpp keeps a carried --prompt only within min(-mc, n_text_ctx/2) - 1
# tokens; with -mc 0 that was 1 token, so the .md hints were silently dropped.
# Chinese runs ~1-2 tokens per character, so cap the prompt at 60 characters
# (well under WHISPER_PROMPT_CTX tokens) and pass -mc WHISPER_PROMPT_CTX when
# a prompt is set.
PROMPT_CHAR_LIMIT = 60
WHISPER_PROMPT_CTX = 128

# Local FunASR engines (paraformer, sensevoice) run in a separate Python env
# with torch + funasr, via funasr_asr.py next to this script.
FUNASR_PYTHON_DEFAULT = Path.home() / ".venvs" / "asr" / "bin" / "python"
FUNASR_HELPER = Path(__file__).resolve().parent / "funasr_asr.py"
FUNASR_ENGINES = ("paraformer", "sensevoice")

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
    "accent": "accent",
    "口音": "accent",
    "方言": "accent",
    "hotwords": "hotwords",
    "hotword": "hotwords",
    "热词": "hotwords",
    "熱詞": "hotwords",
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


def load_env_files() -> None:
    """Load XAI_API_KEY from a nearby .env if it is not already in the environment."""
    here = Path(__file__).resolve().parent
    for path in (Path.cwd() / ".env", here / ".env", Path.home() / ".env"):
        if not path.is_file():
            continue
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            if name.startswith("export "):
                name = name[7:].strip()
            value = value.strip().strip("'").strip('"')
            if name and name not in os.environ:
                os.environ[name] = value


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
    accent: str | None = None
    # Pinyin pairs the speaker tends to merge, e.g. {"zh-z", "ch-c", "sh-s", "n-ng"}.
    accent_pairs: set[str] = field(default_factory=set)
    # "Hotwords:" line: Paraformer hotwords only, never used for glossary replacement.
    hotwords: list[str] = field(default_factory=list)
    # Shared common-terms.md that was merged in, if any.
    common_source: Path | None = None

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
        elif field_name == "accent":
            hints.accent = value
            hints.accent_pairs = interpret_accent(value)
        elif field_name == "hotwords":
            hints.hotwords = split_terms(value)
    return hints


# Southern-Mandarin mergers: retroflex vs flat initials, back vs front nasals.
SOUTHERN_ACCENT_PAIRS = {"zh-z", "ch-c", "sh-s", "n-ng"}
_ACCENT_REGION_TOKENS = (
    "southern", "south", "南方", "南方口音", "广东", "廣東", "粤", "粵", "广府",
    "闽", "閩", "福建", "台湾", "台灣", "上海", "江浙", "浙江", "江苏", "江蘇",
    "吴语", "吳語", "湖南", "湘", "四川", "川", "客家", "cantonese", "hokkien",
    "taiwan", "shanghai", "min", "wu",
)


def interpret_accent(value: str) -> set[str]:
    """Map an Accent: description to the pinyin pairs to treat as equal.

    Accepts free text such as "Southern Chinese", "南方口音", or explicit pairs
    like "zh/z, ch/c, sh/s, -n/-ng" (the wording used in to-do.txt). Also
    recognises 平翘舌 (zh/z, ch/c, sh/s), 前后鼻音 (n/ng) and l/n.
    """
    if not value:
        return set()
    low = value.lower()
    compact = re.sub(r"\s+", "", low)
    pairs: set[str] = set()
    if re.search(r"zh\s*[/~\-=,、]\s*z\b|\bz\s*[/~\-=,、]\s*zh", low):
        pairs.add("zh-z")
    if re.search(r"ch\s*[/~\-=,、]\s*c\b|\bc\s*[/~\-=,、]\s*ch", low):
        pairs.add("ch-c")
    if re.search(r"sh\s*[/~\-=,、]\s*s\b|\bs\s*[/~\-=,、]\s*sh", low):
        pairs.add("sh-s")
    if re.search(r"-?\bn\s*[/~=,、]\s*-?ng\b|-?\bng\s*[/~=,、]\s*-?n\b|-n\s*/\s*-ng", low):
        pairs.add("n-ng")
    if re.search(r"\bl\s*[/~\-=,、]\s*n\b|\bn\s*[/~\-=,、]\s*l\b", low) or "鼻边" in compact:
        pairs.add("l-n")
    if "平翘舌" in compact or "平翹舌" in compact:
        pairs |= {"zh-z", "ch-c", "sh-s"}
    if "前后鼻" in compact or "前後鼻" in compact:
        pairs.add("n-ng")
    if not pairs:
        words = set(re.findall(r"[a-z]+", low))
        if any(
            (tok in words) if tok.isascii() else (tok in compact)
            for tok in _ACCENT_REGION_TOKENS
        ):
            pairs = set(SOUTHERN_ACCENT_PAIRS)
    return pairs


def accent_normalize_syllable(syl: str, pairs: set[str]) -> str:
    """Fold one TONE3 pinyin syllable so accent-merged sounds compare equal."""
    if not pairs or not syl:
        return syl
    tone = ""
    if syl[-1].isdigit():
        syl, tone = syl[:-1], syl[-1]
    if "zh-z" in pairs and syl.startswith("zh"):
        syl = "z" + syl[2:]
    elif "ch-c" in pairs and syl.startswith("ch"):
        syl = "c" + syl[2:]
    elif "sh-s" in pairs and syl.startswith("sh"):
        syl = "s" + syl[2:]
    if "l-n" in pairs and syl.startswith("l"):
        syl = "n" + syl[1:]
    if "n-ng" in pairs and syl.endswith("ng") and len(syl) > 2:
        syl = syl[:-1]
    return syl + tone


def load_hints(
    infile: Path, md_arg: Path | None, common_arg: Path | None = None
) -> TranscriptHints | None:
    path = md_arg.expanduser().resolve() if md_arg else sidecar_md_path(infile)
    if not path.exists() and md_arg is None:
        # e.g. 'lecture_trans-revised.txt' -> 'lecture.md'
        alt = find_sidecar_md(infile)
        if alt is not None:
            path = alt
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
    if hints.accent:
        pairs = ", ".join(sorted(hints.accent_pairs)) or "no known pairs"
        print(f"  accent: {hints.accent} -> tolerant pinyin: {pairs}", file=sys.stderr)
    common_path = find_common_terms_md(infile, common_arg)
    if common_path is not None and common_path != path.resolve():
        merge_common_hints(hints, parse_hints(common_path))
        print(f"Merged shared terms: {common_path}", file=sys.stderr)
        if hints.common_words:
            print(f"  common words (merged): {', '.join(hints.common_words)}", file=sys.stderr)
        if hints.hotwords:
            print(f"  hotwords (merged): {', '.join(hints.hotwords)}", file=sys.stderr)
    elif hints.hotwords:
        print(f"  hotwords: {', '.join(hints.hotwords)}", file=sys.stderr)
    return hints


COMMON_TERMS_NAME = "common-terms.md"


def find_common_terms_md(infile: Path, override: Path | None = None) -> Path | None:
    """Shared terms file: --common-md PATH, else common-terms.md in the lecture root
    (the parent of the lecture folder that holds infile)."""
    if override is not None:
        path = override.expanduser().resolve()
        if not path.is_file():
            die(f"Shared terms file not found: {path}")
        return path
    candidate = infile.resolve().parent.parent / COMMON_TERMS_NAME
    return candidate if candidate.is_file() else None


def merge_common_hints(hints: TranscriptHints, common: TranscriptHints) -> TranscriptHints:
    """Merge shared common-terms.md into the lecture's hints.

    Lecture settings win for language, topic and accent. Term lists are combined
    and deduplicated, lecture terms first. Hotwords stay hotword-only.
    """
    hints.common_source = common.source
    if not hints.language_label and common.language_label:
        hints.language_label = common.language_label
        hints.language_code = common.language_code
        hints.script = common.script
    elif hints.language_label and not hints.script and common.script and (
        hints.language_code == common.language_code
    ):
        hints.script = common.script
    if not hints.topic and common.topic:
        hints.topic = common.topic
    if not hints.accent and common.accent:
        hints.accent = common.accent
        hints.accent_pairs = set(common.accent_pairs)
    hints.keywords = list(dict.fromkeys([*hints.keywords, *common.keywords]))
    hints.common_words = list(dict.fromkeys([*hints.common_words, *common.common_words]))
    hints.hotwords = list(dict.fromkeys([*hints.hotwords, *common.hotwords]))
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
    # Priority: script cue, keywords, common words, topic-implied terms, topic.
    # Whole terms are added only while the prompt stays under PROMPT_CHAR_LIMIT.
    if hints.script == "simplified":
        prompt = "以下是普通话简体中文。"
    elif hints.script == "traditional":
        prompt = "以下是國語繁體中文。"
    else:
        prompt = ""
    terms = list(
        dict.fromkeys(
            t.strip()
            for t in [*hints.keywords, *hints.common_words, *topic_extra_terms(hints)]
            if t and t.strip()
        )
    )
    picked: list[str] = []
    for term in terms:
        trial = prompt + "、".join([*picked, term]) + "。"
        if len(trial) > PROMPT_CHAR_LIMIT:
            break
        picked.append(term)
    if picked:
        prompt += "、".join(picked) + "。"
    if hints.topic:
        trial = prompt + f"这一课讲{hints.topic.strip()}。"
        if len(trial) <= PROMPT_CHAR_LIMIT:
            prompt = trial
    prompt = prompt.strip()
    return prompt[:PROMPT_CHAR_LIMIT] or None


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


_PYPINYIN_WARNED = False


def _pinyin_join(text: str, accent_pairs: set[str] | None = None) -> str | None:
    global _PYPINYIN_WARNED
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        if not _PYPINYIN_WARNED:
            _PYPINYIN_WARNED = True
            print(
                "Warning: pypinyin is not installed; homophone fixes are disabled.\n"
                "  python3 -m pip install pypinyin",
                file=sys.stderr,
            )
        return None
    syllables = lazy_pinyin(text, style=Style.TONE3)
    if accent_pairs:
        syllables = [accent_normalize_syllable(s, accent_pairs) for s in syllables]
    return "".join(syllables)


def apply_pinyin_glossary(
    text: str, terms: list[str], accent_pairs: set[str] | None = None
) -> str:
    """Replace same-length spans whose pinyin is the glossary term (or 1–2 off).

    Catches ASR homophones: 比化 -> 笔画, 用比 -> 用笔.

    Tightened (VID feedback): two-character terms only replace a span whose
    pinyin is identical, tones included. The old 1-edit tolerance on pinyin
    rewrote correct ordinary words (所以画 -> 所笔画, 可以 -> 可笔, 几笔 -> 起笔,
    说法 -> 书法, 或者 -> 画者, 树形出来 -> 树行书来). Longer terms keep a tolerance
    of 2, but only when the span shares at least one character with the term.
    Spans that are not all Han characters are never replaced. A missed
    correction is preferred over corrupting correct text.
    With accent_pairs (from the .md Accent: line), sounds the speaker merges
    (zh/z, ch/c, sh/s, -n/-ng, ...) are folded before comparing: a span whose
    folded pinyin equals the term's folded pinyin (same tones) also matches,
    e.g. 宗分 (zong1 fen1) -> 中锋 (zhong1 feng1).
    """
    glossary = [t for t in dict.fromkeys(terms) if len(t) >= 2]
    if not glossary or not text:
        return text
    pairs = set(accent_pairs or ())
    py_term = {t: _pinyin_join(t) for t in glossary}
    # Accent-folded pinyin: only an exact folded match counts (tones included),
    # so the extra tolerance cannot snowball into loose near-misses.
    py_fold = {t: _pinyin_join(t, pairs) for t in glossary} if pairs else {}
    if not any(py_term.values()):
        return text
    glossary.sort(key=len, reverse=True)

    def close_enough(window: str, term: str, win_py: str, target_py: str) -> bool:
        if not (_HAN_ONLY_RE.match(window) and _HAN_ONLY_RE.match(term)):
            return False
        if win_py == target_py:
            return True  # exact homophone, e.g. 比化 -> 笔画
        if len(term) <= 2:
            return False
        # 3+ chars: near pinyin only if the span shares a character with the term.
        if not set(window) & set(term):
            return False
        return _levenshtein(win_py, target_py) <= 2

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
                if window == term or window in REAL_WORD_SPANS:
                    for j in range(n):
                        used[i + j] = True
                    i += n
                    continue
                win_py = _pinyin_join(window)
                if not win_py:
                    i += 1
                    continue
                accent_hit = bool(pairs) and _pinyin_join(window, pairs) == py_fold.get(term)
                if not (_HAN_ONLY_RE.match(window) and _HAN_ONLY_RE.match(term)):
                    i += 1
                    continue
                if accent_hit or close_enough(window, term, win_py, target_py):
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
    # 比划 (gesture) is a real word; never turn it into 笔划/笔画.
    replacements = [(w, r) for w, r in replacements if w not in REAL_WORD_SPANS]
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
                if window == term or window in REAL_WORD_SPANS:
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


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_HAN_ONLY_RE = re.compile(r"^[\u4e00-\u9fff]+$")
REAL_WORD_SPANS = {"比划"}  # real words that must not be "corrected"
_KANA_HANGUL_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af]")


def effective_script(
    hints: TranscriptHints | None, language: str | None, text: str = ""
) -> str | None:
    """Script to normalise to: the .md choice, else Simplified for Chinese.

    With no .md (or an .md that says just "Chinese"), Chinese output defaults
    to Simplified. Detected Chinese = Han characters with no kana/hangul.
    """
    if hints is not None and hints.script:
        return hints.script
    lang = language or (hints.language_code if hints else None)
    if lang == "zh":
        return "simplified"
    if lang is None and text and _CJK_RE.search(text) and not _KANA_HANGUL_RE.search(text):
        return "simplified"
    return None


def polish_transcript(
    text: str, hints: TranscriptHints | None, language: str | None = None
) -> str:
    if not text:
        return text
    text = convert_script(text, effective_script(hints, language, text))
    if hints is None:
        return text
    terms = correction_terms(hints)
    # Hide real words such as 比划 from every correction pass (e.g. 用比划
    # contains 用比, which would otherwise become 用笔划).
    masks = {w: chr(0xE000 + k) for k, w in enumerate(sorted(REAL_WORD_SPANS))}
    for w, m in masks.items():
        text = text.replace(w, m)
    text = apply_char_confusions(text, terms)
    text = apply_glossary(text, terms)
    text = apply_pinyin_glossary(text, terms, hints.accent_pairs)
    for w, m in masks.items():
        text = text.replace(m, w)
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


def _ai_language_description(hints: TranscriptHints | None, language: str | None) -> str:
    if hints is not None and hints.language_label:
        return hints.language_label
    script = effective_script(hints, language)
    if script == "simplified":
        return "Simplified Chinese"
    if script == "traditional":
        return "Traditional Chinese"
    return {"zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean"}.get(
        language or "", language or "the original language"
    )


def build_ai_system_prompt(hints: TranscriptHints | None, language: str | None = None) -> str:
    lang = _ai_language_description(hints, language)
    vocab: list[str] = []
    if hints:
        vocab = correction_terms(hints)
        if hints.topic:
            vocab.insert(0, hints.topic)
    parts = [
        f"You correct {lang} speech-to-text from a lecture.",
        f"Write the output in {lang}.",
        "Keep every [HH:MM:SS] timestamp exactly. Do not add, drop, merge, split, or "
        "reorder lines; return exactly one output line per input line.",
        "Do not translate. Fix homophones and likely ASR errors.",
    ]
    if hints and hints.topic:
        parts.append(f"Topic: {hints.topic}.")
    if hints and hints.accent:
        pair_txt = ", ".join(p.replace("-", "/") for p in sorted(hints.accent_pairs))
        parts.append(
            f"The speaker's accent: {hints.accent}."
            + (f" She may merge these sounds: {pair_txt}; when a word looks wrong, "
               "consider the word with the other sound of each pair." if pair_txt else "")
        )
    if vocab:
        parts.append("Prefer these domain words when the audio could match them: " + "、".join(vocab) + "。")
    return " ".join(parts)


_TS_PREFIX_RE = re.compile(r"^\s*(\[[^\]]+\])")


def _merge_ai_batch(batch: list[str], fixed: list[str]) -> tuple[list[str], int]:
    """Align corrected lines to originals by timestamp; keep originals where unmatched.

    Returns (merged_lines, n_kept_original).
    """
    queues: dict[str, list[str]] = {}
    for ln in fixed:
        m = _TS_PREFIX_RE.match(ln)
        if m:
            queues.setdefault(m.group(1), []).append(ln)
    merged: list[str] = []
    kept = 0
    for orig in batch:
        m = _TS_PREFIX_RE.match(orig)
        q = queues.get(m.group(1)) if m else None
        if q:
            merged.append(q.pop(0))
        else:
            merged.append(orig)
            kept += 1
    return merged, kept


def ai_correct_transcript(
    text: str, hints: TranscriptHints | None, language: str | None = None
) -> str:
    """Optional LLM pass (XAI_API_KEY) to fix remaining ASR errors."""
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
    system = build_ai_system_prompt(hints, language)
    lines = text.splitlines()
    out: list[str] = []
    batch_size = 25

    def ask(batch: list[str], strict: bool) -> list[str]:
        note = (
            f"Return exactly {len(batch)} lines, one per input line, same order, "
            "each starting with its original timestamp."
            if strict
            else "Return only the lines."
        )
        payload = json.dumps(
            {
                "model": model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": f"Correct this transcript. {note}\n" + "\n".join(batch),
                    },
                ],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{base}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        return [ln.rstrip() for ln in content.splitlines() if ln.strip()]

    total_kept = 0
    for i in range(0, len(lines), batch_size):
        batch = lines[i : i + batch_size]
        span = f"{i + 1}–{i + len(batch)}"
        print(f"  AI correcting lines {span}/{len(lines)}", file=sys.stderr)
        try:
            fixed = ask(batch, strict=False)
            if len(fixed) != len(batch):
                print(
                    f"  warning: AI returned {len(fixed)} lines for {len(batch)} "
                    f"(lines {span}); retrying once",
                    file=sys.stderr,
                )
                fixed = ask(batch, strict=True)
            if len(fixed) == len(batch):
                out.extend(fixed)
                continue
            merged, kept = _merge_ai_batch(batch, fixed)
            total_kept += kept
            print(
                f"  warning: AI line count still mismatched (lines {span}); "
                f"matched by timestamp, kept {kept} original line(s)",
                file=sys.stderr,
            )
            out.extend(merged)
        except Exception as exc:
            total_kept += len(batch)
            print(
                f"  warning: AI correction failed on lines {span} ({exc}); keeping original",
                file=sys.stderr,
            )
            out.extend(batch)
    if total_kept:
        print(f"  AI pass kept {total_kept} line(s) uncorrected", file=sys.stderr)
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


_TRANS_SUFFIX_RE = re.compile(r"[_-]trans(?:[-_ ][^/]*)?$", re.IGNORECASE)


def transcript_base_stem(path: Path) -> str:
    """'lecture_trans-en.txt' / 'lecture_trans.txt' -> 'lecture'.

    Also strips any '_trans-*' variant: _trans-revised, _trans-paraformer,
    _trans-revised-en-ai, _trans_cx, '_trans copy', ...
    """
    stem = path.stem
    m = _TRANS_SUFFIX_RE.search(stem)
    if m and m.start() > 0:
        return stem[: m.start()]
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
        # With a carried prompt, -mc also caps the prompt, so allow it room.
        "-mc",
        str(WHISPER_PROMPT_CTX) if prompt else "0",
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


def grok_stt_keyterms(hints: TranscriptHints | None) -> list[str]:
    """Domain terms for Grok STT keyterm biasing (max 100, 50 chars each)."""
    if hints is None:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for term in correction_terms(hints):
        t = term.strip()
        if not t or t in seen or len(t) > GROK_STT_KEYTERM_CHARS:
            continue
        seen.add(t)
        terms.append(t)
        if len(terms) >= GROK_STT_MAX_KEYTERMS:
            break
    return terms


def _join_stt_tokens(tokens: list[str]) -> str:
    parts = [t.strip() for t in tokens if t and t.strip()]
    if not parts:
        return ""
    blob = "".join(parts)
    if re.search(r"[\u4e00-\u9fff]", blob):
        s = "".join(parts)
        s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
        return s
    return " ".join(parts)


def grok_words_to_transcript(words: list[dict], *, gap_s: float = 0.8, max_span_s: float = 10.0) -> str:
    """Group word-level STT timestamps into [HH:MM:SS] cue lines."""
    cues: list[Cue] = []
    current: list[tuple[str, float, float]] = []

    def flush() -> None:
        if not current:
            return
        start = current[0][1]
        text = _join_stt_tokens([w[0] for w in current])
        if text:
            cues.append(Cue(start, current[-1][2], text))
        current.clear()

    for raw in words:
        token = str(raw.get("text") or "").strip()
        if not token:
            continue
        try:
            start = float(raw.get("start") or 0.0)
            end = float(raw.get("end") or start)
        except (TypeError, ValueError):
            continue
        if current:
            prev_tok, _prev_start, prev_end = current[-1]
            gap = start - prev_end
            span = end - current[0][1]
            ended = prev_tok.endswith(("。", "！", "？", ".", "!", "?", "；"))
            if gap >= gap_s or span >= max_span_s or ended:
                flush()
        current.append((token, start, end))
    flush()
    return cues_to_transcript(cues)


def _multipart_stt_body(
    fields: list[tuple[str, str]],
    filename: str,
    file_bytes: bytes,
    content_type: str,
) -> tuple[bytes, str]:
    boundary = "----GrokSTT" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    chunks.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), boundary


def _stt_form_fields(
    language: str | None, keyterms: list[str], *, include_language: bool
) -> list[tuple[str, str]]:
    fields: list[tuple[str, str]] = [("model", GROK_STT_MODEL)]
    lang = (language or "").strip().lower()
    if include_language and lang:
        fields.append(("language", lang))
        if lang in STT_FORMAT_LANGUAGES:
            fields.append(("format", "true"))
    for term in keyterms:
        fields.append(("keyterm", term))
    return fields


def transcribe_grok_stt(
    audio: Path,
    language: str | None,
    keyterms: list[str] | None = None,
) -> str:
    """Batch-transcribe a local audio file with Grok Voice Transcribe 2.0."""
    load_env_files()
    key = os.environ.get("XAI_API_KEY")
    if not key:
        return ""
    keyterms = keyterms or []
    size_mb = audio.stat().st_size / (1024 * 1024)
    if audio.stat().st_size > 500 * 1024 * 1024:
        die(
            f"Audio file is {size_mb:.0f} MB; Grok Transcribe accepts at most 500 MB."
        )
    print(
        f"Transcribing with Grok Voice Transcribe 2.0 ({size_mb:.1f} MB) ...",
        file=sys.stderr,
    )
    if language:
        print(f"  language: {language}", file=sys.stderr)
    if keyterms:
        shown = "、".join(keyterms[:12])
        extra = f" (+{len(keyterms) - 12} more)" if len(keyterms) > 12 else ""
        print(f"  keyterms: {shown}{extra}", file=sys.stderr)

    file_bytes = audio.read_bytes()
    filename = audio.name or "audio.wav"
    suffix = audio.suffix.lower()
    content_type = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
        ".mp4": "video/mp4",
        ".ogg": "audio/ogg",
    }.get(suffix, "application/octet-stream")
    duration_s = media_duration_seconds(audio)
    timeout = max(300.0, duration_s + 120.0)

    def post(include_language: bool) -> dict:
        fields = _stt_form_fields(language, keyterms, include_language=include_language)
        body, boundary = _multipart_stt_body(fields, filename, file_bytes, content_type)
        request = urllib.request.Request(
            GROK_STT_URL,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    include_lang = bool(language)
    try:
        data = post(include_lang)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:800]
        except Exception:
            pass
        if include_lang and exc.code == 400:
            print(
                f"  Grok STT rejected language={language!r}; retrying without it",
                file=sys.stderr,
            )
            try:
                data = post(False)
            except urllib.error.HTTPError as exc2:
                detail = ""
                try:
                    detail = exc2.read().decode("utf-8", errors="replace")[:800]
                except Exception:
                    pass
                print(
                    f"  Grok Transcribe HTTP {exc2.code}: {detail or exc2.reason}",
                    file=sys.stderr,
                )
                return ""
        else:
            print(
                f"  Grok Transcribe HTTP {exc.code}: {err_body or exc.reason}",
                file=sys.stderr,
            )
            return ""
    except Exception as exc:
        print(f"  Grok Transcribe failed: {exc}", file=sys.stderr)
        return ""

    detected = data.get("language")
    dur = data.get("duration")
    if detected or dur is not None:
        extra = []
        if detected:
            extra.append(str(detected))
        if dur is not None:
            extra.append(f"{dur}s")
        print(f"  Grok STT: {', '.join(extra)}", file=sys.stderr)

    words = data.get("words") or []
    if words:
        text = grok_words_to_transcript(words)
        if text.strip():
            return text
    raw = (data.get("text") or "").strip()
    if not raw:
        return ""
    return raw + "\n"


# Domain hotwords for Chinese painting lectures. Paraformer only: they bias
# decoding and are never used by the fuzzy glossary replacement.
PAINTING_HOTWORDS = [
    "皴法",
    "皴擦点染",
    "赭石",
    "钛白",
    "花青",
    "藤黄",
    "酞青蓝",
    "树冠",
    "焦墨",
    "渴笔",
    "没骨",
    "中锋",
]


def is_painting_lecture(hints: TranscriptHints | None) -> bool:
    if hints is None:
        return False
    blob = " ".join(
        x for x in (hints.topic, *hints.keywords, *hints.common_words) if x
    )
    return any(k in blob for k in ("中国画", "Chinese Painting", "山水", "花鸟", "painting"))


def funasr_hotwords(hints: TranscriptHints | None) -> str:
    """Space-separated hotwords for Paraformer: .md keywords + common words + topic terms.

    Chinese painting lectures also get PAINTING_HOTWORDS.
    """
    if hints is None:
        return ""
    terms = [*hints.keywords, *hints.common_words, *correction_terms(hints)]
    if hints.hotwords:
        # Hotwords from the .md files (e.g. shared common-terms.md).
        terms = [*terms, *hints.hotwords]
    elif hints.common_source is None and is_painting_lecture(hints):
        # No shared file: built-in painting hotwords, as before.
        terms = [*terms, *PAINTING_HOTWORDS]
    seen: list[str] = []
    for term in terms:
        # "山水-龚贤笔法" -> "山水", "龚贤笔法": hotwords must be single phrases.
        for t in re.split(r"[\s\-—_、，,;；:：·《》<>()（）\[\]【】]+", term):
            t = t.strip()
            parts = [t]
            # "龚贤笔法" / "王翚风格" -> also the bare name "龚贤" / "王翚".
            for suffix in ("笔法", "风格", "画法", "技法"):
                if t.endswith(suffix) and len(t) > len(suffix) + 1:
                    parts.append(t[: -len(suffix)])
            for part in parts:
                if part and part not in seen:
                    seen.append(part)
    return " ".join(seen[:100])


def transcribe_funasr(engine: str, audio: Path, hints: TranscriptHints | None) -> str:
    """Run a local FunASR engine via funasr_asr.py in VIDS_ASR_PYTHON's env."""
    py = Path(os.environ.get("VIDS_ASR_PYTHON") or FUNASR_PYTHON_DEFAULT).expanduser()
    if not py.exists():
        die(
            f"--asr {engine} needs the FunASR env at {py}.\n"
            "  Set VIDS_ASR_PYTHON to a python with funasr + torch installed."
        )
    if not FUNASR_HELPER.exists():
        die(f"Missing helper: {FUNASR_HELPER}")
    hot = funasr_hotwords(hints) if engine == "paraformer" else ""
    print(f"Transcribing with FunASR {engine} ({py}) ...", file=sys.stderr)
    if hot:
        print(f"  hotwords: {hot[:80]}{' ...' if len(hot) > 80 else ''}", file=sys.stderr)
    out_json = audio.with_name(f"{engine}.json")
    cmd = [str(py), str(FUNASR_HELPER), "--engine", engine]
    if hot:
        cmd += ["--hotwords", hot]
    cmd += [str(audio), str(out_json)]
    env = dict(os.environ)
    env.pop("XAI_API_KEY", None)  # the helper never needs it
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0 or not out_json.exists():
        die(f"FunASR {engine} failed (exit {result.returncode}).")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    cues = [
        Cue(float(c["start"]), c.get("end"), str(c["text"]))
        for c in data.get("cues", [])
        if str(c.get("text", "")).strip()
    ]
    return cues_to_transcript(cues)


def transcribe_audio(
    infile: Path,
    audio: Path,
    model: str,
    language: str | None,
    prompt: str | None = None,
    chunk_ms: int = WHISPER_CHUNK_MS,
    on_progress: Callable[[str], None] | None = None,
    asr: str = "auto",
    hints: TranscriptHints | None = None,
) -> str:
    if asr in FUNASR_ENGINES:
        text = transcribe_funasr(asr, audio, hints)
        if not text.strip():
            die(f"FunASR {asr} returned no text.")
        return text

    load_env_files()
    key = os.environ.get("XAI_API_KEY")
    want_grok = asr == "grok" or (asr == "auto" and bool(key))
    if asr == "grok" and not key:
        die(
            "Grok Voice Transcribe 2.0 needs XAI_API_KEY.\n"
            "  export XAI_API_KEY=xai-...\n"
            "  or put it in a .env file next to transcript.py"
        )
    if want_grok and key:
        text = transcribe_grok_stt(audio, language, grok_stt_keyterms(hints))
        if text.strip():
            return text
        if asr == "grok":
            die("Grok Voice Transcribe 2.0 returned no text.")
        print(
            "Grok Transcribe produced no text; falling back to Whisper.",
            file=sys.stderr,
        )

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
        "--common-md",
        type=Path,
        default=None,
        help=(
            "Shared terms file merged with the lecture .md "
            "(default: common-terms.md in the lecture root, if it exists)."
        ),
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
        "--asr",
        choices=("auto", "grok", "whisper", *FUNASR_ENGINES),
        default="auto",
        help=(
            "Speech-to-text engine: grok (Grok Voice Transcribe 2.0), whisper, "
            "paraformer / sensevoice (local FunASR via VIDS_ASR_PYTHON, default "
            "~/.venvs/asr/bin/python), or auto (Grok when XAI_API_KEY is set, "
            "else Whisper)."
        ),
    )
    parser.add_argument(
        "--ai",
        action="store_true",
        help="After ASR, ask Grok (XAI_API_KEY) to fix remaining Chinese errors using the .md vocabulary.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    load_env_files()
    infile: Path = args.infile.expanduser().resolve()
    if not infile.exists():
        die(f"Input file not found: {infile}")
    if not infile.is_file():
        die(f"Not a file: {infile}")

    ffmpeg = which_or_die("ffmpeg", "Install it with: brew install ffmpeg")
    ffprobe = which_or_die("ffprobe", "Install it with: brew install ffmpeg")

    outfile = output_path_for(infile)
    hints = load_hints(infile, args.md, args.common_md)
    language = args.language or (hints.language_code if hints else None)
    prompt = build_initial_prompt(hints)

    streams = ffprobe_streams(ffprobe, infile)
    kinds = {s.get("codec_type") for s in streams}

    if not args.force_asr and "subtitle" in kinds:
        print("Found embedded subtitles; extracting ...", file=sys.stderr)
        srt = extract_subtitles(ffmpeg, infile)
        if srt:
            text = polish_transcript(srt_to_transcript(srt), hints, language)
            outfile.write_text(text, encoding="utf-8")
            print(f"Wrote {outfile}")
            return 0
        print("Subtitle extraction failed; falling back to speech-to-text.", file=sys.stderr)

    if "audio" not in kinds:
        die(f"No audio or subtitle stream in {infile}")

    if args.asr == "grok" and not os.environ.get("XAI_API_KEY"):
        die(
            "Grok Voice Transcribe 2.0 needs XAI_API_KEY.\n"
            "  export XAI_API_KEY=xai-...\n"
            "  or put it in a .env file next to transcript.py"
        )

    def save_progress(raw: str) -> None:
        outfile.write_text(polish_transcript(raw, hints, language), encoding="utf-8")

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
            asr=args.asr,
            hints=hints,
        )

    if not text.strip():
        print(
            "Warning: transcription is empty (no speech detected?).",
            file=sys.stderr,
        )
        text = ""
    else:
        text = polish_transcript(text, hints, language)
        if args.ai:
            text = ai_correct_transcript(text, hints, language)
            text = polish_transcript(text, hints, language)

    outfile.write_text(text, encoding="utf-8")
    print(f"Wrote {outfile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
