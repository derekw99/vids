#!/usr/bin/env python3
"""Translate a timestamped transcript into English.

Usage:
    python3 trans-to-eng.py infile_trans.txt

Writes infile_trans-en.txt next to the input, keeping [HH:MM:SS] timing.
Keywords from infile.md are kept as "English (中文)" so subtitles can show both.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transcript as tr

# Domain glossary for this project's keywords; unknown keywords are translated.
KEYWORD_EN = {
    "王翚": "Wang Hui",
    "王翬": "Wang Hui",
    "王石谷": "Wang Shigu",
    "篆书": "seal script",
    "篆書": "seal script",
    "甲骨文": "oracle bone script",
}

TOKEN_RE = re.compile(r"⟦\s*KW\s*(\d+)\s*⟧", re.I)
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
# Keep request URLs well under common 4-8 KB limits. Chinese text is ~9 URL
# chars per character, so the old 1,200-character batches made ~10,000-char
# URLs and failed with HTTP 414.
MAX_URL_CHARS = 1800
GOOGLE_URL = "https://translate.google.com/m?"
MYMEMORY_URL = "https://api.mymemory.translated.net/get?"


def load_keywords(md_path: Path | None) -> list[str]:
    if md_path is None:
        return []
    hints = tr.parse_hints(md_path)
    # Longest first so 王石谷 wins over a shorter overlap.
    terms = sorted(set(hints.keywords), key=len, reverse=True)
    return [t for t in terms if t]


def simplify(text: str) -> str:
    return tr.convert_script(text, "simplified")


def http_get(url: str, timeout: float = 25.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def google_url(text: str, sl: str = "zh-CN", tl: str = "en") -> str:
    return GOOGLE_URL + urllib.parse.urlencode({"sl": sl, "tl": tl, "q": text})


def mymemory_url(text: str, sl: str = "zh-CN", tl: str = "en") -> str:
    return MYMEMORY_URL + urllib.parse.urlencode({"q": text, "langpair": f"{sl}|{tl}"})


def request_url_length(text: str) -> int:
    """Length of the longer request URL (Google or MyMemory) for this text."""
    return max(len(google_url(text)), len(mymemory_url(text)))


def translate_google_mobile(text: str, sl: str = "zh-CN", tl: str = "en") -> str:
    url = google_url(text, sl, tl)
    page = http_get(url)
    match = re.search(
        r'class="result-container">(.*?)</div>', page, flags=re.S
    )
    if not match:
        raise RuntimeError("Google Translate page had no result-container")
    return html.unescape(re.sub(r"<[^>]+>", "", match.group(1))).strip()


def translate_mymemory(text: str, sl: str = "zh-CN", tl: str = "en") -> str:
    data = json.loads(http_get(mymemory_url(text, sl, tl)))
    status = data.get("responseStatus")
    details = str(data.get("responseDetails") or "")
    out = (data.get("responseData") or {}).get("translatedText") or ""
    out = html.unescape(out).strip()
    # Quota errors arrive as HTTP 200 with a warning inside translatedText.
    if data.get("quotaFinished") or str(status) != "200":
        raise RuntimeError(
            f"MyMemory error (status {status}, quotaFinished={data.get('quotaFinished')}): {details[:120] or out[:120]}"
        )
    if not out:
        raise RuntimeError("MyMemory returned an empty translation")
    if "MYMEMORY WARNING" in out.upper() or "QUERY LENGTH LIMIT" in out.upper():
        raise RuntimeError(f"MyMemory warning instead of a translation: {out[:120]}")
    return out


def translate_text(text: str) -> str:
    if not text.strip():
        return text
    # Already English (no CJK): leave as-is.
    if not re.search(r"[\u4e00-\u9fff]", text):
        return text
    last_err: Exception | None = None
    for attempt, (fn, backend) in enumerate(
        (
            (translate_google_mobile, "google"),
            (translate_google_mobile, "google"),
            (translate_mymemory, "mymemory"),
        )
    ):
        try:
            out = fn(text)
            _BACKEND_COUNTS[backend] = _BACKEND_COUNTS.get(backend, 0) + 1
            if backend != "google":
                print(f"    (translated via {backend})", file=sys.stderr)
            return out
        except Exception as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Translation failed: {last_err}")


_BACKEND_COUNTS: dict[str, int] = {}


def translate_keyword(zh: str, cache: dict[str, str]) -> str:
    key = simplify(zh)
    if key in cache:
        return cache[key]
    if zh in KEYWORD_EN:
        cache[key] = KEYWORD_EN[zh]
        return cache[key]
    if key in KEYWORD_EN:
        cache[key] = KEYWORD_EN[key]
        return cache[key]
    try:
        en = translate_text(key)
    except Exception:
        en = key
    en = en.strip().strip(".")
    cache[key] = en or key
    return cache[key]


def protect_keywords(text: str, keywords: list[str]) -> tuple[str, list[str]]:
    """Replace keyword spans with tokens. Returns (templated, matched_zh_list)."""
    if not keywords:
        return text, []
    found: list[str] = []

    def repl(match: re.Match[str]) -> str:
        found.append(match.group(0))
        return f"⟦KW{len(found) - 1}⟧"

    # Keywords may appear in traditional or simplified form.
    variants: list[str] = []
    seen: set[str] = set()
    for word in keywords:
        for form in (word, simplify(word)):
            if form and form not in seen:
                seen.add(form)
                variants.append(form)
    variants.sort(key=len, reverse=True)
    pattern = "|".join(re.escape(v) for v in variants)
    templated = re.sub(pattern, repl, text)
    return templated, found


def restore_keywords(
    translated: str, matched_zh: list[str], kw_en: dict[str, str]
) -> str:
    def repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if idx >= len(matched_zh):
            return match.group(0)
        zh = simplify(matched_zh[idx])
        en = kw_en.get(zh) or translate_keyword(zh, kw_en)
        return f"{en} ({zh})"

    out = TOKEN_RE.sub(repl, translated)
    # If a token vanished, append any unused keywords once.
    used = {int(m.group(1)) for m in TOKEN_RE.finditer(translated)}
    missing = [
        f"{kw_en.get(simplify(zh), zh)} ({simplify(zh)})"
        for i, zh in enumerate(matched_zh)
        if i not in used and f"({simplify(zh)})" not in out
    ]
    if missing and TOKEN_RE.search(translated) is None and matched_zh:
        # Tokens were all stripped; try not to duplicate if English already present.
        extras = [m for m in missing if m.split(" (")[0].lower() not in out.lower()]
        if extras:
            out = (out.rstrip() + " " + " ".join(extras)).strip()
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def translate_line(text: str, keywords: list[str], kw_en: dict[str, str]) -> str:
    simplified = simplify(text)
    templated, matched = protect_keywords(simplified, keywords)
    translated = translate_text(templated)
    return restore_keywords(translated, matched, kw_en)


def translate_lines(
    lines: list[str], keywords: list[str], kw_en: dict[str, str]
) -> list[str]:
    """Translate cue texts, batching lines that have no keywords."""
    out: list[str | None] = [None] * len(lines)
    plain_idx: list[int] = []
    for i, line in enumerate(lines):
        simplified = simplify(line)
        _, matched = protect_keywords(simplified, keywords)
        if matched:
            print(f"  translating cue {i + 1}/{len(lines)} (keywords)", file=sys.stderr)
            out[i] = translate_line(line, keywords, kw_en)
            time.sleep(0.15)
        else:
            plain_idx.append(i)

    def flush(batch_i: list[int]) -> None:
        if not batch_i:
            return
        payload = "\n".join(simplify(lines[j]) for j in batch_i)
        print(
            f"  translating cues {batch_i[0] + 1}-{batch_i[-1] + 1}/{len(lines)}",
            file=sys.stderr,
        )
        try:
            translated = translate_text(payload)
            parts = translated.splitlines()
            if len(parts) == len(batch_i):
                for j, part in zip(batch_i, parts):
                    out[j] = part.strip()
                return
        except Exception as exc:
            print(f"  batch failed ({exc}); falling back per line", file=sys.stderr)
        for j in batch_i:
            out[j] = translate_line(lines[j], keywords, kw_en)
            time.sleep(0.15)

    batch: list[int] = []
    for i in plain_idx:
        if batch:
            candidate = "\n".join(simplify(lines[j]) for j in [*batch, i])
            if request_url_length(candidate) > MAX_URL_CHARS:
                flush(batch)
                time.sleep(0.2)
                batch = []
        batch.append(i)
    flush(batch)
    if _BACKEND_COUNTS:
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(_BACKEND_COUNTS.items()))
        print(f"  translation requests by backend: {summary}", file=sys.stderr)
    return [item if item is not None else lines[i] for i, item in enumerate(out)]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate infile_trans.txt to infile_trans-en.txt."
    )
    parser.add_argument(
        "infile",
        type=Path,
        help="Timestamped transcript (e.g. infile_trans.txt)",
    )
    parser.add_argument(
        "--md",
        type=Path,
        default=None,
        help="Sidecar markdown with Keywords (default: infile.md)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output path (default: infile_trans-en.txt)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    infile = args.infile.expanduser().resolve()
    if not infile.is_file():
        tr.die(f"Input file not found: {infile}")

    outfile = (
        args.output.expanduser().resolve()
        if args.output
        else tr.english_transcript_path(infile)
    )
    md_path = args.md.expanduser().resolve() if args.md else tr.find_sidecar_md(infile)
    keywords = load_keywords(md_path)
    if md_path:
        print(f"Keywords from {md_path}: {', '.join(keywords) or '(none)'}", file=sys.stderr)
    else:
        print("No sidecar .md found; translating without a keyword list.", file=sys.stderr)

    kw_en: dict[str, str] = dict(KEYWORD_EN)
    for word in keywords:
        translate_keyword(word, kw_en)

    raw = infile.read_text(encoding="utf-8")
    cues = tr.parse_cues(raw)
    if not cues:
        tr.die(f"No timestamped cues in {infile}")

    texts = [c.text for c in cues]
    translated = translate_lines(texts, keywords, kw_en)

    lines = [
        tr.format_cue_line(cue.start, text)
        for cue, text in zip(cues, translated)
    ]
    outfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {outfile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
