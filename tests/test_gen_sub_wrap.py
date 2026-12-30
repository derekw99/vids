#!/usr/bin/env python3
"""Quick checks for bilingual subtitle wrapping in gen-sub.py.

Run: python3 tests/test_gen_sub_wrap.py
"""
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location("gen_sub", HERE.parent / "gen-sub.py")
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)

failures = []


def check(cond, msg):
    if not cond:
        failures.append(msg)


def latin_split(lines):
    for a, b in zip(lines, lines[1:]):
        if a and b and a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum():
            return True
    return False


# 1. Latin words inside Chinese stay whole (松鹤 cue at 01:37:29).
zh = "但是就说你能够理解这个哪种颜色就互相之间互相 compatible，"
lines = gs.wrap_zh(zh)
check(len(lines) > 1, f"expected wrap: {lines}")
check(not latin_split(lines), f"Latin word split: {lines}")
check(any("compatible" in ln for ln in lines), f"compatible missing: {lines}")
check("".join(lines) == zh, f"text changed: {lines}")

# numbers stay whole
lines = gs.wrap_zh("这个年份是1644年也就是明朝灭亡的那一年大家要记住这个时间点")
check(not latin_split(lines), f"number split: {lines}")

# 2. No Chinese line starts with closing punctuation; no short last fragment.
for t in [
    "现在这个字我们已经，现在看已经不怎么用，“跬”呢，",
    "但是呢我希望大家就是说我们这一个花了比较长时间这个染，",
    "这些线条呢本身又能够帮你描述这个东西的基本形态的特征。",
    "所以还有另外一个呢就是把这个东西给串起来的这两个坡，",
]:
    lines = gs.wrap_zh(t)
    for ln in lines[1:]:
        check(ln[0] not in gs.ZH_NO_LINE_START, f"line starts with punctuation: {lines}")
    if len(lines) > 1:
        check(gs._text_width(lines[-1]) >= gs.SHORT_LINE_WIDTH, f"short last Chinese line: {lines}")
    check(all(gs._text_width(ln) <= gs.BI_ZH_WRAP + 1e-9 for ln in lines), f"line too wide: {lines}")

# 3. English lines are balanced: no single short word alone on the last line.
for t in [
    "What we're writing today is from these two essays,",
    "that is, a somewhat complex effect with some layers.",
    "which makes this character \"kui\" rather interesting.",
]:
    lines = gs.wrap_en(t)
    check(len(lines) > 1, f"expected English wrap: {lines}")
    if len(lines) > 1:
        check(not (len(lines[-1].split()) == 1 and len(lines[-1]) < 8), f"orphan English word: {lines}")
    check(all(len(ln) <= gs.BI_EN_WRAP for ln in lines), f"English line too wide: {lines}")
    check(" ".join(lines) == t, f"English text changed: {lines}")

# 4. Chunk units never split Latin words.
units = gs._zh_units("一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十compatible一二三四五六七八九十一二三四五六七八九十")
check(not latin_split(units), f"chunk unit split Latin word: {units}")

if failures:
    print("FAILED")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("ok: wrap checks passed")
