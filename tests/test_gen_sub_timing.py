#!/usr/bin/env python3
"""Checks for bilingual final-cue timing and --end-at in gen-sub.py.

Run: python3 tests/test_gen_sub_timing.py
"""
import importlib.util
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


def cues(rows):
    return [(float(t), None, text, i + 1) for i, (t, text) in enumerate(rows)]


def build(rows_zh, rows_en=None, dur=4000.0, end_at=None):
    zh = cues(rows_zh)
    en = cues(rows_en if rows_en is not None else rows_zh)
    ev, st = gs.bi_build_events(zh, en, dur, None, end_at)
    return ev, st


# 1. Final cue followed by a late blank (菊花小鸡: 再见。 3691, blank 3718): text-length ~3 s.
ev, st = build([(3688, "再见。"), (3691, "再见。"), (3718, "")])
check(abs(ev[-1]["end"] - 3694.0) < 0.01, f"late trailing blank: {ev[-1]}")

# 2. Final cue followed by a blank before the default end: end at the blank.
ev, st = build([(3660, "好，我们这一幅就画到这里。"), (3668, "")])
check(abs(ev[-1]["end"] - 3668.0) < 0.01, f"trailing blank ends final cue: {ev[-1]}")

# 3. Trailing blank less than 1 s after the final cue: keep at least 1 s.
ev, st = build([(100, "谢谢。"), (100.4, "")])
check(abs(ev[-1]["end"] - 101.0) < 0.01, f"minimum 1 s: {ev[-1]}")

# 4. Final cue with no trailing blank: about 3 s for a short phrase.
ev, st = build([(3259, "谢谢。")])
check(abs(ev[-1]["end"] - 3262.0) < 0.01, f"short final phrase: {ev[-1]}")

# 5. Final cue with no trailing blank, long text: longer than 3 s, at most 12 s.
long_zh = "就是一穗葡萄放在盘子里面的写生题材，然后再加上一些叶子和藤蔓的结构，最后再题字盖章完成。"
ev, st = build([(100, long_zh)], [(100, "a bunch of grapes in a bowl, painted from life, with leaves and vines, then inscription and seals.")])
d = ev[-1]["end"] - 100
check(3.0 < d <= 12.0, f"long final cue duration {d}")
ev, st = build([(100, long_zh * 4)], [(100, "word " * 80)])
check(abs(ev[-1]["end"] - 112.0) < 0.01, f"very long final cue capped at 12 s: {ev[-1]}")

# 6. Mid-lecture cue, blank followed by a long gap: ends at the blank.
ev, st = build([(10, "第一句。"), (14, ""), (60, "第二句。"), (64, "第三句。")])
check(abs(ev[0]["end"] - 14.0) < 0.01, f"mid blank before long gap: {ev[0]}")

# 7. Mid-lecture cue, blank followed by a short gap: unchanged (holds to next cue).
ev, st = build([(10, "第一句。"), (14, ""), (18, "第二句。"), (22, "第三句。")])
check(abs(ev[0]["end"] - 18.0) < 0.01, f"mid blank before short gap unchanged: {ev[0]}")

# 8. Normal mid-lecture cues unchanged: hold until next cue.
ev, st = build([(10, "第一句。"), (15, "第二句。"), (19, "第三句。")])
check(abs(ev[0]["end"] - 15.0) < 0.01 and abs(ev[1]["end"] - 19.0) < 0.01, f"normal cues: {ev}")

# 9. --end-at caps ends and folds later cues into the previous cue.
ev, st = build([(10, "第一句。"), (15, "第二句。"), (19, "第三句。")], end_at=17.0)
check(len(ev) == 2 and abs(ev[-1]["end"] - 17.0) < 0.01, f"end-at: {ev}")
check(ev[-1]["zh"] == "第二句。第三句。", f"end-at lost text: {ev}")
check(st.get("end_at_dropped") == 0 and st.get("cap_folded") == 1, f"end-at folded: {st}")

# 10. --end-at parsing through the CLI parser.
args = gs.parse_args(["v.mp4", "--zh", "z.txt", "--en", "e.txt", "--end-at", "01:01:33"])
check(args.end_at == "01:01:33", "--end-at option missing")

if failures:
    print("FAILED")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("ok: timing checks passed")
