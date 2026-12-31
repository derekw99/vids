#!/usr/bin/env python3
"""Checks for explicit final subtitle ends (final-ends map / --final-end) in gen-sub.py.

Run: python3 tests/test_gen_sub_final_end.py
"""
import importlib.util
import sys
import tempfile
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


def build(rows, final_end=None, dur=4000.0):
    c = cues(rows)
    return gs.bi_build_events(c, c, dur, None, None, final_end)


# 1. Explicit end overrides the text-length rule (紫葡萄: 3936, cut 6.2 s later).
ev, st = build([(3936, "就是一穗葡萄放在盘子里面的写生题材。"), (3967, "")], 3942.2)
check(abs(ev[-1]["end"] - 3942.2) < 1e-6, f"explicit end: {ev[-1]}")

# 2. Explicit end overrides a trailing blank that would cut early (山水简笔: blank 1 s later).
ev, st = build([(7319, "那好，我们就到这。"), (7320, ""), (7340, "")], 7322.36)
check(abs(ev[-1]["end"] - 7322.36) < 1e-6, f"override trailing blank: {ev[-1]}")

# 3. Cut less than 1.5 s after the start: the cut still wins (松梅石: 1.08 s).
ev, st = build([(6033, "再见。")], 6034.08)
check(abs(ev[-1]["end"] - 6034.08) < 1e-6, f"hard cap under 1.5 s: {ev[-1]}")

# 4. Cut more than 12 s after the start: cap at 12 s.
ev, st = build([(100, "再见。")], 120.0)
check(abs(ev[-1]["end"] - 112.0) < 1e-6, f"cap 12 s: {ev[-1]}")

# 5. No cue is dropped, earlier cues unchanged.
rows = [(10, "第一句。"), (15, "第二句。"), (19, "第三句。")]
a, _ = build(rows)
b, _ = build(rows, 21.0)
check(len(a) == len(b) == 3, f"cue count {len(a)} {len(b)}")
check(all(abs(x["end"] - y["end"]) < 1e-9 for x, y in zip(a[:-1], b[:-1])), "earlier cues changed")

# 6. Without an explicit end, behavior is unchanged.
check(abs(a[-1]["end"] - 22.0) < 1e-6, f"default final: {a[-1]}")

# 7. Map lookup by '<folder>/<stem>' and fractional parsing.
with tempfile.TemporaryDirectory() as d:
    mp = Path(d) / "final-ends.tsv"
    mp.write_text("# comment\n2021-01-17 松梅石/2021-01-17 松梅石\t01:40:34.080\n", encoding="utf-8")
    v = Path("/x/2021-01-17 松梅石/2021-01-17 松梅石.mp4")
    t = gs.bi_lookup_final_end(v, mp)
    check(t is not None and abs(t - 6034.08) < 1e-6, f"map lookup: {t}")
    check(gs.bi_lookup_final_end(Path("/x/other/other.mp4"), mp) is None, "unlisted item should be None")
check(abs(gs.bi_parse_time("02:02:02.360") - 7322.36) < 1e-6, "fractional parse")

args = gs.parse_args(["v.mp4", "--zh", "z.txt", "--en", "e.txt", "--final-end", "01:40:34.080"])
check(args.final_end == "01:40:34.080", "--final-end option missing")

if failures:
    print("FAILED")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("ok: final-end checks passed")
