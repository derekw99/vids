#!/usr/bin/env python3
"""Checks for automatic closing-slideshow detection in gen-sub.py.

Run: python3 tests/test_gen_sub_slideshow.py
Uses the lecture files when present; skips video checks otherwise.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location("gen_sub", HERE.parent / "gen-sub.py")
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)

root = Path.home() / "Dropbox/VideoProj/ChinesePaintingLectures-Video"
expected = {
    "2021-01-17 松梅石/2021-01-17 松梅石": 6034.08,
    "2021-01-31 小鸡/2021-01-31 菊花小鸡": 3693.12,
    "2026-11-08 松鹤-虚谷风格/2026-11-08 松鹤-虚谷风格": 5879.12,
}
failures = []
checked = 0
for it, want in expected.items():
    p = root / it
    v = p.with_name(p.name + ".mp4")
    if not v.is_file() or not v.with_suffix(".mlt").is_file():
        continue
    dur = gs.bi_probe_video(v)[2]
    t, why = gs.bi_slideshow_from_mlt(v, dur)
    checked += 1
    if t is None or abs(t - want) > 0.05:
        failures.append(f"{p.name}: mlt detection {t} ({why}), expected {want}")
    t_bad, why_bad = gs.bi_slideshow_from_mlt(v, dur + 5.0)
    if t_bad is not None:
        failures.append(f"{p.name}: mlt accepted despite duration mismatch")

if failures:
    print("FAILED")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print(f"ok: slideshow checks passed ({checked} videos)")
