#!/usr/bin/env python3
"""Closing-slideshow cuts are hard caps for every bilingual subtitle.

Run: python3 tests/test_gen_sub_hard_cap.py
"""
import contextlib
import importlib.util
import io
import re
import sys
import tempfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location("gen_sub", HERE.parent / "gen-sub.py")
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)


def sec(t):
    h, m, s = t.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def srt_times(path):
    return [(sec(a), sec(b)) for a, b in
            re.findall(r"(\d+:\d+:\d+,\d+) --> (\d+:\d+:\d+,\d+)", path.read_text(encoding="utf-8"))]


def ass_times(path):
    return [(sec(f[1]), sec(f[2])) for f in
            (l[len("Dialogue: "):].split(",", 9)
             for l in path.read_text(encoding="utf-8").splitlines() if l.startswith("Dialogue: "))]


# Actual cuts from the .mlt files / final-ends map, followed by the approximate
# cuts reported for the three renders.
CASES = [
    ("松竹岁朝图", "00:54:02", "00:54:03.120"),
    ("松梅石", "01:40:33", "01:40:34.080"),
    ("2020-11-01 菊花", "02:03:38", "02:03:39.120"),
    ("松竹岁朝图 reported", "00:54:02", "00:54:03.150"),
    ("松梅石 reported", "01:40:33", "01:40:34.100"),
    ("2020-11-01 菊花 reported", "02:03:38", "02:03:39.150"),
    ("sub-centisecond", "00:54:02", "00:54:03.129"),
]


def run_case(name, start, cut, source):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        video = d / "lecture.mp4"
        video.write_bytes(b"placeholder")
        zh, en = d / "zh.txt", d / "en.txt"
        zh.write_text(f"[00:00:10] 开始。\n[{start}] 再见。\n", encoding="utf-8")
        en.write_text(f"[00:00:10] Start.\n[{start}] Goodbye.\n", encoding="utf-8")
        out = d / "out.mp4"
        argv = [str(video), "--zh", str(zh), "--en", str(en), "--srt-only",
                "--layout", "scroll", "--style", "yellow", "--overwrite", "-o", str(out)]
        mlt = picture = None
        if source == "final-end":
            argv += ["--final-end", cut]
        elif source == "end-at":
            argv += ["--end-at", cut]
        elif source == "map":
            mp = d / "final-ends.tsv"
            mp.write_text(f"{d.name}/lecture\t{cut}\n", encoding="utf-8")
            argv += ["--final-ends-file", str(mp)]
        elif source == "mlt":
            argv += ["--no-final-ends-file"]
            mlt = sec(cut)
        elif source == "picture":
            argv += ["--no-final-ends-file"]
            picture = sec(cut)

        captured = []
        write_srts = gs.bi_write_srts

        def capture(events, base):
            captured.extend(dict(e) for e in events)
            return write_srts(events, base)

        with contextlib.ExitStack() as stack:
            for obj, attr, value in [
                (gs, "bi_probe_video", lambda v: (1920, 1080, sec(cut) + 30)),
                (gs, "bi_slideshow_from_mlt", lambda v, dur: (mlt, "test.mlt")),
                (gs, "bi_slideshow_from_picture", lambda v, dur, last: (picture, "picture")),
                (gs, "bi_write_srts", capture),
                (gs, "bi_pick_font", lambda f: "PingFang SC"),
            ]:
                stack.enter_context(mock.patch.object(obj, attr, value))
            log = io.StringIO()
            stack.enter_context(contextlib.redirect_stderr(log))
            stack.enter_context(contextlib.redirect_stdout(log))
            rc = gs.main(argv)
        assert rc == 0, (name, source, log.getvalue())

        expected = gs.bi_floor_centisecond(sec(cut))
        for suffix in (".zh.srt", ".en.srt", ".bilingual.srt"):
            times = srt_times(d / ("out" + suffix))
            assert len(times) == 2, (name, source, suffix, times)
            assert all(a < b <= sec(cut) + 1e-6 for a, b in times), (name, source, suffix, times)
            assert abs(times[-1][1] - expected) < 1e-6, (name, source, suffix, times, expected)

        ass = d / "check.ass"
        gs.bi_write_ass_scroll(captured, ass, 1920, 1080, "PingFang SC", 90, 80, True)
        for a, b in ass_times(ass):
            assert a < b <= sec(cut) + 1e-6, (name, source, "scroll", a, b)
        assert abs(ass_times(ass)[-1][1] - expected) < 1e-6
        gs.bi_write_ass(captured, ass, 1920, 1080, "PingFang SC", 100, 80, True)
        for a, b in ass_times(ass):
            assert a < b <= sec(cut) + 1e-6, (name, source, "stacked", a, b)


for case in CASES:
    for source in ("final-end", "end-at", "map", "mlt", "picture"):
        run_case(*case, source)


def cues(rows):
    return [(float(t), None, text, i + 1) for i, (t, text) in enumerate(rows)]


zh = cues([(10, "第一句。"), (20, "第二句。"), (25, "第三句。")])
en = cues([(10, "First."), (20, "Second."), (25, "Third.")])
for kwargs in ({"final_end": 20.0}, {"final_end": 19.5}, {"end_at": 20.0}, {"end_at": 19.5}):
    with contextlib.redirect_stderr(io.StringIO()):
        ev, st = gs.bi_build_events(zh, en, 100, None, **kwargs)
    assert len(ev) == 1, ev
    assert ev[0]["zh"] == "第一句。第二句。第三句。", ev
    assert ev[0]["en"] == "First. Second. Third.", ev
    assert ev[0]["start"] < ev[0]["end"] <= min(kwargs.values()), ev

# No previous cue: a short interval immediately before the cap.
ev, _ = gs.bi_build_events(cues([(20, "再见。")]), cues([(20, "Goodbye.")]), 100, None, final_end=20)
assert len(ev) == 1 and abs(ev[0]["start"] - 19.9) < 1e-6 and ev[0]["end"] == 20, ev

# Degenerate cue starting before the cap.
ev, _ = gs.bi_apply_hard_cap([{"start": 19.0, "end": 18.0, "zh": "再见。", "en": "Goodbye."}], 20.129)
assert ev[0]["start"] == 19.0 and abs(ev[0]["end"] - 20.12) < 1e-6, ev

# If both flags are given, the earlier cap wins.
with contextlib.redirect_stderr(io.StringIO()):
    ev, _ = gs.bi_build_events(zh, en, 100, None, end_at=21.0, final_end=22.0)
assert all(e["start"] < e["end"] <= 21.0 for e in ev), ev
assert "Third." in ev[-1]["en"], ev

# Without a cap, the normal final duration is unchanged.
ev, _ = gs.bi_build_events(cues([(20, "再见。")]), cues([(20, "Goodbye.")]), 100, None)
assert ev[-1]["end"] == 23.0, ev

args = gs.parse_args(["v.mp4", "--zh", "z.txt", "--en", "e.txt",
                      "--layout", "scroll", "--style", "yellow", "--overwrite"])
assert args.layout == "scroll" and args.style == "yellow" and args.overwrite
print("ok: hard-cap checks passed")
