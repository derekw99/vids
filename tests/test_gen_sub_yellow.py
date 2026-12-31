#!/usr/bin/env python3
"""Checks for the default yellow subtitle style. Run: python3 tests/test_gen_sub_yellow.py"""
import importlib.util
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location("gen_sub", HERE.parent / "gen-sub.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

assert g.parse_args(["v.mp4", "--zh", "z", "--en", "e"]).style == "yellow"
assert g.parse_args(["v.mp4", "--zh", "z", "--en", "e", "--style", "box"]).style == "box"
assert g.parse_args(["v.mp4", "--zh", "z", "--en", "e", "--style", "yellow-white"]).style == "yellow-white"
assert g.parse_args(["v.mp4", "--zh", "z", "--en", "e", "--style", "yellow"]).style == "yellow"
events = [
    {"start": 1.0, "end": 4.0, "zh": "短句。", "en": "Short line."},
    {"start": 4.0, "end": 22.0, "zh": "接下来呢他把东西串起来的有一个很重要的、很有意思的，就是我现在开始先用稍微浓一点，",
     "en": "Next, something important and interesting that ties things together."},
]
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "s.ass"
    for en_white in (False, True):
        g.bi_write_ass_scroll(events, p, 1920, 1080, "PingFang SC", 90, 80, True)
        before = [l for l in p.read_text().splitlines() if l.startswith("Dialogue: 1")]
        g.bi_apply_yellow_style(p, 1080, en_white)
        text = p.read_text()
        after = [l for l in text.splitlines() if l.startswith("Dialogue")]
        assert len(after) == 4 and ",Box," not in "".join(after)
        styles = {l.split(":")[1].split(",")[0].strip(): l.split(",") for l in text.splitlines() if l.startswith("Style:")}
        assert styles["Zh"][3] == "&H004DE1FF"
        assert styles["En"][3] == ("&H00FFFFFF" if en_white else "&H004DE1FF")
        assert styles["Zh"][15:18] == ["1", "3.5", "2.0"], styles["Zh"]
        assert styles["Zh"][2] == "90" and styles["En"][2] == "80"
        assert [l.split("}", 1)[-1] for l in before] == [l.split("}", 1)[-1] for l in after]
        for a, b in zip(before, after):
            assert a.split("\\clip")[0] == b.split("\\clip")[0]

    g.bi_write_ass(events, p, 1920, 1080, "PingFang SC", 100, 80, True)
    g.bi_apply_yellow_style(p, 1080, True)
    text = p.read_text()
    assert ",1,3.5,2.0," in text and "{\\1c&HFFFFFF&}" in text, text
print("ok: yellow style checks passed")
