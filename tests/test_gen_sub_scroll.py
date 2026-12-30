#!/usr/bin/env python3
"""Quick checks for the bilingual scroll layout (--layout scroll)."""
import importlib.util
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("gen_sub", Path(__file__).resolve().parents[1] / "gen-sub.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

assert g.SCROLL_ZH_SIZE == 90 and g.SCROLL_EN_SIZE == 80
import subprocess, sys
helptext = subprocess.run([sys.executable, str(Path(g.__file__)), "--help"], capture_output=True, text=True).stdout
assert "scroll (default" in " ".join(helptext.split()), "scroll layout should be the default"
assert not g.scroll_plan(1000, 1690, 5)["scroll"]
p = g.scroll_plan(2600, 1690, 18)
assert p["scroll"] and abs(p["distance"] - 910) < 1e-6
assert abs(p["hold_start"] - 0.8) < 1e-6
assert abs(p["hold_start"] + p["scroll_time"] - (18 - 0.6)) < 1e-6
short = g.scroll_plan(2600, 1690, 2)
assert short["hold_start"] <= 0.4 and short["scroll_time"] > 0

events = [
    {"start": 1.0, "end": 4.0, "zh": "短句。", "en": "Short line."},
    {"start": 4.0, "end": 22.0, "zh": "接下来呢他把东西串起来的有一个很重要的、很有意思的，就是我现在开始先用稍微浓一点，",
     "en": "Next, something important and interesting that ties things together: I'll start with slightly darker ink,"},
]
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "s.ass"
    st = g.bi_write_ass_scroll(events, path, 1920, 1080, "PingFang SC", 90, 80, True)
    text = path.read_text(encoding="utf-8")
lines = [l for l in text.splitlines() if l.startswith("Dialogue")]
assert sum(",Zh," in l for l in lines) == 2 and sum(",En," in l for l in lines) == 2, "one line per language per cue"
assert "\\N" not in text
assert any("\\move(" in l and ",Zh," in l for l in lines)
assert any("\\an5\\pos(960" in l and ",Zh," in l for l in lines), "short line stays centered"
box = [l for l in lines if ",Box," in l][0]
assert "\\pos(97,880)" in box and "l 1726 190" in box, box  # box bottom 1070, 10 px above frame bottom
assert st["zh_lines"] == 2 and st["en_lines"] == 2
print("ok: scroll checks passed", st["measured"])
