#!/usr/bin/env python3
"""Regression tests for the shared common-terms.md merge.

Run:  python3 tests/test_common_terms.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import transcript as tr  # noqa: E402

_spec = importlib.util.spec_from_file_location("lecture_transcribe", ROOT / "lecture-transcribe.py")
lt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lt)

COMMON = """Language: Simplified Chinese
Topic: Chinese Painting 中国画
common words: 笔，墨，书法，字，山水，花鸟，笔墨，用笔
Hotwords: 皴法，赭石，钛白，树冠
"""
LECTURE_OLD = """Language: Simplified Chinese
Topic: Chinese Painting 中国画
common words: 笔，墨，书法，字，山水，花鸟，笔墨，用笔
Keywords: 山水-王翚风格
"""
LECTURE_NEW = """Language: Traditional Chinese
Keywords: 山水-王翚风格，墨
"""


def load(video, md=None, common=None):
    with contextlib.redirect_stderr(io.StringIO()):
        return tr.load_hints(video, md, common)


class CommonTermsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.lec = self.root / "2026-12-20 山水-王翚风格"
        self.lec.mkdir()
        self.video = self.lec / "2026-12-20 山水-王翚风格.mp4"
        self.video.write_bytes(b"")
        self.md = self.lec / "2026-12-20 山水-王翚风格.md"

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_shared_file_keeps_previous_behavior(self):
        self.md.write_text(LECTURE_OLD, encoding="utf-8")
        h = load(self.video)
        self.assertIsNone(h.common_source)
        self.assertEqual(h.common_words, ["笔", "墨", "书法", "字", "山水", "花鸟", "笔墨", "用笔"])
        self.assertIn("皴法", tr.funasr_hotwords(h).split())

    def test_merge_lecture_terms_first_and_deduplicated(self):
        (self.root / "common-terms.md").write_text(COMMON, encoding="utf-8")
        self.md.write_text(LECTURE_NEW, encoding="utf-8")
        h = load(self.video)
        self.assertEqual(h.common_source, (self.root / "common-terms.md").resolve())
        self.assertEqual(h.keywords, ["山水-王翚风格", "墨"])
        self.assertEqual(h.common_words, ["笔", "墨", "书法", "字", "山水", "花鸟", "笔墨", "用笔"])
        # Lecture setting wins over the shared one.
        self.assertEqual(h.script, "traditional")
        # Shared topic fills in when the lecture has none.
        self.assertEqual(h.topic, "Chinese Painting 中国画")

    def test_hotwords_stay_hotword_only(self):
        (self.root / "common-terms.md").write_text(COMMON, encoding="utf-8")
        self.md.write_text(LECTURE_OLD, encoding="utf-8")
        h = load(self.video)
        hot = tr.funasr_hotwords(h).split()
        for w in ["皴法", "赭石", "钛白", "树冠"]:
            self.assertIn(w, hot)
            self.assertNotIn(w, tr.correction_terms(h))
        # Tightened glossary still leaves ordinary words alone.
        for text in ["所以墨", "可以墨", "几笔", "说法", "比划"]:
            self.assertEqual(tr.polish_transcript(text, h), text)

    def test_cli_override(self):
        other = self.root / "other.md"
        other.write_text("Hotwords: 没骨\n", encoding="utf-8")
        self.md.write_text(LECTURE_OLD, encoding="utf-8")
        h = load(self.video, common=other)
        self.assertEqual(h.hotwords, ["没骨"])

    def test_new_lecture_md_template(self):
        self.assertIn("common words", lt.md_text_for(self.video))
        (self.root / "common-terms.md").write_text(COMMON, encoding="utf-8")
        text = lt.md_text_for(self.video)
        self.assertNotIn("common words", text)
        self.assertIn("Keywords: 山水-王翚风格", text)

    def test_root_file_is_not_a_lesson_folder(self):
        (self.root / "common-terms.md").write_text(COMMON, encoding="utf-8")
        self.assertNotIn(self.root / "common-terms.md", lt.lesson_folders(self.root))


if __name__ == "__main__":
    unittest.main(verbosity=2)
