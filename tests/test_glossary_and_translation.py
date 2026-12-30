#!/usr/bin/env python3
"""Regression tests for transcript.py glossary fixes and trans-to-eng.py batching.

Run:  python3 tests/test_glossary_and_translation.py
Offline: translation services are mocked; no network is used.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import transcript as tr  # noqa: E402

_spec = importlib.util.spec_from_file_location("trans_to_eng", ROOT / "trans-to-eng.py")
tte = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tte)

MD = """Language: Simplified Chinese
Topic: Chinese Painting 中国画
common words: 笔，墨，书法，字，山水，花鸟，笔墨，用笔
Keywords: 山水-王翚风格
"""


class GlossaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        md = Path(self.tmp.name) / "lec.md"
        md.write_text(MD, encoding="utf-8")
        self.h = tr.parse_hints(md)

    def tearDown(self):
        self.tmp.cleanup()

    def polish(self, s):
        return tr.polish_transcript(s, self.h)

    def test_reported_overcorrections_no_longer_happen(self):
        for s in [
            "所以墨", "可以墨", "洗笔", "几笔", "沾水", "说法", "树形出来", "四笔或者",
            "自己画", "把画面", "笔抹干", "立树", "笔比较", "收起来", "或者",
        ]:
            with self.subTest(s=s):
                self.assertEqual(self.polish(s), s)

    def test_bihua_real_word_kept(self):
        for s in ["比划", "他比划了一下", "用比划"]:
            with self.subTest(s=s):
                self.assertEqual(self.polish(s), s)

    def test_safe_corrections_kept(self):
        self.assertEqual(self.polish("用比"), "用笔")
        self.assertEqual(self.polish("比化"), "笔画")
        self.assertEqual(self.polish("起比"), "起笔")

    def test_exact_homophone_of_name(self):
        # Same sound and tone: corrected.
        self.assertEqual(tr.apply_pinyin_glossary("龚贤", ["龚贤"]), "龚贤")
        self.assertEqual(tr.apply_pinyin_glossary("工贤", ["功贤"]), "功贤")
        # Different tone (巩 gong3 vs 龚 gong1): deliberately not corrected.
        self.assertEqual(tr.apply_pinyin_glossary("巩贤", ["龚贤"]), "巩贤")


class HotwordTests(unittest.TestCase):
    def hints(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        md = Path(tmp.name) / "lec.md"
        md.write_text(text, encoding="utf-8")
        return tr.parse_hints(md)

    def test_painting_hotwords_added_for_painting_only(self):
        h = self.hints(MD)
        hot = tr.funasr_hotwords(h).split()
        for w in ["皴法", "赭石", "钛白", "树冠"]:
            self.assertIn(w, hot)
        self.assertLessEqual(len(tr.PAINTING_HOTWORDS), 12)
        other = self.hints("Language: English\nTopic: Cooking\n")
        self.assertNotIn("皴法", tr.funasr_hotwords(other).split())

    def test_hotwords_do_not_feed_glossary(self):
        h = self.hints(MD)
        terms = tr.correction_terms(h)
        for w in tr.PAINTING_HOTWORDS:
            self.assertNotIn(w, terms)


class SidecarTests(unittest.TestCase):
    def test_trans_variants(self):
        for stem in [
            "lec_trans", "lec_trans-en", "lec_trans-revised", "lec_trans-paraformer",
            "lec_trans-revised-en-ai", "lec_trans_cx", "lec_trans copy", "lec-trans",
        ]:
            with self.subTest(stem=stem):
                self.assertEqual(tr.transcript_base_stem(Path(stem + ".txt")), "lec")
        self.assertEqual(tr.transcript_base_stem(Path("lec_transcript.txt")), "lec_transcript")

    def test_find_sidecar_for_revised(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "lec.md").write_text(MD, encoding="utf-8")
            rev = d / "lec_trans-revised.txt"
            rev.write_text("[00:00:01] 好\n", encoding="utf-8")
            self.assertEqual(tr.find_sidecar_md(rev), d / "lec.md")
            h = tr.load_hints(rev, None)
            self.assertIsNotNone(h)
            self.assertEqual(h.source, d / "lec.md")


class TranslationTests(unittest.TestCase):
    def test_batches_capped_by_url_length(self):
        lines = ["我们现在来画这个松树的树干和松针，注意用笔。"] * 300
        calls = []

        def fake(text):
            calls.append(text)
            return "\n".join("EN" for _ in text.split("\n"))

        orig = tte.translate_text
        tte.translate_text = fake
        try:
            out = tte.translate_lines(lines, [], {})
        finally:
            tte.translate_text = orig
        self.assertEqual(len(out), len(lines))
        self.assertGreater(len(calls), 1)
        for c in calls:
            self.assertLessEqual(tte.request_url_length(c), tte.MAX_URL_CHARS)

    def check_mymemory(self, resp):
        orig = tte.http_get
        tte.http_get = lambda url, timeout=25.0: json.dumps(resp)
        try:
            return tte.translate_mymemory("布局")
        finally:
            tte.http_get = orig

    def test_mymemory_ok(self):
        self.assertEqual(
            self.check_mymemory({"responseData": {"translatedText": "Layout"}, "responseStatus": 200}),
            "Layout",
        )

    def test_mymemory_rejects_quota_and_errors(self):
        bad = [
            {"responseData": {"translatedText": "MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY."},
             "quotaFinished": True, "responseStatus": 429},
            {"responseData": {"translatedText": "Layout"}, "quotaFinished": True, "responseStatus": 200},
            {"responseData": {"translatedText": "x"}, "responseStatus": 403},
            {"responseData": {"translatedText": "MYMEMORY WARNING: QUERY LENGTH LIMIT EXCEEDED"}, "responseStatus": 200},
        ]
        for resp in bad:
            with self.subTest(resp=resp):
                with self.assertRaises(RuntimeError):
                    self.check_mymemory(resp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
