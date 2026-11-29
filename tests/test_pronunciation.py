from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from videodub.pronunciation import PronunciationLexicon
from videodub.project import write_json


class PronunciationTests(TestCase):
    def test_pronunciation_defaults_protect_other_senses(self):
        with TemporaryDirectory() as folder:
            lexicon = PronunciationLexicon.load(Path(folder))
        result = lexicon.apply("去重看行情，重量和行走不改，执行情况不改，也别改去重症监护室。")
        self.assertEqual(result.text, "去崇看杭情，重量和行走不改，执行情况不改，也别改去重症监护室。")
        self.assertEqual([(hit.source, hit.replacement) for hit in result.hits], [("去重", "去崇"), ("行情", "杭情")])

    def test_pronunciation_longest_match_is_not_reprocessed(self):
        with TemporaryDirectory() as folder:
            job = Path(folder)
            write_json(job / "pronunciations.json", {"市场行情": "市场航情", "航情": "航空", "去重": "去虫"})
            lexicon = PronunciationLexicon.load(job)
        self.assertEqual(lexicon.apply("市场行情和去重").text, "市场航情和去虫")

    def test_pronunciation_disable_and_invalid_alias(self):
        with TemporaryDirectory() as folder:
            job = Path(folder)
            write_json(job / "pronunciations.json", {"行情": None})
            self.assertEqual(PronunciationLexicon.load(job).apply("行情").text, "行情")
            write_json(job / "pronunciations.json", {"去重": "chu2 chong2"})
            with self.assertRaisesRegex(ValueError, "去重"):
                PronunciationLexicon.load(job)
