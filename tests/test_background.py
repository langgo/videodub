from importlib.util import find_spec
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from test_media import ffmpeg
from test_project import LocalModels
from videodub.background import _owned_words, fork_background
from videodub.project import load_lines, load_source, prepare, save_lines, translate, write_json
from videodub.source_words import AlignedWord
from videodub.timeline import Span


class Words(LocalModels):
    def align_words(self, audio, text, language):
        return [AlignedWord("We", 400_000, 600_000), AlignedWord("compare", 600_000, 950_000),
                AlignedWord("distributions", 950_000, 1_150_000)]

    def diarize(self, audio):
        from videodub.project import Turn
        return [Turn("s0", Span(350_000, 1_300_000))]


class BackgroundWordTests(TestCase):
    def test_speech_mask_keeps_boundary_word_rejected_by_both_window_centers(self):
        with TemporaryDirectory() as tmp:
            job = Path(tmp)
            checkpoint = job / ".prepare-cache" / "fixture"
            cache = checkpoint / "context-v1-12000000-1000000"
            cache.mkdir(parents=True)
            source = {"source_sha256": "fixture-source", "duration_us": 14_000_000,
                      "models": "fixture", "assets": {"source.wav": "fixture-pcm"}}
            write_json(checkpoint / "stems.json", source)
            write_json(cache / "context-0000.json", {
                "window": {"start_us": 0, "end_us": 13_000_000},
                "raw_text": "First bridge", "warnings": [],
                "words": [{"text": "First", "start_us": 10_800_000, "end_us": 11_200_000},
                          {"text": "bridge", "start_us": 11_880_000, "end_us": 12_160_000}],
            })
            write_json(cache / "context-0001.json", {
                "window": {"start_us": 11_000_000, "end_us": 14_000_000},
                "raw_text": "bridge next.", "warnings": [],
                "words": [{"text": "bridge", "start_us": 11_880_000, "end_us": 12_080_000},
                          {"text": "next.", "start_us": 12_400_000, "end_us": 12_800_000}],
            })
            self.assertEqual(_owned_words(job, source), [Span(10_800_000, 11_200_000),
                             Span(11_880_000, 12_160_000), Span(12_400_000, 12_800_000)])


@skipUnless(which("ffmpeg") and which("ffprobe") and find_spec("scipy"), "FFmpeg and SciPy are required")
class BackgroundForkTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.mp4"
        self.job = self.root / "input"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=duration=3:size=160x90:rate=20",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
               "-c:v", "libx264", "-c:a", "aac", self.source)
        model = Words()
        self.lines = translate(prepare(self.source, self.job, model), model)
        save_lines(self.job, self.lines)

    def test_fork_binds_source_words_and_keeps_existing_job_immutable(self):
        before = load_source(self.job)
        output = self.root / "candidate"
        evidence = fork_background(self.job, output, speech=self.job / "prepared" / "source.wav")
        self.assertEqual(load_source(self.job), before)
        after = load_source(output)
        self.assertEqual(after["source_sha256"], before["source_sha256"])
        self.assertEqual(load_lines(output), self.lines)
        self.assertNotEqual(after["assets"]["background.wav"], before["assets"]["background.wav"])
        self.assertIn("background_candidate_listening_required", [x["kind"] for x in after["issues"]])
        self.assertEqual(evidence["bed"]["samples"], 144_000)
        self.assertGreater(evidence["bed"]["untouched_frames"], 90_000)
        self.assertTrue((output / "background-evidence.json").is_file())

    def test_requires_a_complete_source_word_checkpoint_and_unused_destination(self):
        rebuilt = self.root / "other"
        occupied = self.root / "occupied"
        occupied.mkdir()
        before = load_source(self.job)
        with self.assertRaises(FileExistsError):
            fork_background(self.job, occupied, speech=self.job / "prepared" / "source.wav")
        row = next(self.job.glob(".prepare-cache/*/context-*/*.json"))
        row.unlink()
        with self.assertRaisesRegex(ValueError, "word"):
            fork_background(self.job, rebuilt, speech=self.job / "prepared" / "source.wav")
        self.assertFalse(rebuilt.exists())
        self.assertEqual(load_source(self.job), before)
