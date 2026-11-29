from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from test_media import ffmpeg
from test_project import LocalModels
from test_synthesis import SynthFixture
from videodub.cli import main
from videodub.project import prepare, read_json, save_lines, translate
from videodub.synthesis import dub


class IterationTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.root / "job"
        self.iterations = self.root / "iterations"

    def cli(self, *args):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return main(["--iterations-dir", str(self.iterations), *args, "--job", str(self.job)])

    def prepare(self, synth):
        src = self.root / "source.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=duration=3:size=160x90:rate=20",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
               "-c:v", "libx264", "-c:a", "aac", src)
        lines = translate(prepare(src, self.job, LocalModels()), LocalModels())
        save_lines(self.job, lines)
        dub(lines, self.job, synth)

    def test_early_failure_leaves_a_version_with_no_fabricated_video(self):
        status = self.cli("run", str(self.root / "missing.mp4"))
        self.assertNotEqual(status, 0)
        directory = self.iterations / "v001"
        data = read_json(directory / "attempt.json")
        self.assertEqual((data["status"], data["phase"]), ("failed", "prepare"))
        self.assertFalse((directory / "dubbed.mp4").exists())
        report = (directory / "REPORT.md").read_text()
        self.assertIn("当前问题", report)
        self.assertIn("后续优化点", report)
        self.assertIn("missing.mp4", report)

    def test_alignment_failure_preserves_video_already_produced(self):
        class BrokenAfterMux(SynthFixture):
            def align(self, audio, text, language):
                if audio.name.startswith("observation-"):
                    raise ValueError("forced alignment did not converge")
                return super().align(audio, text, language)

        model = BrokenAfterMux()
        self.prepare(model)
        with patch("videodub.cli.LocalModels", return_value=model):
            self.assertNotEqual(self.cli("export"), 0)
        directory = self.iterations / "v001"
        self.assertGreater((directory / "dubbed.mp4").stat().st_size, 0)
        self.assertFalse((directory / "zh.srt").exists())
        self.assertIn("forced alignment did not converge", (directory / "REPORT.md").read_text())
        self.assertEqual(read_json(directory / "attempt.json")["status"], "failed")

    def test_resume_uses_verified_archived_video_after_readback_failure(self):
        class BrokenAfterMux(SynthFixture):
            def align(self, audio, text, language):
                if audio.name.startswith("observation-"):
                    raise ValueError("readback stopped")
                return super().align(audio, text, language)

        broken = BrokenAfterMux()
        self.prepare(broken)
        with patch("videodub.cli.LocalModels", return_value=broken):
            self.assertEqual(self.cli("export"), 1)
        prior = self.iterations / "v001"
        with patch("videodub.cli.LocalModels", return_value=SynthFixture()), \
                patch("videodub.synthesis.mux", side_effect=AssertionError("should not render another video")):
            self.assertEqual(self.cli("export", "--resume-from", str(prior)), 0)
        resumed = self.iterations / "v002"
        self.assertEqual((resumed / "dubbed.mp4").read_bytes(), (prior / "dubbed.mp4").read_bytes())
        self.assertTrue((resumed / "zh.srt").is_file())
        self.assertEqual(read_json(resumed / "attempt.json")["status"], "draft")

        self.job.joinpath("segments.json").write_text(self.job.joinpath("segments.json").read_text() + "\n")
        with patch("videodub.cli.LocalModels", return_value=SynthFixture()):
            self.assertEqual(self.cli("export", "--resume-from", str(prior)), 1)
        self.assertFalse((self.iterations / "v003" / "dubbed.mp4").exists())

    def test_repeated_exports_get_distinct_immutable_artifact_sets(self):
        model = SynthFixture()
        self.prepare(model)
        with patch("videodub.cli.LocalModels", return_value=model):
            self.assertEqual(self.cli("export"), 0)
            self.assertEqual(self.cli("export"), 0)
        v1, v2 = (self.iterations / f"v{i:03}" for i in (1, 2))
        for filename in ("dubbed.mp4", "en.srt", "zh.srt", "quality.json", "alignment.json", "segments.json", "dubs.json"):
            self.assertEqual((v1 / filename).read_bytes(), (v2 / filename).read_bytes())
        self.assertNotEqual((v1 / "dubbed.mp4").stat().st_ino, (v2 / "dubbed.mp4").stat().st_ino)
        self.assertEqual(read_json(v2 / "attempt.json")["status"], "draft")
        report = (v2 / "REPORT.md").read_text()
        self.assertIn("待审", report)
        self.assertIn("`docs/quality.md`", report)
