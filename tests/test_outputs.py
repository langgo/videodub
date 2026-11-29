from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import os
import json
from types import SimpleNamespace
from subprocess import run
from shutil import copyfile, which

from test_media import ffmpeg
from test_project import LocalModels
from test_synthesis import SynthFixture
from videodub.cli import main
from videodub.project import digest, load_lines, prepare, read_json, save_lines, translate, write_json
from videodub.quality import review_template
from videodub.synthesis import dub


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class PipelineFixture(SynthFixture, LocalModels):
    def transcribe(self, audio, language=None):
        return (LocalModels.transcribe(self, audio) if language is None
                else SynthFixture.transcribe(self, audio, language))

    def align(self, audio, text, language):
        return (LocalModels.align(self, audio, text, language) if language == "English"
                else SynthFixture.align(self, audio, text, language))


class DefaultOutputTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "lesson.mp4"
        self.job = self.root / "outputs/lesson"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=duration=3:size=160x90:rate=20",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
               "-c:v", "libx264", "-c:a", "aac", self.source)

    def cli(self, *args, model=None):
        output, errors = StringIO(), StringIO()
        with working_directory(self.root), redirect_stdout(output), redirect_stderr(errors), \
                patch("videodub.cli.LocalModels", return_value=model or SynthFixture()):
            try:
                status = main(list(args))
            except SystemExit as exc:
                status = exc.code
        self.assertIn(status, (0, 1, 2, 3), errors.getvalue())
        return status, output.getvalue(), errors.getvalue()

    def prepared(self, model=None):
        lines = translate(prepare(self.source, self.job, LocalModels()), LocalModels())
        save_lines(self.job, lines)
        synth = model or SynthFixture()
        dub(lines, self.job, synth)
        return synth

    def test_prepare_without_job_uses_the_video_filename(self):
        named = self.source.with_name("概率分布 lesson.mp4")
        self.source.rename(named)
        status, _, errors = self.cli("prepare", str(named), model=LocalModels())
        self.assertEqual(status, 0, errors)
        job = self.root / "outputs/概率分布 lesson"
        self.assertTrue((job / "prepared/source.wav").is_file())
        self.assertTrue((job / "segments.json").is_file())
        self.assertFalse((self.root / "iterations").exists())

    def test_default_run_delivers_current_files_without_iterations(self):
        synth = self.prepared()
        status, output, errors = self.cli("run", str(self.source), model=synth)
        self.assertEqual(status, 0, errors)
        for name in ("dubbed.mp4", "en.srt", "zh.srt", "REPORT.md", "quality.json", "attempt.json"):
            self.assertTrue((self.job / name).is_file(), name)
        self.assertIn(str(self.job), output)
        for stage in ('[1/5]', '[2/5]', '[3/5]', '[4/5]', '[5/5]'):
            self.assertIn(stage, output)
        self.assertIn('中文配音', output)
        self.assertTrue((self.job / 'logs/runtime.log').is_file())
        self.assertEqual(read_json(self.job / "export.json")["path"], ".")
        self.assertFalse((self.root / "iterations").exists())
        self.assertFalse((self.job / "iterations").exists())

    def test_fresh_run_needs_only_a_source_and_keeps_all_outputs_together(self):
        status, _, errors = self.cli("run", str(self.source), model=PipelineFixture())
        self.assertEqual(status, 0, errors)
        self.assertTrue((self.job / "prepared/source.wav").is_file())
        self.assertTrue((self.job / "dubbed.mp4").is_file())
        self.assertTrue((self.job / "zh.srt").is_file())
        self.assertEqual(read_json(self.job / "quality.json")["status"], "draft")

    def test_run_rejects_a_source_at_its_default_delivery_path(self):
        job = self.root / "outputs/dubbed"
        job.mkdir(parents=True)
        source = job / "dubbed.mp4"
        self.source.rename(source)
        before = digest(source)
        status, _, errors = self.cli("run", str(source), model=PipelineFixture())
        self.assertEqual(digest(source), before)
        self.assertEqual(status, 1)
        self.assertIn("--job", errors)
        self.assertEqual(list(job.iterdir()), [source])

    def test_prepare_does_not_append_logs_to_the_source_video(self):
        source = self.job / "logs/runtime.log"
        source.parent.mkdir(parents=True)
        self.source.rename(source)
        before = digest(source)
        status, _, errors = self.cli("prepare", str(source), "--job", str(self.job), model=LocalModels())
        self.assertEqual(digest(source), before)
        self.assertEqual(status, 1)
        self.assertIn("--job", errors)
        self.assertFalse((self.job / "source.json").exists())

    def test_export_rejects_a_prepared_source_at_the_delivery_path(self):
        self.job.mkdir(parents=True)
        source = self.job / "dubbed.mp4"
        self.source.rename(source)
        self.source = source
        synth = self.prepared()
        before = digest(source)
        status, _, errors = self.cli("export", "--job", str(self.job), model=synth)
        self.assertEqual(digest(source), before)
        self.assertEqual(status, 1)
        self.assertIn("--job", errors)
        self.assertFalse((self.job / "attempt.json").exists())

    def test_fetch_without_job_uses_the_remote_title(self):
        def download_reply(args, **kwargs):
            result = {"id": "sjgZxuCm_8Q", "title": "KL Divergence"}
            if "-o" in args:
                path = Path(args[args.index("-o") + 1].replace("%(ext)s", "mp4"))
                path.write_bytes(b"downloaded-test-video")
                result["path"] = str(path)
            return SimpleNamespace(returncode=0, stdout=json.dumps(result), stderr="")

        with patch("videodub.project.run", side_effect=download_reply), \
                patch("videodub.project.probe", return_value=SimpleNamespace(audio_stream=1)):
            status, _, errors = self.cli("fetch", "https://youtu.be/sjgZxuCm_8Q")
        self.assertEqual(status, 0, errors)
        job = self.root / "outputs/KL Divergence"
        self.assertEqual((job / "source.mp4").read_bytes(), b"downloaded-test-video")
        self.assertEqual(read_json(job / "download.json")["video_id"], "sjgZxuCm_8Q")

    def test_remote_title_lookup_rejects_a_different_video(self):
        from videodub.project import video_title

        reply = SimpleNamespace(returncode=0, stdout=json.dumps({"id": "different", "title": "Title"}), stderr="")
        with patch("videodub.project.run", return_value=reply), self.assertRaisesRegex(ValueError, "video ID"):
            video_title("https://youtu.be/sjgZxuCm_8Q")

    def test_remote_title_browser_failure_does_not_expose_diagnostics(self):
        from videodub.project import video_title

        reply = SimpleNamespace(returncode=1, stdout="", stderr="private-browser-diagnostic")
        with patch("videodub.project.run", return_value=reply), self.assertRaises(ValueError) as error:
            video_title("https://youtu.be/sjgZxuCm_8Q", cookies_from_browser="chrome")
        self.assertNotIn("private-browser-diagnostic", str(error.exception))

    def test_repeat_default_run_reuses_work_and_updates_current_result(self):
        self.prepared()
        self.assertEqual(self.cli("run", str(self.source))[0], 0)
        before = (self.job / "dubbed.mp4").read_bytes()
        checkpoint = (self.job / "prepared/source.wav").stat().st_mtime_ns
        self.assertEqual(self.cli("run", str(self.source))[0], 0)
        self.assertEqual((self.job / "dubbed.mp4").read_bytes(), before)
        self.assertEqual((self.job / "prepared/source.wav").stat().st_mtime_ns, checkpoint)
        self.assertEqual(read_json(self.job / "attempt.json")["status"], "draft")
        self.assertFalse(list(self.job.rglob("v001")))

    def test_same_name_different_video_keeps_previous_result(self):
        self.prepared()
        self.assertEqual(self.cli("run", str(self.source))[0], 0)
        prior = {n: (self.job / n).read_bytes() for n in ("dubbed.mp4", "REPORT.md", "attempt.json")}
        other = self.root / "other/lesson.mp4"
        other.parent.mkdir()
        other.write_bytes(self.source.read_bytes() + b"different-source")
        status, _, errors = self.cli("run", str(other))
        self.assertEqual(status, 1)
        self.assertIn("--job", errors)
        self.assertEqual({n: (self.job / n).read_bytes() for n in prior}, prior)

    def test_url_cannot_replace_a_task_prepared_from_local_video(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        prior = {n: (self.job / n).read_bytes() for n in ("dubbed.mp4", "REPORT.md", "attempt.json")}
        other = self.root / "downloaded.mp4"
        other.write_bytes(self.source.read_bytes() + b"remote-video")
        with patch("videodub.cli.fetch", return_value=other):
            status, _, errors = self.cli("run", "https://youtu.be/sjgZxuCm_8Q", "--job", str(self.job))
        self.assertEqual(status, 1)
        self.assertIn("--job", errors)
        after = {n: (self.job / n).read_bytes() if (self.job / n).exists() else None for n in prior}
        self.assertEqual(after, prior)

    def test_mismatched_download_and_prepared_source_keeps_previous_result(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        prior = {n: (self.job / n).read_bytes() for n in ("dubbed.mp4", "REPORT.md", "attempt.json")}
        other = self.job / "remote.mp4"
        other.write_bytes(self.source.read_bytes() + b"different-download")
        url = "https://youtu.be/sjgZxuCm_8Q"
        write_json(self.job / "download.json", {"url": url, "video_id": "sjgZxuCm_8Q",
                                               "path": "remote.mp4", "sha256": digest(other)})
        with patch("videodub.cli.fetch", return_value=other):
            status, _, errors = self.cli("run", url, "--job", str(self.job))
        self.assertEqual(status, 1)
        self.assertIn("--job", errors)
        after = {n: (self.job / n).read_bytes() if (self.job / n).exists() else None for n in prior}
        self.assertEqual(after, prior)

    def test_fetch_cannot_attach_a_remote_source_to_a_completed_local_task(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        prior = (self.job / "dubbed.mp4").read_bytes()

        def reply(args, **kwargs):
            data = {"id": "sjgZxuCm_8Q", "title": "lesson"}
            if "-o" in args:
                path = Path(args[args.index("-o") + 1].replace("%(ext)s", "mp4"))
                path.write_bytes(b"different-remote-video")
                data["path"] = str(path)
            return SimpleNamespace(returncode=0, stdout=json.dumps(data), stderr="")

        with patch("videodub.project.run", side_effect=reply), \
                patch("videodub.project.probe", return_value=SimpleNamespace(audio_stream=1)):
            status, _, _ = self.cli("fetch", "https://youtu.be/sjgZxuCm_8Q")
        self.assertEqual(status, 1)
        self.assertFalse((self.job / "download.json").exists())
        self.assertEqual((self.job / "dubbed.mp4").read_bytes(), prior)

    def test_prepare_cannot_replace_a_fetched_source_with_different_local_bytes(self):
        self.job.mkdir(parents=True)
        downloaded = self.job / "source.mp4"
        downloaded.write_bytes(self.source.read_bytes() + b"downloaded-source")
        write_json(self.job / "download.json", {"url": "https://youtu.be/sjgZxuCm_8Q",
                   "video_id": "sjgZxuCm_8Q", "path": "source.mp4", "sha256": digest(downloaded)})
        before = (self.job / "download.json").read_bytes()
        status, _, _ = self.cli("prepare", str(self.source), model=LocalModels())
        self.assertEqual(status, 1)
        self.assertFalse((self.job / "source.json").exists())
        self.assertFalse((self.job / "prepared").exists())
        self.assertEqual((self.job / "download.json").read_bytes(), before)

    def test_invalid_local_browser_flag_preserves_current_result(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        prior = {n: (self.job / n).read_bytes() for n in
                 ("dubbed.mp4", "zh.srt", "REPORT.md", "export.json", "attempt.json")}
        status, _, errors = self.cli("run", str(self.source), "--job", str(self.job),
                                     "--cookies-from-browser", "chrome")
        self.assertEqual(status, 1)
        self.assertIn("YouTube", errors)
        after = {n: (self.job / n).read_bytes() if (self.job / n).exists() else None for n in prior}
        self.assertEqual(after, prior)

    def test_invalid_browser_url_combination_preserves_current_result(self):
        self.prepared()
        self.assertEqual(self.cli('export', '--job', str(self.job))[0], 0)
        url = 'https://example.com/video'
        remote = self.job / 'source.mp4'
        remote.write_bytes(self.source.read_bytes())
        write_json(self.job / 'download.json', {'url': url, 'video_id': 'fixture', 'path': 'source.mp4',
                                               'sha256': digest(remote)})
        before = {n: (self.job / n).read_bytes() for n in ('dubbed.mp4', 'export.json', 'attempt.json')}
        status, _, errors = self.cli('run', url, '--job', str(self.job), '--cookies-from-browser', 'chrome')
        self.assertEqual(status, 1)
        self.assertIn('YouTube', errors)
        after = {n: (self.job / n).read_bytes() if (self.job / n).exists() else None for n in before}
        self.assertEqual(after, before)

    def test_prepare_directory_does_not_create_a_job(self):
        directory = self.root / 'input-directory'
        directory.mkdir()
        job = self.root / 'invalid-job'
        status, _, _ = self.cli('prepare', str(directory), '--job', str(job), model=LocalModels())
        self.assertEqual(status, 1)
        self.assertFalse(job.exists())

    def test_optional_archive_keeps_verification_on_visible_current_files(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        status, _, errors = self.cli("--iterations-dir", str(self.root / "versions"),
                                    "export", "--job", str(self.job))
        self.assertEqual(status, 0, errors)
        self.assertTrue((self.root / "versions/v001/dubbed.mp4").is_file())
        with (self.job / "zh.srt").open("a") as file:
            file.write("changed visible subtitle\n")
        self.assertEqual(self.cli("verify", "--job", str(self.job))[0], 2)

    def test_symlink_input_task_name_uses_the_supplied_filename(self):
        original = self.source.with_name("original.mp4")
        self.source.rename(original)
        try:
            self.source.symlink_to(original)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege unavailable")
            raise
        status, _, errors = self.cli("prepare", str(self.source), model=LocalModels())
        self.assertEqual(status, 0, errors)
        self.assertTrue((self.job / "prepared/source.wav").is_file())
        self.assertFalse((self.root / "outputs/original").exists())

    def test_explicit_job_delivers_current_result_in_that_job(self):
        self.prepared()
        status, _, errors = self.cli("export", "--job", str(self.job))
        self.assertEqual(status, 0, errors)
        self.assertTrue((self.job / "dubbed.mp4").is_file())
        self.assertFalse((self.root / "iterations").exists())

    def test_failed_reexport_removes_old_subtitles_but_keeps_new_draft(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        lines = load_lines(self.job)
        lines[0] = replace(lines[0], zh="新配音。", zh_spoken="新配音。")
        save_lines(self.job, lines)

        class FailedReadback(SynthFixture):
            def align(self, audio, text, language):
                if audio.name.startswith("observation-"):
                    raise ValueError("readback stopped")
                return super().align(audio, text, language)

        broken = FailedReadback()
        dub(lines, self.job, broken)
        status, _, _ = self.cli("export", "--job", str(self.job), model=broken)
        self.assertEqual(status, 1)
        self.assertTrue((self.job / "dubbed.mp4").is_file())
        self.assertFalse((self.job / "en.srt").exists())
        self.assertFalse((self.job / "zh.srt").exists())
        self.assertFalse((self.job / "export.json").exists())
        self.assertEqual(read_json(self.job / "attempt.json")["status"], "failed")

    def test_resume_can_use_the_current_draft_directory(self):
        class FailedReadback(SynthFixture):
            def align(self, audio, text, language):
                if audio.name.startswith("observation-"):
                    raise ValueError("readback stopped")
                return super().align(audio, text, language)

        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job), model=FailedReadback())[0], 1)
        video = (self.job / "dubbed.mp4").read_bytes()
        with patch("videodub.synthesis.mux", side_effect=AssertionError("should reuse current draft")):
            status, _, errors = self.cli("export", "--job", str(self.job), "--resume-from", str(self.job))
        self.assertEqual(status, 0, errors)
        self.assertEqual((self.job / "dubbed.mp4").read_bytes(), video)
        self.assertTrue((self.job / "zh.srt").is_file())

    def test_invalid_resume_preserves_the_only_draft_for_subsequent_resume(self):
        class FailedReadback(SynthFixture):
            def align(self, audio, text, language):
                if audio.name.startswith("observation-"):
                    raise ValueError("readback stopped")
                return super().align(audio, text, language)

        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job), model=FailedReadback())[0], 1)
        self.assertFalse(list((self.job / "exports").glob("*/dubbed.mp4")))
        before = {path.name: path.read_bytes() for path in self.job.iterdir() if path.is_file()}
        status, _, _ = self.cli("--iterations-dir", str(self.root / "versions"), "export",
                                "--job", str(self.job), "--resume-from", str(self.job / "mistyped"))
        self.assertEqual(status, 1)
        self.assertEqual({path.name: path.read_bytes() for path in self.job.iterdir() if path.is_file()}, before)
        self.assertFalse((self.root / "versions").exists())

        class DifferentVoice(SynthFixture):
            voice_identity = "different-voice-requires-new-dubs"

        status, _, _ = self.cli("export", "--job", str(self.job), "--resume-from", str(self.job),
                                model=DifferentVoice())
        self.assertEqual(status, 1)
        self.assertEqual({path.name: path.read_bytes() for path in self.job.iterdir() if path.is_file()}, before)
        with patch("videodub.synthesis.mux", side_effect=AssertionError("must reuse the retained draft")):
            status, _, errors = self.cli("export", "--job", str(self.job), "--resume-from", str(self.job))
        self.assertEqual(status, 0, errors)
        self.assertEqual((self.job / "dubbed.mp4").read_bytes(), before["dubbed.mp4"])
        self.assertEqual(read_json(self.job / "attempt.json")["status"], "draft")

    def test_rejected_resume_metadata_leaves_current_delivery_and_archives_unchanged(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        before = {path.name: path.read_bytes() for path in self.job.iterdir() if path.is_file()}
        cases = ("malformed_record", "malformed_artifacts", "malformed_hash", "wrong_job", "unsealed",
                 "video_mismatch", "script_mismatch", "dubs_mismatch", "missing_video")
        for case in cases:
            with self.subTest(case=case):
                previous = self.root / case
                previous.mkdir()
                for name in ("attempt.json", "dubbed.mp4", "segments.json", "dubs.json"):
                    copyfile(self.job / name, previous / name)
                record = read_json(previous / "attempt.json")
                if case == "malformed_record":
                    record = []
                elif case == "malformed_artifacts":
                    record["artifacts"] = []
                elif case == "malformed_hash":
                    record["artifacts"]["dubbed.mp4"] = {"sha256": digest(previous / "dubbed.mp4")}
                elif case == "wrong_job":
                    record["job"] = str(self.root / "another-job")
                elif case == "unsealed":
                    record["status"] = "running"
                elif case == "missing_video":
                    (previous / "dubbed.mp4").unlink()
                else:
                    filename = {"video_mismatch": "dubbed.mp4", "script_mismatch": "segments.json",
                                "dubs_mismatch": "dubs.json"}[case]
                    with (previous / filename).open("ab") as file:
                        file.write(b"\n")
                    if case != "video_mismatch":
                        record["artifacts"][filename] = digest(previous / filename)
                write_json(previous / "attempt.json", record)
                try:
                    status, _, _ = self.cli("--iterations-dir", str(self.root / "versions"), "export",
                                            "--job", str(self.job), "--resume-from", str(previous))
                    self.assertEqual(status, 1)
                    self.assertEqual({path.name: path.read_bytes() for path in self.job.iterdir() if path.is_file()}, before)
                    self.assertFalse((self.root / "versions").exists())
                finally:
                    # Keep each malformed fixture independent on the unfixed implementation.
                    for name, content in before.items():
                        (self.job / name).write_bytes(content)

    def test_failure_before_replacement_video_preserves_current_delivery(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        before = {path.name: path.read_bytes() for path in self.job.iterdir() if path.is_file()}

        class DifferentVoice(SynthFixture):
            voice_identity = "different-voice-requires-new-dubs"

        status, _, _ = self.cli("export", "--job", str(self.job), model=DifferentVoice())
        self.assertEqual(status, 1)
        self.assertEqual({path.name: path.read_bytes() for path in self.job.iterdir() if path.is_file()}, before)

    def test_verify_requires_an_export_bound_to_the_dubbing_checkpoint(self):
        synth = self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job), model=synth)[0], 0)
        checkpoint = self.job / "dubs.json"
        before = checkpoint.read_bytes()
        checkpoint.write_bytes(before + b"\n")
        status, output, _ = self.cli("verify", "--job", str(self.job))
        self.assertEqual(status, 2)
        self.assertFalse(json.loads(output)["technical"]["script_identity"])

        checkpoint.write_bytes(before)
        render = self.job / "render.json"
        legacy = read_json(render)
        legacy.pop("dubs_sha256", None)
        write_json(render, legacy)
        write_json(self.job / "export.json", {"path": ".", "render_sha256": digest(render)})
        status, output, _ = self.cli("verify", "--job", str(self.job))
        self.assertEqual(status, 2)
        self.assertIn("re-export", output)
        self.assertTrue((self.job / "dubbed.mp4").is_file())

    def test_verify_rejects_translation_saved_during_media_checks(self):
        from videodub.quality import verify_video

        synth = self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job), model=synth)[0], 0)

        def edit_during_verification(*args, **kwargs):
            lines = load_lines(self.job)
            lines[0] = replace(lines[0], zh="更新后的译文。", zh_spoken="更新后的译文。")
            save_lines(self.job, lines)
            return verify_video(*args, **kwargs)

        with patch("videodub.quality.verify_video", side_effect=edit_during_verification):
            status, output, _ = self.cli("verify", "--job", str(self.job))
        self.assertEqual(status, 2)
        self.assertFalse(json.loads(output)["technical"]["script_identity"])

    def test_export_does_not_approve_audio_after_concurrent_input_edits(self):
        from videodub.synthesis import _observe

        for name in ("segments.json", "dubs.json"):
            with self.subTest(edited=name):
                self.job = self.root / Path(name).stem
                synth = self.prepared()
                archive = self.root / f"{self.job.name}-archive"
                before = {file: (self.job / file).read_bytes() for file in ("segments.json", "dubs.json")}
                fingerprints = {file: digest(self.job / file) for file in before}

                def edit_during_readback(*args, **kwargs):
                    if name == "segments.json":
                        changed = load_lines(self.job)
                        changed[0] = replace(changed[0], zh="译文已经改变。", zh_spoken="译文已经改变。")
                        save_lines(self.job, changed)
                    else:
                        changed = read_json(self.job / name)
                        changed["issues"] = {"test": "the previous dubbing was replaced"}
                        write_json(self.job / name, changed)
                    return _observe(*args, **kwargs)

                with patch("videodub.synthesis._observe", side_effect=edit_during_readback):
                    status, _, errors = self.cli("--iterations-dir", str(archive), "export", "--job", str(self.job), model=synth)
                self.assertEqual(status, 1, errors)
                self.assertIn("changed during export", errors)
                self.assertNotEqual((self.job / name).read_bytes(), before[name])
                self.assertFalse((self.job / "export.json").exists())
                self.assertEqual(self.cli("verify", "--job", str(self.job))[0], 2)
                attempt = read_json(self.job / "attempt.json")
                self.assertEqual(attempt["status"], "failed")
                for file in before:
                    self.assertEqual(attempt["artifacts"][file], fingerprints[file])
                    self.assertEqual((archive / "v001" / file).read_bytes(), before[file])
                self.assertEqual(self.cli("export", "--job", str(self.job), "--resume-from", str(self.job))[0], 1)

    def test_cached_export_copy_failure_preserves_root_pointer_and_verification(self):
        from errno import ENOSPC

        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        self.assertEqual(len(list((self.job / "exports").glob("*/dubbed.mp4"))), 1)
        self.assertEqual(read_json(self.job / "export.json")["path"], ".")
        before = {path.name: path.read_bytes() for path in self.job.iterdir() if path.is_file()}

        def fail_video_copy(source, destination):
            if source.name == "dubbed.mp4":
                raise OSError(ENOSPC, "fixture has no space for the replacement video")
            return copyfile(source, destination)

        with patch("videodub.outputs.copyfile", side_effect=fail_video_copy), \
                patch("videodub.synthesis.mux", side_effect=AssertionError("must use the completed export cache")):
            status, _, _ = self.cli("export", "--job", str(self.job))
        self.assertEqual(status, 1)
        self.assertEqual({path.name for path in self.job.iterdir() if path.is_file()}, set(before))
        for name, content in before.items():
            with self.subTest(preserved_artifact=name):
                self.assertEqual((self.job / name).read_bytes(), content)

        with (self.job / "zh.srt").open("a") as file:
            file.write("corrupted visible subtitle\n")
        status, output, _ = self.cli("verify", "--job", str(self.job))
        with self.subTest(verification="visible root artifacts"):
            self.assertEqual(status, 2)
            quality = json.loads(output)
            self.assertEqual(quality["output"], ".")
            self.assertFalse(quality["technical"]["artifact_identity"])
            self.assertFalse(quality["technical"]["zh_subtitles"])

    def test_review_and_verify_synchronize_current_report_without_rewriting_archive(self):
        self.prepared()
        versions = self.root / "versions"
        self.assertEqual(self.cli("--iterations-dir", str(versions), "export", "--job", str(self.job))[0], 0)
        archive = {path.name: path.read_bytes() for path in (versions / "v001").iterdir() if path.is_file()}
        form = review_template(self.job)
        form.update(reviewer="fixture reviewer", watched_full_video=True)
        form["ratings"] = dict.fromkeys(form["ratings"], 5)
        form["checks"] = dict.fromkeys(form["checks"], True)
        form["issue_resolutions"] = dict.fromkeys(form["issue_resolutions"], "0-3 seconds: fixture checked")
        review_path = self.root / "review.json"
        write_json(review_path, form)
        self.assertEqual(self.cli("review", "--job", str(self.job), "--review-json", str(review_path))[0], 0)
        attempt = read_json(self.job / "attempt.json")
        self.assertEqual(attempt["status"], "passed")
        self.assertEqual(attempt["artifacts"]["quality.json"], digest(self.job / "quality.json"))
        self.assertIn("已通过验收", (self.job / "REPORT.md").read_text())
        self.assertEqual({path.name: path.read_bytes() for path in (versions / "v001").iterdir() if path.is_file()}, archive)

        with (self.job / "zh.srt").open("a") as file:
            file.write("corrupted subtitle\n")
        self.assertEqual(self.cli("verify", "--job", str(self.job))[0], 2)
        quality = read_json(self.job / "quality.json")
        attempt = read_json(self.job / "attempt.json")
        self.assertEqual(attempt["status"], "failed")
        self.assertEqual(attempt["errors"], quality["errors"])
        self.assertEqual(attempt["findings"], quality["findings"])
        self.assertEqual(attempt["artifacts"]["quality.json"], digest(self.job / "quality.json"))
        report = (self.job / "REPORT.md").read_text()
        self.assertIn("未通过或运行失败", report)
        for error in quality["errors"]:
            self.assertIn(error, report)
        self.assertEqual({path.name: path.read_bytes() for path in (versions / "v001").iterdir() if path.is_file()}, archive)

    def test_verify_downgrade_replaces_a_previously_passed_delivery_report(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        form = review_template(self.job)
        form.update(reviewer="fixture reviewer", watched_full_video=True)
        form["ratings"] = dict.fromkeys(form["ratings"], 5)
        form["checks"] = dict.fromkeys(form["checks"], True)
        form["issue_resolutions"] = dict.fromkeys(form["issue_resolutions"], "0-3 seconds: fixture checked")
        review_path = self.root / "review.json"
        write_json(review_path, form)
        self.assertEqual(self.cli("review", "--job", str(self.job), "--review-json", str(review_path))[0], 0)
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        self.assertEqual(read_json(self.job / "attempt.json")["status"], "passed")
        with (self.job / "zh.srt").open("a") as file:
            file.write("corrupted subtitle\n")
        self.assertEqual(self.cli("verify", "--job", str(self.job))[0], 2)
        self.assertEqual(read_json(self.job / "attempt.json")["status"], "failed")
        self.assertEqual(read_json(self.job / "attempt.json")["artifacts"]["quality.json"],
                         digest(self.job / "quality.json"))
        self.assertIn("未通过或运行失败", (self.job / "REPORT.md").read_text())

    def test_verify_checks_delivered_subtitles(self):
        self.prepared()
        self.assertEqual(self.cli("export", "--job", str(self.job))[0], 0)
        with (self.job / "zh.srt").open("a") as file:
            file.write("changed deliverable\n")
        status, _, _ = self.cli("verify", "--job", str(self.job))
        self.assertEqual(status, 2)

    def test_json_commands_remain_machine_readable_even_with_verbose(self):
        self.prepared()
        self.assertEqual(self.cli('export', '--job', str(self.job))[0], 0)
        status, output, errors = self.cli('--verbose', 'review-template', '--job', str(self.job))
        self.assertEqual(status, 0, errors)
        self.assertEqual(Path(json.loads(output)['listen']['dubbed']).resolve(), self.job.resolve() / 'dubbed.mp4')
        status, output, errors = self.cli('--verbose', 'verify', '--job', str(self.job))
        self.assertEqual(status, 3, errors)
        self.assertEqual(json.loads(output)['status'], 'draft')

    def test_dubbing_failure_has_clear_counters_and_retains_detailed_diagnostics(self):
        self.prepared()

        class FailedVoice(SynthFixture):
            voice_identity = 'failing-progress-fixture'

            def synthesize(self, *args, **kwargs):
                raise ValueError('backend-debug-token')

        status, output, errors = self.cli('dub', '--job', str(self.job), model=FailedVoice())
        self.assertEqual(status, 1)
        self.assertIn('就绪 0/2', output)
        self.assertIn('需返工 2', output)
        self.assertIn('2 句配音需返工', errors)
        self.assertNotIn('backend-debug-token', output + errors)
        self.assertIn('backend-debug-token', (self.job / 'logs/runtime.log').read_text())
        self.assertEqual(len(read_json(self.job / 'dubs.json')['issues']), 2)

    def test_explicit_iterations_dir_still_archives_versions(self):
        self.prepared()
        for _ in range(2):
            status, _, errors = self.cli("--iterations-dir", str(self.root / "versions"),
                                        "export", "--job", str(self.job))
            self.assertEqual(status, 0, errors)
        self.assertTrue((self.root / "versions/v001/dubbed.mp4").is_file())
        self.assertTrue((self.root / "versions/v002/dubbed.mp4").is_file())

    def test_task_names_preserve_readable_names_and_are_windows_safe(self):
        from videodub.outputs import task_name

        for name, expected in [("lesson", "lesson"), ("中文 lesson", "中文 lesson"),
                               ("../topic: A/B?", "_topic_ A_B_"), ("CON", "_CON"),
                               ("NUL.txt", "_NUL.txt"), (" lesson. ", "lesson"),
                               ("CONIN$", "_CONIN$"), ("CONOUT$", "_CONOUT$"),
                               ("CON .txt", "_CON .txt"), ("COM1 .log", "_COM1 .log")]:
            with self.subTest(name=name):
                self.assertEqual(task_name(name), expected)

    def test_missing_default_source_does_not_create_outputs(self):
        status, _, _ = self.cli("run", str(self.root / "missing.mp4"))
        self.assertEqual(status, 1)
        self.assertFalse((self.root / "outputs").exists())

    def test_default_outputs_are_ignored_by_git(self):
        repository = Path(__file__).resolve().parents[1]
        if not which("git") or run(["git", "rev-parse", "--show-toplevel"], cwd=repository,
                                   capture_output=True).returncode:
            self.skipTest("Git checkout required for ignore integration")
        result = run(["git", "check-ignore", "outputs/lesson/dubbed.mp4"], cwd=repository,
                     capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
