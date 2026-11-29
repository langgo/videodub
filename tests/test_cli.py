from os import environ
from pathlib import Path
from subprocess import run
from sys import executable, platform
from tempfile import TemporaryDirectory
from unittest import TestCase

from unittest.mock import patch

from videodub.backends import LocalModels, mandarin_prompt


class CliTests(TestCase):
    def test_offline_mode_scopes_model_and_child_environment(self):
        from videodub.cli import main
        from videodub.backends import _offline
        observed = []
        def dispatch(args):
            child = run([executable, '-c', 'import os; print(os.environ.get("HF_HUB_OFFLINE"), os.environ.get("TRANSFORMERS_OFFLINE"))'],
                        capture_output=True, encoding='utf-8', check=True)
            observed.append((_offline(), child.stdout.strip()))
            return 0
        with patch.dict(environ, {'HF_HUB_OFFLINE': '0', 'TRANSFORMERS_OFFLINE': '0'}):
            with patch('videodub.cli._dispatch', side_effect=dispatch):
                code = main(['--offline', 'doctor'])
            self.assertEqual(code, 0)
            self.assertEqual(observed, [(True, '1 1')])
            self.assertEqual(environ['HF_HUB_OFFLINE'], '0')
            self.assertEqual(environ['TRANSFORMERS_OFFLINE'], '0')

    def test_offline_url_is_rejected_before_creating_or_downloading_a_job(self):
        from videodub.cli import main
        with TemporaryDirectory() as temp:
            job = Path(temp) / 'not-created'
            with patch('videodub.cli.default_job') as default, patch('videodub.cli.fetch') as fetch:
                code = main(['--offline', 'run', 'https://youtu.be/sjgZxuCm_8Q', '--job', str(job)])
            self.assertEqual(code, 1)
            default.assert_not_called()
            fetch.assert_not_called()
            self.assertFalse(job.exists())

    def test_help_is_available_without_importing_gpu_models(self):
        proc = run([executable, "-m", "videodub", "--help"], capture_output=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for stage in ("fetch", "prepare", "translate", "models", "background", "dub", "export", "verify", "review-template"):
            self.assertIn(stage, proc.stdout)

    def test_doctor_reports_required_tools_without_creating_cache(self):
        with TemporaryDirectory() as temp:
            cache = Path(temp) / "unused-model-cache"
            proc = run([executable, "-m", "videodub", "--model-cache", str(cache), "doctor"],
                       env={**environ, "PATH": ""}, capture_output=True, encoding="utf-8")
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("ffmpeg", proc.stdout)
            self.assertIn("ffprobe", proc.stdout)
            self.assertIn("winget install Gyan.FFmpeg" if platform == "win32" else "brew install ffmpeg", proc.stdout)
            self.assertNotIn("yt-dlp", proc.stdout)
            self.assertFalse(cache.exists())

    def test_doctor_download_reports_url_only_requirements(self):
        proc = run([executable, "-m", "videodub", "doctor", "--download"],
                   env={**environ, "PATH": ""}, capture_output=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("yt-dlp", proc.stdout)
        self.assertIn("deno", proc.stdout)

    def test_verify_reports_failed_job_without_claiming_release(self):
        with TemporaryDirectory() as job:
            proc = run([executable, "-m", "videodub", "verify", "--job", job], capture_output=True, encoding="utf-8")
            self.assertEqual(proc.returncode, 2)
            self.assertIn('"status": "failed"', proc.stdout)
            self.assertTrue((Path(job) / "quality.json").is_file())

    def test_missing_source_fails_without_creating_a_job(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "missing.mp4"
            job = Path(temp) / "not-created"
            proc = run([executable, "-m", "videodub", "prepare", str(source), "--job", str(job)],
                       capture_output=True, encoding="utf-8")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing.mp4", proc.stderr)
            self.assertFalse(job.exists())

    def test_translation_prompt_isolates_source_from_nearby_context(self):
        target = "KL divergence measures this difference."
        prompt = mandarin_prompt(target, before="We have two distributions.", after="Let's compute it.",
                                 glossary={"KL divergence": "KL 散度", "unrelated": "无关"})
        self.assertTrue(prompt.endswith(target))
        self.assertNotIn("We have two distributions.", prompt)
        self.assertNotIn("Let's compute it.", prompt)
        self.assertIn("KL divergence 翻译成 KL 散度", prompt)
        self.assertNotIn("无关", prompt)
        self.assertNotIn("<context>", prompt)

    def test_translation_removes_duplicate_target_wrappers(self):
        models = LocalModels(Path("unused"))
        with patch.object(models, "_generate_text", return_value="<target><target>分布。</target></target>"):
            self.assertEqual(models.translate("Distribution.", before="Other.", after="", glossary={}), "分布。")

    def test_prompt_labels_are_never_exported_as_spoken_text(self):
        models = LocalModels(Path("unused"))
        replies = ["<target>&lt;context&gt;上文&lt;/context&gt;</target>", "有效译文。"]
        with patch.object(models, "_generate_text", side_effect=replies):
            result = models.translate("Source.", before="Unrelated.", after="", glossary={})
        self.assertEqual(result, "有效译文。")

    def test_malformed_contextual_reply_retries_without_any_surrounding_dialogue(self):
        models = LocalModels(Path("unused"))
        prompts = []

        def generate(prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                return "<target>上文</target><target>文本</target>"
            return "文本。"

        with patch.object(models, "_generate_text", side_effect=generate):
            result = models.translate("Text.", before="UNRELATED INTRO", after="UNRELATED OUTRO", glossary={})
        self.assertEqual(result, "文本。")
        self.assertNotIn("UNRELATED", prompts[1])
        self.assertTrue(prompts[1].endswith("Text."))
