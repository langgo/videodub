from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json

from videodub.cli import main
from videodub.project import fetch

URL = "https://youtu.be/sjgZxuCm_8Q?si=example"


class BrowserDownloadTests(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def sample_reply(self, args, **kwargs):
        path = Path(args[args.index("-o") + 1].replace("%(ext)s", "mp4"))
        path.write_bytes(b"test-download-fixture")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"id": "sjgZxuCm_8Q", "path": str(path)}), stderr="")

    def test_anonymous_download_does_not_read_browser_session(self):
        job = self.root / "job"
        with patch("videodub.project.run", side_effect=self.sample_reply) as process, \
                patch("videodub.project.probe", return_value=SimpleNamespace(audio_stream=1)):
            path = fetch(URL, job)
        self.assertEqual(path.read_bytes(), b"test-download-fixture")
        cmd = process.call_args.args[0]
        self.assertNotIn("--cookies-from-browser", cmd)
        self.assertEqual(cmd[-2:], ["--", URL])

    def test_authenticated_download_only_activates_on_explicit_browser_flag(self):
        job = self.root / "job"
        with patch("videodub.project.run", side_effect=self.sample_reply) as process, \
                patch("videodub.project.probe", return_value=SimpleNamespace(audio_stream=1)):
            path = fetch(URL, job, cookies_from_browser="chrome")
        cmd = process.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--cookies-from-browser") + 1], "chrome")
        self.assertNotIn("--cookies", cmd)
        metadata = json.loads((job / "download.json").read_text())
        self.assertEqual(metadata["video_id"], "sjgZxuCm_8Q")
        self.assertEqual(set(p.name for p in job.iterdir()), {path.name, "download.json"})
        self.assertNotIn("chrome", json.dumps(metadata))

    def test_wrong_domain_and_profile_spec_never_launch_authenticated_download(self):
        with patch("videodub.project.run") as process:
            for url, browser in [("https://youtu.be.example/sjgZxuCm_8Q", "chrome"),
                                 ("https://www.youtube.com/feed/subscriptions", "chrome"),
                                 (URL, "chrome:some-other-profile")]:
                with self.subTest(url=url, browser=browser), self.assertRaises(ValueError):
                    fetch(url, self.root / "job", cookies_from_browser=browser)
        process.assert_not_called()

    def test_failed_browser_download_redacts_downloader_diagnostics(self):
        job = self.root / "job"
        with patch("videodub.project.run", return_value=SimpleNamespace(returncode=1, stdout="",
                    stderr="credential-like-example-which-must-not-leak")):
            with self.assertRaisesRegex(ValueError, "browser") as err:
                fetch(URL, job, cookies_from_browser="safari")
        self.assertNotIn("credential-like-example", str(err.exception))
        self.assertFalse((job / "download.json").exists())

    def test_source_identity_cannot_be_replaced_by_a_different_video(self):
        def wrong_video(args, **kwargs):
            result = self.sample_reply(args, **kwargs)
            row = json.loads(result.stdout)
            result.stdout = json.dumps({**row, "id": "12345678901"})
            return result

        job = self.root / "job"
        with patch("videodub.project.run", side_effect=wrong_video), \
                patch("videodub.project.probe", return_value=SimpleNamespace(audio_stream=1)), \
                self.assertRaisesRegex(ValueError, "video ID"):
            fetch(URL, job)
        self.assertFalse((job / "source.mp4").exists())

    def test_local_source_rejects_the_browser_option(self):
        text = StringIO()
        with redirect_stderr(text):
            result = main(["--iterations-dir", str(self.root / "versions"), "run", "source.mp4", "--job",
                           str(self.root / "job"), "--cookies-from-browser", "chrome"])
        self.assertEqual(result, 1)
        self.assertIn("YouTube", text.getvalue())
