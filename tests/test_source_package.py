from pathlib import Path
from subprocess import run
from sys import executable
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]


class SourcePackageTests(TestCase):
    def test_source_zip_includes_entrypoints_and_excludes_local_data(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            output, repeat = root / 'candidate.zip', root / 'repeat.zip'
            for path in (output, repeat):
                proc = run([executable, str(ROOT / 'scripts/package_source.py'), str(path)],
                           cwd=root, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(output.read_bytes(), repeat.read_bytes())
            with ZipFile(output) as bundle:
                members = {name.split('/', 1)[1] for name in bundle.namelist()}
                self.assertTrue({'README.md', '.gitattributes', 'pyproject.toml', 'videodub/cli.py', 'examples/README.md',
                                 'examples/kl-divergence/README.md', 'examples/kl-divergence/download.json',
                                 'examples/covering-10-points/README.md', 'examples/covering-10-points/download.json',
                                 '.python-version', 'uv.lock', 'docs/architecture.md', 'docs/quality.md',
                                 'tests/test_cli.py', 'runtimes/tts/pyproject.toml',
                                 'runtimes/tts/uv.lock', 'runtimes/tts/.python-version'} <= members)
                self.assertNotIn('QUALITY.md', members)
                self.assertNotIn('requirements-macos-arm64.txt', members)
                self.assertFalse(any(name.startswith(('work/', 'outputs/', 'iterations/', '.cache/', '.venv/',
                                                      'docs/superpowers/'))
                                     or '__pycache__' in name or name.endswith(('.mp4', '.wav', '.onnx', '.pt'))
                                     for name in members))

    def test_source_zip_rejects_symlinked_public_files(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            source = root / 'source'
            source.mkdir()
            private = root / 'local.txt'
            private.write_text('local-only', encoding='utf-8')
            try:
                (source / 'README.md').symlink_to(private)
            except OSError as exc:
                if getattr(exc, 'winerror', None) == 1314:
                    self.skipTest('Windows symlink privilege unavailable')
                raise
            output = root / 'candidate.zip'
            proc = run([executable, str(ROOT / 'scripts/package_source.py'), '--source', str(source), str(output)],
                       capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('symbolic link', proc.stderr)
            self.assertFalse(output.exists())

    def test_source_zip_never_overwrites_a_previous_snapshot(self):
        with TemporaryDirectory() as work:
            output = Path(work) / 'already-exists.zip'
            output.write_bytes(b'keep')
            proc = run([executable, str(ROOT / 'scripts/package_source.py'), str(output)],
                       capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('already exists', proc.stderr)
            self.assertEqual(output.read_bytes(), b'keep')
