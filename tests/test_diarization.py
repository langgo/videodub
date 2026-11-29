from pathlib import Path
from shutil import which
from subprocess import Popen, PIPE, TimeoutExpired, run
from sys import executable
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import os
import signal
import time
import wave


SCRIPT = '''
from pathlib import Path
import sys
from videodub.backends import LocalModels
from videodub.progress import ProgressSession, activity

root = Path(sys.argv[1])
models = LocalModels(root, device="cpu", speakers=2)
models._speaker_paths = lambda: (root / "segmentation.onnx", root / "embedding.onnx")
try:
    with ProgressSession(root / "runtime.log") as progress:
        progress.phase("准备音轨", 1, 5)
        with activity("检测说话人"):
            turns = models.diarize(root / "source.wav")
except KeyboardInterrupt:
    raise SystemExit(130)
for turn in turns:
    print(turn.speaker, turn.span.start_us, turn.span.end_us)
'''

SHERPA_FIXTURE = '''
from pathlib import Path
from types import SimpleNamespace
import os
import signal
import time


def OfflineSpeakerDiarizationConfig(**options):
    assert options["clustering"].num_clusters == 2
    return SimpleNamespace(validate=lambda: True)


OfflineSpeakerSegmentationModelConfig = SimpleNamespace
OfflineSpeakerSegmentationPyannoteModelConfig = SimpleNamespace
SpeakerEmbeddingExtractorConfig = SimpleNamespace
FastClusteringConfig = SimpleNamespace


class OfflineSpeakerDiarization:
    sample_rate = 16000

    def __init__(self, config):
        pass

    def process(self, waveform):
        assert len(waveform) == 16000
        if os.environ.get("VIDEODUB_DUMMY_DIAZ_BLOCK"):
            # Stand in for a native call that does not service Python interrupts.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            Path(os.environ["VIDEODUB_DUMMY_DIAZ_BLOCK"]).write_text(str(os.getpid()))
            time.sleep(30)
        rows = [SimpleNamespace(speaker=1, start=0.2, end=0.8)]
        return SimpleNamespace(sort_by_start_time=lambda: rows)
'''


@skipUnless(which('ffmpeg'), 'requires FFmpeg')
class DiarizationTests(TestCase):
    def fixture(self, root):
        (root / 'sherpa_onnx.py').write_text(SHERPA_FIXTURE, encoding='utf-8')
        with wave.open(str(root / 'source.wav'), 'wb') as f:
            f.setparams((2, 2, 48_000, 0, 'NONE', 'not compressed'))
            f.writeframes(bytes(48_000 * 4))
        return {**os.environ, 'PYTHONPATH': os.pathsep.join((str(root), str(Path(__file__).resolve().parents[1])))}

    def test_worker_round_trips_typed_turns(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            result = run([executable, '-c', SCRIPT, folder], env=self.fixture(root),
                         capture_output=True, encoding='utf-8', timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr + (root / 'runtime.log').read_text())
            self.assertIn('speaker-01 200000 800000', result.stdout)

    @skipUnless(os.name != 'nt', 'requires POSIX signal delivery')
    def test_ctrl_c_reaps_uninterruptible_speaker_detector(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ready = root / 'detector.pid'
            env = {**self.fixture(root), 'VIDEODUB_DUMMY_DIAZ_BLOCK': str(ready)}
            with Popen([executable, '-c', SCRIPT, folder], env=env, stdout=PIPE, stderr=PIPE,
                       encoding='utf-8', start_new_session=True) as process:
                try:
                    deadline = time.monotonic() + 10
                    while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertTrue(ready.exists(), (root / 'runtime.log').read_text())
                    worker = int(ready.read_text())
                    os.kill(worker, 0)
                    process.send_signal(signal.SIGINT)
                    try:
                        _, errors = process.communicate(timeout=3)
                    except TimeoutExpired:
                        self.fail('Ctrl+C did not stop the CLI while the speaker detector was blocked')
                    self.assertEqual(process.returncode, 130, errors)
                    self.assertIn('已中断', errors)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(worker, 0)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.communicate(timeout=3)
