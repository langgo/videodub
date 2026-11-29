from pathlib import Path
from subprocess import run
from sys import executable
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from videodub.cli import main
from videodub.backends import LocalModels
from videodub import environment
from videodub.project import read_json


class DeviceTests(TestCase):
    def test_mac_auto_prefers_mps_and_explicit_cpu_stays_cpu(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True),
                                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))
        with patch.dict('sys.modules', {'torch': torch}), patch.object(environment, 'system', return_value='Darwin'):
            self.assertEqual(environment.resolve_device('auto'), 'mps')
            self.assertEqual(environment.resolve_device('mps'), 'mps')
            self.assertEqual(environment.resolve_device('cpu'), 'cpu')
            self.assertEqual(environment.resolve_device('cuda'), 'cuda')

    def test_unavailable_mps_is_an_error_only_when_explicitly_requested(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False),
                                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
        with patch.dict('sys.modules', {'torch': torch}), patch.object(environment, 'system', return_value='Darwin'):
            self.assertEqual(environment.resolve_device('auto'), 'cpu')
            with self.assertRaisesRegex(ValueError, 'MPS'):
                environment.resolve_device('mps')

    def test_windows_and_linux_do_not_auto_select_mps(self):
        for platform in ('Windows', 'Linux'):
            for available in (True, False):
                torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available),
                                        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))
                with self.subTest(platform=platform, cuda=available), patch.dict('sys.modules', {'torch': torch}), \
                        patch.object(environment, 'system', return_value=platform):
                    self.assertEqual(environment.resolve_device('auto'), 'cuda' if available else 'cpu')
                    with self.assertRaisesRegex(ValueError, 'MPS'):
                        environment.resolve_device('mps')

    def test_doctor_accepts_mps_only_when_both_runtime_probes_pass(self):
        for worker_ok in (True, False):
            with self.subTest(worker_ok=worker_ok), TemporaryDirectory() as temp:
                interpreter = Path(temp) / 'python'
                interpreter.write_bytes(b'fixture-launcher')
                replies = [SimpleNamespace(returncode=0, stdout='mps\n', stderr=''),
                           SimpleNamespace(returncode=0 if worker_ok else 1, stdout='', stderr='')]
                with patch.object(environment, 'which', return_value='/fixture/tool'), \
                        patch.object(environment, 'find_spec', return_value=object()), \
                        patch.object(environment, 'voice_python', return_value=interpreter), \
                        patch.object(environment, 'run', side_effect=replies):
                    self.assertEqual(environment.doctor(device='auto'), 0 if worker_ok else 1)

    def test_doctor_checks_matrix_results_even_with_python_optimization(self):
        setup = '''
import sys, types
class WrongTensor:
    def __matmul__(self, other): return self
    def cpu(self): return self
    def sum(self): return self
    def item(self): return 7
torch = types.ModuleType('torch')
torch.ones = lambda *args, **kwargs: WrongTensor()
sys.modules['torch'] = torch
sys.modules['torchaudio'] = types.ModuleType('torchaudio')
transformers = types.ModuleType('transformers')
transformers.AutoModelForMultimodalLM = object
sys.modules['transformers'] = transformers
sys.modules['qwen_tts'] = types.ModuleType('qwen_tts')
'''

        def optimized_probe(args, **kwargs):
            return run([executable, '-O', '-c', setup + '\n' + args[2], *args[3:]],
                       capture_output=True, text=True,
                       env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1])})

        with patch.object(environment, 'which', return_value='/fixture/tool'), \
                patch.object(environment, 'find_spec', return_value=object()), \
                patch.object(environment, 'voice_python', return_value=Path(executable)), \
                patch.object(environment, 'run', side_effect=optimized_probe):
            self.assertEqual(environment.doctor(device='cpu'), 1)

    def test_auto_uses_cuda_or_cpu_without_silent_explicit_fallback(self):
        for available in (True, False):
            torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available))
            with self.subTest(available=available), patch.dict('sys.modules', {'torch': torch}):
                self.assertEqual(environment.resolve_device('auto'), 'cuda' if available else 'cpu')
                self.assertEqual(environment.resolve_device('cpu'), 'cpu')
                if available:
                    self.assertEqual(environment.resolve_device('cuda'), 'cuda')
                else:
                    with self.assertRaisesRegex(ValueError, 'CUDA'):
                        environment.resolve_device('cuda')

    def test_tts_python_keeps_virtual_environment_launcher_path(self):
        import sys

        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            launcher = root / "voice-env" / "python"
            launcher.parent.mkdir()
            try:
                launcher.symlink_to(sys.executable)
            except OSError as exc:
                if getattr(exc, "winerror", None) == 1314:
                    self.skipTest("Windows symlink privilege unavailable")
                raise
            self.assertEqual(environment.voice_python(launcher), launcher)

    def test_windows_cli_help_writes_utf8_when_stdout_is_redirected(self):
        script = "from videodub.cli import main; import sys; sys.platform='win32'; main(['--help'])"
        env = {**os.environ, 'PYTHONIOENCODING': 'ascii'}
        result = run([executable, '-c', script], env=env, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode('ascii', errors='replace'))
        self.assertIn('本地英文视频', result.stdout.decode('utf-8'))

    def test_json_from_windows_powershell_accepts_utf8_bom(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'review.json'
            path.write_text('{"note": "通过"}', encoding='utf-8-sig')
            self.assertEqual(read_json(path), {'note': '通过'})

    def test_cli_accepts_explicit_device_for_model_setup(self):
        with TemporaryDirectory() as temp, patch('videodub.cli.LocalModels') as models:
            try:
                status = main(['--model-cache', temp, '--device', 'cpu', 'models'])
            except SystemExit as exc:
                self.fail(f'--device rejected by parser: {exc}')
            self.assertEqual(status, 0)
            self.assertEqual(models.call_args.kwargs['device'], 'cpu')

    def test_cli_accepts_mps_without_loading_models_for_setup(self):
        with TemporaryDirectory() as temp, patch('videodub.cli.LocalModels') as models:
            try:
                status = main(['--model-cache', temp, '--device', 'mps', 'models'])
            except SystemExit as exc:
                self.fail(f'MPS rejected by parser: {exc}')
            self.assertEqual(status, 0)
            self.assertEqual(models.call_args.kwargs['device'], 'mps')


class TorchAdapterTests(TestCase):
    def test_mps_dtype_is_float32_without_querying_cuda(self):
        def unsupported_cuda_query():
            raise AssertionError('MPS must not query CUDA dtype support')

        torch = SimpleNamespace(float32='float32', float16='float16', bfloat16='bfloat16',
                                cuda=SimpleNamespace(is_bf16_supported=unsupported_cuda_query),
                                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))
        with patch.dict('sys.modules', {'torch': torch}), patch.object(environment, 'system', return_value='Darwin'):
            model = LocalModels(Path('unused'), device='mps')
            self.assertEqual(model._dtype, 'float32')
            self.assertIn('torch-v1:mps;', model.identity)
            self.assertNotEqual(model.voice_identity, LocalModels(Path('unused'), device='cpu').voice_identity)

    def test_cpu_and_cuda_have_different_cache_identities(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        with patch.dict('sys.modules', {'torch': torch}):
            cpu = LocalModels(Path('unused'), device='cpu')
            gpu = LocalModels(Path('unused'), device='cuda')
            self.assertNotEqual(cpu.identity, gpu.identity)
            self.assertNotEqual(cpu.voice_identity, gpu.voice_identity)

    def test_windowed_separation_keeps_exact_samples_and_context(self):
        from videodub.backends import _estimate_vocals

        samples = np.arange(38, dtype=np.float32).reshape(2, 19)
        lengths = []

        def predict(block):
            lengths.append(block.shape[1])
            return block / 2

        result = _estimate_vocals(samples, predict, width=6, context=2)
        np.testing.assert_array_equal(result, samples / 2)
        self.assertEqual(lengths, [8, 10, 9, 3])

    def test_model_setup_prefetches_separator_and_respects_without_tts(self):
        with TemporaryDirectory() as temp:
            model = LocalModels(Path(temp), device='cpu')
            with patch.object(model, '_snapshot') as snapshot, patch.object(model, '_speaker_paths'), \
                    patch.object(model, '_separator_weights') as separator:
                model.download(include_tts=False)
            self.assertEqual([c.args[0].repo for c in snapshot.call_args_list],
                             ['Qwen/Qwen3-ASR-0.6B-hf', 'Qwen/Qwen3-ForcedAligner-0.6B-hf', 'tencent/HY-MT1.5-1.8B'])
            separator.assert_called_once_with()
