from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from subprocess import run
from sys import executable
import json
import numpy as np

from videodub import environment, tts_worker


class MPSWorkerTests(TestCase):
    def test_slow_timing_prompt_uses_only_the_original_speaker_embedding(self):
        from dataclasses import dataclass

        @dataclass
        class Item:
            ref_code: str
            ref_spk_embedding: str

        original = Item('regular codes', 'original speaker')
        timing = Item('slow codes', 'do not use this speaker vector')
        selected, = tts_worker._timed_prompt([original], [timing])
        self.assertEqual(selected, Item('slow codes', 'original speaker'))
        self.assertEqual(timing.ref_spk_embedding, 'do not use this speaker vector')

    def test_budget_checks_real_two_dimensional_tokens_before_decoding(self):
        for size, eos, accepted in ((80, False, False), (80, True, True), (5, True, True)):
            with self.subTest(size=size, eos=eos), TemporaryDirectory() as temp:
                tokens = np.ones((1, size), dtype=np.int64)
                if eos:
                    tokens[0, -1] = 2150
                talker = SimpleNamespace(generate=lambda **kwargs: SimpleNamespace(sequences=tokens))
                original = talker.generate
                decoded = []

                def generate(**kwargs):
                    talker.generate(inputs_embeds=np.zeros((1, 120, 8)), max_new_tokens=kwargs['max_new_tokens'])
                    decoded.append(True)
                    return [np.ones(16, dtype=np.float32)], 24000

                model = SimpleNamespace(model=SimpleNamespace(talker=talker, config=SimpleNamespace(
                    talker_config=SimpleNamespace(codec_eos_token_id=2150))),
                    create_voice_clone_prompt=lambda **kwargs: ['prompt'], generate_voice_clone=generate)
                torch = SimpleNamespace(float32='float32', manual_seed=lambda _: None, inference_mode=nullcontext)
                soundfile = SimpleNamespace(read=lambda *a, **kw: (np.ones((16, 1), dtype=np.float32), 24000))
                qwen = SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=lambda *a, **kw: model))
                root = Path(temp)
                reference, output = root / 'ref.wav', root / 'out.f32'
                reference.write_bytes(b'fixture')
                request = dict(text='测试', reference=str(reference), ref_text='Test', output=str(output),
                               seed=7, max_new_tokens=80)
                protocol = StringIO()
                with patch.dict('sys.modules', {'torch': torch, 'qwen_tts': qwen, 'soundfile': soundfile}), \
                        patch('sys.stdin', StringIO(json.dumps(request) + '\n')), redirect_stdout(protocol):
                    tts_worker.main('fixture', 'cpu')
                result = json.loads(protocol.getvalue())
                self.assertIs(talker.generate, original)
                self.assertEqual(output.exists(), accepted)
                self.assertEqual(bool(decoded), accepted)
                if accepted:
                    self.assertEqual(result, {'sample_rate': 24000})
                else:
                    self.assertIn('without end of speech', result['error'])

    def test_native_model_stdout_does_not_pollute_json_protocol(self):
        script = '''
import os,sys,types,json,ctypes
from pathlib import Path
from contextlib import nullcontext
from io import StringIO
import numpy as np
torch=types.ModuleType('torch')
torch.float32='float32'
torch.manual_seed=lambda seed:None
torch.inference_mode=nullcontext
sys.modules['torch']=torch
sf=types.ModuleType('soundfile')
sf.read=lambda *args,**kwargs:(np.ones((16,1),dtype=np.float32),24000)
sys.modules['soundfile']=sf
class Model:
    @staticmethod
    def from_pretrained(*args,**kwargs):
        os.write(1,b'native-loader-note\\n')
        ctypes.CDLL('ucrtbase' if os.name=='nt' else None).printf(b'native-buffered-note\\n')
        return types.SimpleNamespace(create_voice_clone_prompt=lambda **kwargs:[{'ref_text':kwargs['ref_text']}],
                                     generate_voice_clone=lambda **kwargs:([np.ones(16,dtype=np.float32)],24000))
qwen=types.ModuleType('qwen_tts')
qwen.Qwen3TTSModel=Model
sys.modules['qwen_tts']=qwen
from videodub.tts_worker import main
ref=Path(sys.argv[1]).with_name('ref.wav')
ref.write_bytes(b'reference-fixture')
sys.stdin=StringIO(json.dumps({'text':'你好','reference':str(ref),'ref_text':'Hello',
                             'output':sys.argv[1],'seed':7})+'\\n')
main('model','cpu')
'''
        with TemporaryDirectory() as temp:
            result = run([executable, '-c', script, str(Path(temp) / 'speech.f32')],
                         capture_output=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('native-loader-note', result.stdout)
        self.assertNotIn('native-buffered-note', result.stdout)
        self.assertEqual(json.loads(result.stdout), {'sample_rate': 24000})
        self.assertIn('native-loader-note', result.stderr)
        self.assertIn('native-buffered-note', result.stderr)

    def test_worker_uses_mps_float32_and_returns_valid_audio(self):
        configurations = []

        class QwenFixture:
            @staticmethod
            def from_pretrained(path, **options):
                configurations.append(options)
                return SimpleNamespace(create_voice_clone_prompt=lambda **kwargs:[{'ref_text':kwargs['ref_text']}],
                                       generate_voice_clone=lambda **kwargs: ([np.ones(16, dtype=np.float32)], 24000))

        def cuda_dtype_query():
            raise AssertionError('MPS worker must not use CUDA dtype queries')

        torch = SimpleNamespace(float32='float32', float16='float16', bfloat16='bfloat16',
                                cuda=SimpleNamespace(is_bf16_supported=cuda_dtype_query),
                                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
                                manual_seed=lambda seed: None, inference_mode=nullcontext)
        soundfile = SimpleNamespace(read=lambda *args, **kwargs: (np.ones((16, 1), dtype=np.float32), 24000))
        with TemporaryDirectory() as temp:
            output = Path(temp) / 'speech.f32'
            reference = Path(temp) / 'reference.wav'
            reference.write_bytes(b'reference-fixture')
            request = {'text': '你好。', 'reference': str(reference), 'ref_text': 'Hello.',
                       'output': str(output), 'seed': 7}
            protocol = StringIO()
            with patch.dict('sys.modules', {'torch': torch, 'qwen_tts': SimpleNamespace(Qwen3TTSModel=QwenFixture),
                                           'soundfile': soundfile}), \
                    patch.object(environment, 'system', return_value='Darwin'), \
                    patch('sys.stdin', StringIO(json.dumps(request) + '\n')), redirect_stdout(protocol):
                tts_worker.main('cached-model', 'mps')
            response = json.loads(protocol.getvalue())
            self.assertEqual(response, {'sample_rate': 24000})
            np.testing.assert_array_equal(np.fromfile(output, dtype='<f4'), np.ones(16, dtype=np.float32))
            self.assertEqual(configurations[0]['device_map'], {'': 'mps'})
            self.assertEqual(configurations[0]['dtype'], 'float32')
