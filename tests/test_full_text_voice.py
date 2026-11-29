from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import sys
import wave

import numpy as np

from videodub.backends import LocalModels
from videodub.tts_process import VoiceProcess, VoicePool
from videodub import tts_worker


_PROTOCOL_CHILD = '''
import json, os, pathlib, struct, sys
for line in sys.stdin:
    request = json.loads(line)
    with pathlib.Path(sys.argv[1]).open('a') as log:
        log.write(json.dumps(dict(request, pid=os.getpid())) + '\\n')
    pathlib.Path(request['output']).write_bytes(struct.pack('<256f', *([.25] * 256)))
    print(json.dumps({'sample_rate': 24000}), flush=True)
'''


class FullTextProcessTests(TestCase):
    def test_default_and_explicit_false_keep_the_original_request_protocol(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            log = root / 'requests.jsonl'
            child = VoiceProcess([sys.executable, '-u', '-c', _PROTOCOL_CHILD, str(log)])
            try:
                child.synthesize('中文', root / 'ref.wav', 'English', root / 'a.raw', 7, 91)
                child.synthesize('中文', root / 'ref.wav', 'English', root / 'b.raw', 8, 91,
                                 non_streaming_mode=False)
                requests = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertTrue(all('non_streaming_mode' not in r for r in requests))
                self.assertEqual([r['max_new_tokens'] for r in requests], [91, 91])
            finally:
                child.close()

    def test_true_is_explicit_in_the_worker_request(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            log = root / 'requests.jsonl'
            child = VoiceProcess([sys.executable, '-u', '-c', _PROTOCOL_CHILD, str(log)])
            try:
                child.synthesize('中文', root / 'ref.wav', 'English', root / 'a.raw', 7, 91,
                                 non_streaming_mode=True)
                request = json.loads(log.read_text())
                self.assertIs(request['non_streaming_mode'], True)
                self.assertEqual(request['reference'], str((root / 'ref.wav').resolve()))
                self.assertEqual(request['ref_text'], 'English')
            finally:
                child.close()

    def test_non_bool_modes_are_rejected_before_writing_any_request(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            log = root / 'requests.jsonl'
            child = VoiceProcess([sys.executable, '-u', '-c', _PROTOCOL_CHILD, str(log)])
            try:
                for mode in (0, 1, 'true', None, []):
                    with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'bool'):
                        child.synthesize('中文', root / 'ref.wav', 'English', root / 'a.raw', 7, 91,
                                         non_streaming_mode=mode)
                self.assertFalse(log.exists())
                with self.assertRaises(TypeError):
                    child.synthesize('中文', root / 'ref.wav', 'English', root / 'a.raw', 7, 91, None, True)
            finally:
                child.close()


class FullTextBackendTests(TestCase):
    def test_full_text_uses_the_existing_pool_and_all_children_close(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            log = root / 'requests.jsonl'
            pool = VoicePool([[sys.executable, '-u', '-c', _PROTOCOL_CHILD, str(log)]] * 2)
            models = LocalModels(root, device='cpu')
            models.__dict__['_tts'] = pool
            try:
                self.assertTrue(callable(getattr(models, 'synthesize_with_full_text', None)),
                                'full-text voice backend method is missing')
                models.synthesize('中文', root / 'ref.wav', 'English', root / 'normal.wav', 7, 91)
                models.synthesize_with_full_text('中文', root / 'ref.wav', 'English', root / 'full.wav', 8, 91)
                requests = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertNotIn('non_streaming_mode', requests[0])
                self.assertIs(requests[1]['non_streaming_mode'], True)
                self.assertEqual(requests[0]['pid'], requests[1]['pid'])
                self.assertEqual(requests[0]['reference'], requests[1]['reference'])
                self.assertEqual(requests[0]['ref_text'], requests[1]['ref_text'])
                self.assertIs(models.__dict__['_tts'], pool)
                self.assertEqual(len({c.process.pid for c in pool.clients}), 2)
                with wave.open(str(root / 'full.wav')) as audio:
                    self.assertGreater(audio.getnframes(), 0)
            finally:
                models.close()
            self.assertTrue(pool.closed)
            self.assertTrue(all(c.process.poll() is not None for c in pool.clients))


class FullTextWorkerTests(TestCase):
    def test_true_reaches_generation_while_false_keeps_the_same_cached_prompt(self):
        calls, prompts, loaded = [], [], []
        tokens = np.array([[1, 2150]], dtype=np.int64)
        talker = SimpleNamespace(generate=lambda **kw: SimpleNamespace(sequences=tokens))

        def generate(**kwargs):
            calls.append(kwargs)
            talker.generate(max_new_tokens=kwargs['max_new_tokens'])
            return [np.ones(16, dtype=np.float32)], 24000

        def prompt(**kwargs):
            prompts.append(kwargs)
            return [{'reference': 'same reference and embedding'}]

        model = SimpleNamespace(create_voice_clone_prompt=prompt, generate_voice_clone=generate,
                                model=SimpleNamespace(talker=talker, config=SimpleNamespace(
                                    talker_config=SimpleNamespace(codec_eos_token_id=2150))))
        torch = SimpleNamespace(float32='float32', manual_seed=lambda _: None, inference_mode=nullcontext)
        qwen = SimpleNamespace(Qwen3TTSModel=SimpleNamespace(
            from_pretrained=lambda *a, **kw: loaded.append(True) or model))
        soundfile = SimpleNamespace(read=lambda *a, **kw: (np.ones((16, 1), dtype=np.float32), 24000))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root / 'ref.wav'
            reference.write_bytes(b'fixture')
            requests = []
            for index, mode in enumerate(('absent', False, True)):
                request = dict(text='中文', reference=str(reference), ref_text='English', seed=7,
                               output=str(root / f'{index}.raw'), max_new_tokens=91)
                if mode != 'absent':
                    request['non_streaming_mode'] = mode
                requests.append(request)
            protocol = StringIO()
            with patch.dict('sys.modules', {'torch': torch, 'qwen_tts': qwen, 'soundfile': soundfile}), \
                    patch('sys.stdin', StringIO(''.join(json.dumps(r) + '\n' for r in requests))), redirect_stdout(protocol):
                tts_worker.main('fixture', 'cpu')
            self.assertEqual([json.loads(line) for line in protocol.getvalue().splitlines()],
                             [{'sample_rate': 24000}] * 3)
            self.assertNotIn('non_streaming_mode', calls[0])
            self.assertNotIn('non_streaming_mode', calls[1])
            self.assertIs(calls[2]['non_streaming_mode'], True)
            self.assertEqual([c['language'] for c in calls], ['Chinese'] * 3)
            self.assertEqual(calls[0]['voice_clone_prompt'], calls[2]['voice_clone_prompt'])
            self.assertEqual(len(prompts), 1)
            self.assertEqual(len(loaded), 1)

    def test_invalid_worker_modes_are_rejected_before_model_load_or_generation(self):
        def forbidden_load(*args, **kwargs):
            raise AssertionError('model load attempted')

        torch = SimpleNamespace(float32='float32')
        qwen = SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=forbidden_load))
        for mode in (0, 1, 'true', None, []):
            with self.subTest(mode=mode):
                protocol = StringIO()
                with patch('videodub.tts_worker.VoicePromptCache.get', side_effect=AssertionError('prompt built')), \
                        patch.dict('sys.modules', {'torch': torch, 'qwen_tts': qwen}), \
                        patch('sys.stdin', StringIO(json.dumps({'non_streaming_mode': mode}) + '\n')), \
                        redirect_stdout(protocol):
                    tts_worker.main('fixture-must-not-load', 'cpu')
                self.assertIn('bool', json.loads(protocol.getvalue())['error'])
