from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import sys
import json
import time
import numpy as np


class PromptCacheTests(TestCase):
    def test_alignment_cache_covers_text_language_and_audio_identity(self):
        from videodub.backends import LocalModels
        from videodub.source_words import AlignedWord

        with TemporaryDirectory() as temp:
            root = Path(temp)
            audio, copy = root / 'voice.wav', root / 'copy.wav'
            audio.write_bytes(b'voice')
            copy.write_bytes(audio.read_bytes())
            model = LocalModels(root, device='cpu')
            with patch.object(model, '_align_words', return_value=[AlignedWord('word', 0, 100_000)]) as compute:
                self.assertEqual(model.align(audio, 'word', 'English').end_us, 100_000)
                words = model.align_words(copy, 'word', 'English')
                words.clear()
                self.assertEqual(len(model.align_words(audio, 'word', 'English')), 1)
                self.assertEqual(compute.call_count, 1)
                model.align_words(audio, 'different', 'English')
                model.align_words(audio, 'word', 'Chinese')
                audio.write_bytes(b'changed')
                model.align_words(audio, 'word', 'English')
                self.assertEqual(compute.call_count, 4)

    def test_repeated_voice_scoring_reuses_features_but_detects_changed_audio(self):
        from videodub.backends import LocalModels

        with TemporaryDirectory() as temp:
            root = Path(temp)
            ref, copy, voice = root / 'ref.wav', root / 'copy.wav', root / 'voice.wav'
            ref.write_bytes(b'reference')
            copy.write_bytes(ref.read_bytes())
            voice.write_bytes(b'voice')
            model = LocalModels(root, device='cpu')
            calls = []
            embedder = SimpleNamespace(create_stream=lambda: SimpleNamespace(
                accept_waveform=lambda rate, data: calls.append(data.copy()), input_finished=lambda: None),
                is_ready=lambda stream: True, compute=lambda stream: np.array([1., 2.]))
            model.__dict__['_embedder'] = embedder
            with patch('videodub.prosody.mono_samples', return_value=np.ones(8)):
                self.assertEqual(model.voice_similarity(ref, voice), model.voice_similarity(copy, voice))
                self.assertEqual(len(calls), 2)
                ref.write_bytes(b'changed')
                model.voice_similarity(ref, voice)
                self.assertEqual(len(calls), 3)
            with patch('videodub.backends.pitch_profile', return_value=None) as pitch:
                model.pitch_profile(voice)
                model.pitch_profile(voice)
                self.assertEqual(pitch.call_count, 1)
                voice.write_bytes(b'changed-voice')
                model.pitch_profile(voice)
                self.assertEqual(pitch.call_count, 2)

    def test_reference_prompt_reuse_is_keyed_by_content_and_transcript(self):
        from videodub.tts_worker import VoicePromptCache

        calls = []

        def create_prompt(**kwargs):
            calls.append(kwargs)
            return [{'text': kwargs['ref_text'], 'signal': kwargs['ref_audio'][0].copy()}]

        model = SimpleNamespace(create_voice_clone_prompt=create_prompt)
        soundfile = SimpleNamespace(read=lambda path, **kwargs:
                                    (np.full((8, 1), Path(path).read_bytes()[0], dtype=np.float32), 24000))
        with TemporaryDirectory() as temp, patch.dict('sys.modules', {'soundfile': soundfile}):
            first, same = Path(temp) / 'ref.wav', Path(temp) / 'same.wav'
            first.write_bytes(b'audio-A')
            same.write_bytes(first.read_bytes())
            cache = VoicePromptCache(max_entries=2)
            initial = cache.get(model, first, 'Hello.')
            again = cache.get(model, same, 'Hello.')
            self.assertEqual(len(calls), 1)
            np.testing.assert_array_equal(initial[0]['signal'], again[0]['signal'])
            initial[0]['signal'][0] = -1
            self.assertNotEqual(cache.get(model, first, 'Hello.')[0]['signal'][0], -1)
            first.write_bytes(b'changed-audio')
            cache.get(model, first, 'Hello.')
            cache.get(model, first, 'Different transcript.')
            self.assertEqual(len(calls), 3)
            cache.get(model, same, 'Hello.')
            self.assertEqual(len(calls), 4)


class VoicePoolTests(TestCase):
    def test_interrupt_in_serial_wait_or_prefetch_drain_closes_the_child(self):
        from videodub.tts_process import VoicePool

        def interrupted():
            raise KeyboardInterrupt

        for mode in ('serial','drain'):
            with self.subTest(mode=mode), TemporaryDirectory() as temp:
                pool=VoicePool([[sys.executable,'-u','-c','import sys\nfor line in sys.stdin:pass']])
                future=SimpleNamespace(result=interrupted)
                try:
                    with patch.object(pool.executors[0],'submit',return_value=future):
                        with self.assertRaises(KeyboardInterrupt):
                            if mode=='serial':
                                pool.synthesize('text',Path(temp)/'ref.wav','ref',Path(temp)/'voice',7)
                            else:
                                with pool.prefetch([(lambda client:None,())]):
                                    pass
                    self.assertTrue(pool.closed)
                    self.assertIsNotNone(pool.clients[0].process.poll())
                finally:
                    pool.close(cancel=True)

    def test_two_voice_clients_really_start_independent_requests(self):
        from videodub.tts_process import VoicePool

        script = '''
import sys,json,os,time
from pathlib import Path
root=Path(sys.argv[1])
for line in sys.stdin:
    request=json.loads(line)
    (root/str(os.getpid())).write_text('started')
    deadline=time.monotonic()+5
    while len(list(root.iterdir()))<2 and time.monotonic()<deadline:time.sleep(.01)
    if len(list(root.iterdir()))<2:raise SystemExit('requests did not overlap')
    Path(request['output']).write_text(str(request['seed']))
    print(json.dumps({'sample_rate':24000}),flush=True)
'''
        with TemporaryDirectory() as temp:
            root=Path(temp)
            started=root/'started'
            started.mkdir()
            pool=VoicePool([[sys.executable,'-u','-c',script,str(started)]]*2)
            try:
                def task(client, output, seed):
                    return client.synthesize('text',root/'ref.wav','reference',output,seed)
                jobs=[(task,(root/f'{i}.raw',i)) for i in range(4)]
                with pool.prefetch(jobs) as futures:
                    self.assertEqual([f.result() for f in futures],[24000]*4)
                self.assertEqual([(root/f'{i}.raw').read_text() for i in range(4)],['0','1','2','3'])
                self.assertEqual(len(list(started.iterdir())),2)
            finally:
                pool.close()
            self.assertTrue(all(client.process.poll() is not None for client in pool.clients))

    def test_interrupt_closes_clients_and_cancels_queued_work(self):
        from videodub.tts_process import VoicePool

        script='import sys,time\nfor line in sys.stdin:time.sleep(100)'
        with TemporaryDirectory() as temp:
            root=Path(temp)
            pool=VoicePool([[sys.executable,'-u','-c',script]]*2)
            def task(client, output):
                return client.synthesize('text',root/'ref.wav','ref',output,7)
            with self.assertRaises(KeyboardInterrupt):
                with pool.prefetch([(task,(root/f'{i}.raw',)) for i in range(4)]):
                    raise KeyboardInterrupt
            self.assertTrue(all(client.process.poll() is not None for client in pool.clients))
            pool.close()


class WorkerBudgetTests(TestCase):
    def test_linux_cgroup_limits_and_affinity_constrain_automatic_workers(self):
        from videodub import environment

        with TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'limited').mkdir()
            (root/'memory.max').write_text(str(64<<30))
            (root/'cpu.max').write_text('max 100000')
            (root/'limited/memory.max').write_text(str(8<<30))
            (root/'limited/cpu.max').write_text('200000 100000')
            proc=root/'proc-cgroup'
            proc.write_text('0::/limited\n')
            self.assertEqual(environment.linux_resource_limits(root,proc),(8<<30,2))
        with patch.object(environment.sys,'platform','linux'), patch.object(environment.os,'cpu_count',return_value=16), \
                patch.object(environment,'physical_memory_bytes',return_value=64<<30), \
                patch.object(environment,'linux_resource_limits',return_value=(8<<30,2)):
            self.assertEqual(environment.voice_worker_count('cpu'),1)

    def test_auto_pool_uses_resources_and_keeps_gpu_serial(self):
        from videodub import environment

        with patch.object(environment.os,'cpu_count',return_value=14):
            for memory,want in [(48<<30,2),(16<<30,1),(0,1)]:
                with self.subTest(memory=memory), patch.object(environment,'physical_memory_bytes',return_value=memory):
                    self.assertEqual(environment.voice_worker_count('cpu'),want)
            with patch.object(environment,'physical_memory_bytes',side_effect=AssertionError('GPU must not spawn a CPU pool')):
                self.assertEqual(environment.voice_worker_count('mps'),1)
                self.assertEqual(environment.voice_worker_count('cuda'),1)
        self.assertEqual(environment.voice_worker_count('cpu',1),1)
        with self.assertRaises(ValueError):environment.voice_worker_count('cuda',2)
