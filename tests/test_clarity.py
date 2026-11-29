from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from test_media import ffmpeg, wav
from test_project import LocalModels
from test_synthesis import SynthFixture
from videodub.project import prepare, translate, save_lines, load_lines, read_json
from videodub.synthesis import dub, export


class ClarityTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.job = Path(temp.name) / 'job'
        source = Path(temp.name) / 'source.mp4'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=duration=3:size=160x90:rate=20', '-f', 'lavfi', '-i',
               'sine=frequency=440:sample_rate=48000:duration=3', '-c:v', 'libx264', '-c:a', 'aac', source)
        self.lines = translate(prepare(source, self.job, LocalModels()), LocalModels())
        save_lines(self.job, self.lines)
        dub(self.lines, self.job, SynthFixture())

    def model(self, *, similarity=.85, clean=False):
        expected = self.lines[0].zh_spoken
        class FullText(SynthFixture):
            full_calls = 0
            def synthesize_with_full_text(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                self.full_calls += 1
                wav(output, 28_800, 1024)
            def transcribe(self, audio, language):
                return expected if clean or audio.name.startswith('candidate-') else '完全不同的话。'
            def voice_similarity(self, reference, candidate):
                return similarity if candidate.name.startswith('candidate-') else .85
        return FullText()

    def test_full_text_recovery_is_active_only_after_all_voice_guards_pass(self):
        from videodub.clarity import recover_clarity
        old = read_json(self.job / 'dubs.json')['results'].copy()
        model = self.model()
        changed = recover_clarity(self.job, model, only={self.lines[0].id})
        self.assertEqual(changed, {self.lines[0].id})
        self.assertNotEqual(read_json(self.job / 'dubs.json')['results'][self.lines[0].id], old[self.lines[0].id])
        self.assertTrue((self.job / 'dubs' / old[self.lines[0].id] / 'voice.wav').is_file())
        result = dub(load_lines(self.job), self.job, model)
        self.assertIn('full_text_recovery', result[0].notes)
        export(self.job, model)
        calls = model.full_calls
        self.assertEqual(recover_clarity(self.job, model, only={self.lines[0].id}), set())
        self.assertEqual(model.full_calls, calls)

    def test_voice_regression_retains_the_original_audio_and_checkpoint(self):
        from videodub.clarity import recover_clarity
        old = (self.job / 'dubs.json').read_bytes()
        model = self.model(similarity=.5)
        self.assertEqual(recover_clarity(self.job, model, only={self.lines[0].id}), set())
        self.assertEqual((self.job / 'dubs.json').read_bytes(), old)
        calls = model.full_calls
        recover_clarity(self.job, model, only={self.lines[0].id})
        self.assertEqual(model.full_calls, calls)

    def test_clean_pcm_does_not_trigger_replacement(self):
        from videodub.clarity import recover_clarity
        model = self.model(clean=True)
        self.assertEqual(recover_clarity(self.job, model, only={self.lines[0].id}), set())
        self.assertEqual(model.full_calls, 0)

    def test_runtime_unavailable_is_retried_after_the_runtime_recovers(self):
        from videodub.clarity import recover_clarity
        from videodub.tts_process import VoiceRuntimeError
        base = self.model()
        original = base.synthesize_with_full_text
        base.available = False
        def synthesize(*args, **kwargs):
            if not base.available:
                raise VoiceRuntimeError('temporarily unavailable')
            return original(*args, **kwargs)
        base.synthesize_with_full_text = synthesize
        self.assertEqual(recover_clarity(self.job, base, only={self.lines[0].id}), set())
        base.available = True
        self.assertEqual(recover_clarity(self.job, base, only={self.lines[0].id}), {self.lines[0].id})

    def test_interrupt_before_result_publication_does_not_block_retry(self):
        from videodub import clarity
        line = self.lines[0]
        old = (self.job / 'dubs.json').read_bytes()
        old_key = read_json(self.job / 'dubs.json')['results'][line.id]
        old_pcm = (self.job / 'dubs' / old_key / 'voice.wav').read_bytes()
        writer = clarity.write_json
        def interrupted(path, data):
            if path.name == 'result.json':
                raise KeyboardInterrupt
            return writer(path, data)
        with patch('videodub.clarity.write_json', side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            clarity.recover_clarity(self.job, self.model(), only={line.id})
        self.assertEqual((self.job / 'dubs.json').read_bytes(), old)
        self.assertNotIn('full_text_recovery', dub(load_lines(self.job), self.job, self.model())[0].notes)
        self.assertEqual(clarity.recover_clarity(self.job, self.model(), only={line.id}), {line.id})
        self.assertEqual((self.job / 'dubs' / old_key / 'voice.wav').read_bytes(), old_pcm)

    def test_interrupt_after_complete_candidate_before_checkpoint_can_resume(self):
        from videodub import clarity
        line = self.lines[0]
        old = (self.job / 'dubs.json').read_bytes()
        writer = clarity.write_json
        def interrupted(path, data):
            if path == self.job / 'dubs.json':
                raise KeyboardInterrupt
            return writer(path, data)
        with patch('videodub.clarity.write_json', side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            clarity.recover_clarity(self.job, self.model(), only={line.id})
        self.assertEqual((self.job / 'dubs.json').read_bytes(), old)
        self.assertNotIn('full_text_recovery', dub(load_lines(self.job), self.job, self.model())[0].notes)
        self.assertEqual(clarity.recover_clarity(self.job, self.model(), only={line.id}), {line.id})
        self.assertIn('full_text_recovery', dub(load_lines(self.job), self.job, self.model())[0].notes)

    def test_nonfinite_candidate_features_do_not_abort_or_poison_retry(self):
        from videodub.clarity import recover_clarity
        old = (self.job / 'dubs.json').read_bytes()
        self.assertEqual(recover_clarity(self.job, self.model(similarity=float('nan')), only={self.lines[0].id}), set())
        self.assertEqual((self.job / 'dubs.json').read_bytes(), old)
        self.assertEqual(recover_clarity(self.job, self.model(), only={self.lines[0].id}), {self.lines[0].id})

    def test_legacy_incomplete_attempt_is_preserved_and_can_retry(self):
        from dataclasses import asdict
        from videodub import clarity
        from videodub.project import load_source, write_json
        from videodub.pronunciation import PronunciationLexicon
        from videodub.timing_slack import safe_windows
        line, model = self.lines[0], self.model()
        manifest = load_source(self.job)
        limit = safe_windows(self.lines, manifest['duration_us'])[line.id]
        lexicon = PronunciationLexicon.load(self.job)
        base, result = clarity._pronunciation_cache(self.job, line,
            clarity._line_key(line, manifest, self.job, model.voice_identity), limit, lexicon)
        partial = self.job / 'dubs' / clarity._full_text_key(base)
        partial.mkdir()
        (partial / 'voice.wav').write_bytes(b'interrupted-new-candidate')
        token = clarity._key([clarity.POLICY, model.voice_identity, result.pcm_sha256,
                             result.spoken, result.tts_input, lexicon.fingerprint, asdict(limit)])
        write_json(self.job / 'clarity.json', {'attempts': {line.id: {
            'key': token, 'status': 'retained_existing_attempt'}}})
        self.assertEqual(clarity.recover_clarity(self.job, model, only={line.id}), {line.id})
        quarantined = list((self.job / 'dubs').glob('.clarity-incomplete-*/voice.wav'))
        self.assertEqual([p.read_bytes() for p in quarantined], [b'interrupted-new-candidate'])

    def test_unverified_existing_artifact_does_not_hide_a_runtime_stop(self):
        from videodub import clarity
        from videodub.project import write_json
        from videodub.tts_process import VoiceRuntimeError
        old = (self.job / 'dubs.json').read_bytes()
        writer = clarity.write_json
        def interrupted(path, data):
            if path == self.job / 'dubs.json':
                raise KeyboardInterrupt
            return writer(path, data)
        with patch('videodub.clarity.write_json', side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            clarity.recover_clarity(self.job, self.model(), only={self.lines[0].id})
        path = next(p for p in (self.job / 'dubs').glob('*/result.json')
                    if 'full_text_recovery' in read_json(p)['notes'])
        data = read_json(path)
        data['preview_end_delta_us'] += 1
        write_json(path, data)
        model, calls = self.model(), []
        original = model.synthesize_with_full_text
        def unavailable_on_second(*args, **kwargs):
            calls.append(args[0])
            if len(calls) == 2:
                raise VoiceRuntimeError('temporarily unavailable')
            return original(*args, **kwargs)
        model.synthesize_with_full_text = unavailable_on_second
        self.assertEqual(clarity.recover_clarity(self.job, model), set())
        self.assertEqual(len(calls), 2)
        self.assertEqual((self.job / 'dubs.json').read_bytes(), old)
