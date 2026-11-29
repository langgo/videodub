from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

from test_media import pcm, wav
from test_project import LocalModels
from videodub.project import load_lines, prepare, read_json, save_lines, translate, write_json
from videodub.prosody import PitchProfile
from videodub.synthesis import dub, export
from videodub.timeline import Span


class SynthFixture:
    voice_identity = "test-model-voice"
    durations = {}

    def __init__(self):
        self.clips = []

    def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
        self.clips.append((text, reference.name, ref_text))
        wav(output, self.durations.get(text, 28_800), 1024)

    def rewrite_for_window(self, line, target_units, *, direction, attempt):
        return "比较。"

    def align(self, audio, text, language):
        samples = pcm(audio)
        audible = [i for i, sample in enumerate(samples) if abs(sample) > 100]
        if not audible:
            raise ValueError("silence")
        return Span(round(audible[0] / 0.048), round((audible[-1] + 1) / 0.048))

    def transcribe(self, audio, language):
        return "我们比较这些分布。"

    def pitch_profile(self, audio):
        return PitchProfile((130.0, 150.0, 180.0), (-2.0, -1.0, 0.0, 1.0, 2.0))

    def voice_similarity(self, ref_audio, candidate):
        return 0.85


class DubbingTests(TestCase):
    def test_new_draft_policy_recovers_original_text_and_keeps_old_expansion_audio(self):
        import videodub.synthesis as synthesis
        from videodub.backends import LocalModels as ProductionModels
        from videodub.project import digest
        original = self.lines[0].zh_spoken
        expanded = original + '因此可以确保每次结果准确。'
        class ExpandedThenGuarded(SynthFixture):
            guarded = False
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 9_600 if text == original else 28_800, 1024)
            def synthesize_with_full_text(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 1024)
            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                if not self.guarded:
                    return expanded if direction == 'expand' else line.zh_spoken
                return ProductionModels(Path('unused'), device='cpu').rewrite_for_window(
                    line, target_units, direction=direction, attempt=attempt)
        model = ExpandedThenGuarded()
        real_key = synthesis._line_key
        def previous_policy(line, manifest, job, backend, *, version=5):
            return real_key(line, manifest, job, backend, version=version)
        with patch.object(synthesis, '_line_key', previous_policy):
            prior, = dub(self.lines[:1], self.job, model, strict=True)
        self.assertEqual(prior.spoken, expanded)
        old_hash = digest(self.job / prior.pcm)
        model.guarded = True
        with patch('videodub.backends.LocalModels._decode_dubbing_draft', return_value=expanded):
            result, = dub(self.lines[:1], self.job, model, strict=True)
        self.assertEqual(result.spoken, original)
        self.assertIn('full_text_recovery', result.notes)
        self.assertNotEqual(result.key, prior.key)
        self.assertEqual(digest(self.job / prior.pcm), old_hash)

    def test_switching_tempo_back_after_strict_cache_success_preserves_old_voice(self):
        from videodub.project import digest
        line = self.lines[0]
        neighbour = replace(self.lines[1], source_span=Span(600_000, 1_200_000))
        save_lines(self.job, [line, neighbour])
        class MutableSpeed(SynthFixture):
            durations = {line.zh_spoken: 36_000}
            def rewrite_for_window(self, draft, target_units, **kwargs):
                return draft.zh_spoken
        model = MutableSpeed()
        old = dub([line, neighbour], self.job, model, max_tempo=1.15)[0]
        self.assertIn('best_effort', old.notes)
        faster = dub([line, neighbour], self.job, model, max_tempo=1.5)[0]
        self.assertNotIn('best_effort', faster.notes)
        path = self.job / faster.pcm
        before = digest(path)
        model.durations = {}
        fixed = dub([line, neighbour], self.job, model, strict=True, max_tempo=1.15)[0]
        self.assertEqual(fixed.tempo, 1.0)
        self.assertNotEqual(fixed.key, faster.key)
        self.assertEqual(digest(path), before)
        self.assertEqual(dub([line, neighbour], self.job, model, max_tempo=1.15)[0], fixed)
        export(self.job, model)

    def test_acceleration_limit_can_recover_a_previous_failure_but_never_exceed_one_point_five(self):
        from videodub.synthesis import DubbingError
        line = self.lines[0]
        neighbour = replace(self.lines[1], source_span=Span(600_000, 1_200_000))
        class Faster(SynthFixture):
            durations = {line.zh_spoken: 36_000}
            def rewrite_for_window(self, draft, target_units, **kwargs):
                return draft.zh_spoken
        model = Faster()
        with self.assertRaises(DubbingError):
            dub([line, neighbour], self.job, model, only={line.id}, strict=True, max_tempo=1.15)
        result, = dub([line, neighbour], self.job, model, only={line.id}, strict=True, max_tempo=1.5)
        self.assertTrue(1.15 < result.tempo <= 1.5)
        self.assertNotIn('best_effort', result.notes)
        with self.assertRaises(DubbingError):
            dub([line, neighbour], self.job, model, only={line.id}, strict=True, max_tempo=1.15)

    def test_fit_always_rejects_acceleration_above_one_point_five(self):
        from videodub.synthesis import _fit
        raw = wav(self.job / 'too-fast.wav', 52_800, 1024)
        with self.assertRaises(ValueError):
            _fit(raw, Span(0, 1_100_000), 600_000, self.job / 'too-fast-fitted.wav', max_tempo=1.5)

    def test_pause_candidate_can_lengthen_before_the_new_audio_budget_is_applied(self):
        from types import SimpleNamespace
        line = replace(self.lines[0], source_span=Span(0, 2_000_000))
        neighbour = replace(self.lines[1], source_span=Span(2_000_000, 2_800_000))
        punctuated = '我们，比较这些分布。'
        class NaturalPause(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 76_800 if text == punctuated else 48_000, 1024)
                if text == punctuated:
                    with wave.open(str(output)) as sound:
                        params, data = sound.getparams(), bytearray(sound.readframes(sound.getnframes()))
                    data[36_000 * 4:40_800 * 4] = bytes(4_800 * 4)
                    with wave.open(str(output), 'wb') as sound:
                        sound.setparams(params)
                        sound.writeframes(data)
            def rewrite_for_window(self, draft, target_units, **kwargs):
                return draft.zh_spoken
            def punctuate_for_speech(self, text):
                return punctuated
            def align_words(self, audio, text, language):
                return [SimpleNamespace(text='我们', start_us=0, end_us=750_000),
                        SimpleNamespace(text='比较这些分布', start_us=850_000, end_us=1_600_000)]
        result, = dub([line, neighbour], self.job, NaturalPause(), only={line.id}, strict=True)
        self.assertIn('punctuation_recovery', result.notes)
        self.assertNotIn('best_effort', result.notes)
        self.assertLessEqual(result.pauses['total_us'], 400_000)
        self.assertTrue(.90 <= result.tempo <= 1.15)

    def test_punctuation_recovery_uses_existing_pause_fitting_without_changing_words(self):
        from types import SimpleNamespace
        line = replace(self.lines[0], source_span=Span(0, 2_000_000))
        neighbour = replace(self.lines[1], source_span=Span(2_000_000, 2_800_000))
        spoken = line.zh_spoken
        punctuated = '我们，比较这些分布。'
        save_lines(self.job, [line, neighbour])
        class Clauses(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                self.clips.append(text)
                wav(output, 76_800 if text == punctuated else 72_000, 1024)
                if text == punctuated:
                    with wave.open(str(output)) as sound:
                        params, content = sound.getparams(), bytearray(sound.readframes(sound.getnframes()))
                    content[36_000 * 4:40_800 * 4] = bytes(4_800 * 4)
                    with wave.open(str(output), 'wb') as sound:
                        sound.setparams(params)
                        sound.writeframes(content)
            def rewrite_for_window(self, draft, target_units, **kwargs):
                return draft.zh_spoken
            def punctuate_for_speech(self, text):
                return punctuated
            def align_words(self, audio, text, language):
                return [SimpleNamespace(text='我们', start_us=0, end_us=750_000),
                        SimpleNamespace(text='比较这些分布', start_us=850_000, end_us=1_600_000)]
        result, = dub([line, neighbour], self.job, Clauses(), only={line.id}, strict=True)
        self.assertEqual(result.spoken, punctuated)
        self.assertIn('pause_filled', result.notes)
        self.assertIn('punctuation_recovery', result.notes)
        self.assertNotIn('best_effort', result.notes)
        self.assertTrue(.90 <= result.tempo <= 1.15)
        self.assertLessEqual(max(abs(result.preview_start_delta_us), abs(result.preview_end_delta_us)), 100_000)

    def test_punctuation_recovery_rechecks_the_actual_pause_budget(self):
        from types import SimpleNamespace
        from videodub.synthesis import DubbingError
        line = replace(self.lines[0], source_span=Span(0, 2_000_000))
        neighbour = replace(self.lines[1], source_span=Span(2_000_000, 2_800_000))
        punctuated = '我们，比较这些，分布。'
        class NewVoiceTooShort(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 48_000 if text == punctuated else 72_000, 1024)
                if text == punctuated:
                    with wave.open(str(output)) as sound:
                        params, content = sound.getparams(), bytearray(sound.readframes(sound.getnframes()))
                    content[11_520 * 4:15_360 * 4] = bytes(3_840 * 4)
                    content[32_640 * 4:36_480 * 4] = bytes(3_840 * 4)
                    with wave.open(str(output), 'wb') as sound:
                        sound.setparams(params)
                        sound.writeframes(content)
            def rewrite_for_window(self, draft, target_units, **kwargs):
                return draft.zh_spoken
            def punctuate_for_speech(self, text):
                return punctuated
            def align_words(self, audio, text, language):
                return [SimpleNamespace(text='我们', start_us=0, end_us=240_000),
                        SimpleNamespace(text='比较这些', start_us=320_000, end_us=680_000),
                        SimpleNamespace(text='分布', start_us=760_000, end_us=1_000_000)]
        with self.assertRaises(DubbingError):
            dub([line, neighbour], self.job, NewVoiceTooShort(), only={line.id}, strict=True)

    def test_punctuation_recovery_rejects_extra_words_before_synthesis(self):
        from videodub.synthesis import DubbingError
        line = replace(self.lines[0], source_span=Span(0, 2_000_000))
        neighbour = replace(self.lines[1], source_span=Span(2_000_000, 2_800_000))
        changed = '我们，必须比较这些分布。'
        class WrongPunctuation(SynthFixture):
            durations = {line.zh_spoken: 72_000}
            def rewrite_for_window(self, draft, target_units, **kwargs):
                return draft.zh_spoken
            def punctuate_for_speech(self, text):
                return changed
        model = WrongPunctuation()
        with self.assertRaises(DubbingError):
            dub([line, neighbour], self.job, model, only={line.id}, strict=True)
        self.assertNotIn(changed, [item[0] for item in model.clips])

    def test_punctuation_recovery_cannot_split_a_pronunciation_override(self):
        from videodub.synthesis import DubbingError
        line = replace(self.lines[0], source_span=Span(0, 2_000_000), zh='我们要去重再比较。', zh_spoken='我们要去重再比较。')
        neighbour = replace(self.lines[1], source_span=Span(2_000_000, 2_800_000))
        changed = '我们要去，重再比较。'
        write_json(self.job / 'pronunciations.json', {'去重': '去虫'})
        class BrokenWord(SynthFixture):
            durations = {'我们要去虫再比较。': 72_000}
            def rewrite_for_window(self, draft, target_units, **kwargs):
                return draft.zh_spoken
            def punctuate_for_speech(self, text):
                return changed
        model = BrokenWord()
        with self.assertRaises(DubbingError):
            dub([line, neighbour], self.job, model, only={line.id}, strict=True)
        self.assertNotIn(changed, [item[0] for item in model.clips])

    def test_punctuation_recovery_cannot_split_a_required_term(self):
        from videodub.synthesis import _render_line
        from videodub.project import load_source
        from videodub.pronunciation import PronunciationLexicon
        line = replace(self.lines[0], source_span=Span(0, 2_000_000), zh='概率分布完全相同。', zh_spoken='概率分布完全相同。')
        changed = '概率，分布完全相同。'
        class BrokenTerm(SynthFixture):
            durations = {line.zh_spoken: 72_000}
            def rewrite_for_window(self, draft, target_units, **kwargs):
                return draft.zh_spoken
            def punctuate_for_speech(self, text):
                return changed
        model = BrokenTerm()
        (self.job / 'dubs').mkdir(exist_ok=True)
        with self.assertRaises(ValueError):
            _render_line(line, load_source(self.job), self.job, model, 'term-pause-test', line.source_span,
                         PronunciationLexicon.load(self.job), required_terms=('概率分布',), strict=True)
        self.assertNotIn(changed, [item[0] for item in model.clips])

    def test_rewrite_bracket_uses_the_closer_long_draft_when_target_is_near_it(self):
        from videodub.synthesis import _rewrite_budget
        short, long = '甲' * 30, '乙' * 80
        self.assertEqual(_rewrite_budget([(short, .50), (long, 1.25)], 0), (long, 63, 'shorten'))

    def test_bidirectional_rewrite_recovers_an_expansion_overshoot_in_one_dub(self):
        short, long, fitted = '甲' * 30 + '。', '乙' * 80 + '。', '丙' * 63 + '。'
        blocked = replace(self.lines[0], zh=short, zh_spoken=short)
        neighbour = replace(self.lines[1], source_span=Span(600_000, 1_200_000))
        save_lines(self.job, [blocked, neighbour])
        class Overshoot(SynthFixture):
            durations = {short: 14_400, long: 36_000}
            directions = []
            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                self.directions.append(direction)
                return fitted if direction == 'shorten' and line.zh_spoken == long else long
        model = Overshoot()
        result, = dub([blocked, neighbour], self.job, model, only={blocked.id}, strict=True)
        self.assertIn('shorten', model.directions)
        self.assertEqual(result.spoken, fitted)
        self.assertNotIn('best_effort', result.notes)

    def test_full_text_generation_recovers_failed_candidates_inside_dub(self):
        class FullTextOnly(SynthFixture):
            full_calls = 0
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 0)
            def synthesize_with_full_text(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                self.full_calls += 1
                wav(output, 28_800, 1024)

        model = FullTextOnly()
        result, = dub(self.lines[:1], self.job, model, strict=True)
        self.assertIn('full_text_recovery', result.notes)
        self.assertNotIn('best_effort', result.notes)
        self.assertEqual(result.spoken, self.lines[0].zh_spoken)
        self.assertTrue(.90 <= result.tempo <= 1.15)
        self.assertLessEqual(max(abs(result.preview_start_delta_us), abs(result.preview_end_delta_us)), 100_000)
        self.assertFalse(read_json(self.job / 'dubs.json')['issues'])
        calls = model.full_calls
        self.assertEqual(dub(self.lines[:1], self.job, model, strict=True), [result])
        self.assertEqual(model.full_calls, calls)

    def test_full_text_failure_recovery_does_not_bypass_timing_limits(self):
        from videodub.synthesis import DubbingError
        class StillTooLong(SynthFixture):
            full_calls = 0
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 0)
            def synthesize_with_full_text(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                self.full_calls += 1
                wav(output, 144_000, 1024)
        model = StillTooLong()
        with self.assertRaises(DubbingError):
            dub(self.lines[:1], self.job, model, strict=True)
        self.assertGreater(model.full_calls, 0)
        self.assertLessEqual(model.full_calls, 4)
        self.assertFalse(read_json(self.job / 'dubs.json')['results'])

    def test_full_text_failure_runtime_remains_pending(self):
        from videodub.tts_process import VoiceRuntimeError
        class RuntimeUnavailable(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 0)
            def synthesize_with_full_text(self, *args, **kwargs):
                raise VoiceRuntimeError('temporarily unavailable')
        with self.assertRaises(VoiceRuntimeError):
            dub(self.lines[:1], self.job, RuntimeUnavailable())
        state = read_json(self.job / 'dubs.json')
        self.assertFalse(state['issues'])
        self.assertEqual(state['pending'], [self.lines[0].id])

    def test_full_text_failure_recovery_can_resume_after_publication_before_checkpoint(self):
        from videodub import synthesis
        class FullTextOnly(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 0)
            def synthesize_with_full_text(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 1024)
        writer = synthesis.write_json
        def interrupted(path, data):
            if path == self.job / 'dubs.json' and data.get('results'):
                raise KeyboardInterrupt
            return writer(path, data)
        with patch('videodub.synthesis.write_json', side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            dub(self.lines[:1], self.job, FullTextOnly(), strict=True)
        result, = dub(self.lines[:1], self.job, FullTextOnly(), strict=True)
        self.assertIn('full_text_recovery', result.notes)
        self.assertFalse(read_json(self.job / 'dubs.json')['issues'])

    def test_full_text_failure_recovery_preserves_a_corrupt_inactive_attempt(self):
        from videodub import synthesis
        class FullTextOnly(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 0)
            def synthesize_with_full_text(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 1024)
        writer = synthesis.write_json
        def interrupted(path, data):
            if path == self.job / 'dubs.json' and data.get('results'):
                key = data['results'][self.lines[0].id]
                (self.job / 'dubs' / key / 'voice.wav').write_bytes(b'incomplete-prior-wave')
                raise KeyboardInterrupt
            return writer(path, data)
        with patch('videodub.synthesis.write_json', side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            dub(self.lines[:1], self.job, FullTextOnly(), strict=True)
        result, = dub(self.lines[:1], self.job, FullTextOnly(), strict=True)
        self.assertIn('full_text_recovery', result.notes)
        preserved = list((self.job / 'dubs').glob('.full-text-prior-*/voice.wav'))
        self.assertEqual([p.read_bytes() for p in preserved], [b'incomplete-prior-wave'])

    def test_full_text_failure_recovery_rejects_wrong_spoken_content(self):
        from videodub.synthesis import DubbingError
        class WrongWords(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 0)
            def synthesize_with_full_text(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 1024)
            def transcribe(self, audio, language):
                return '说了完全不同的内容。'
        with self.assertRaises(DubbingError):
            dub(self.lines[:1], self.job, WrongWords(), strict=True)
        self.assertFalse(read_json(self.job / 'dubs.json')['results'])

    def test_full_text_failure_recovery_cannot_change_one_decimal_digit_inside_prose(self):
        from videodub.synthesis import DubbingError
        line = replace(self.lines[0], en='The experimental result is 1.956; we will continue comparing the distributions.',
                       zh='实验结果是1.956，下面继续比较分布。', zh_spoken='实验结果是一点九五六，下面继续比较分布。')
        save_lines(self.job, [line])
        class WrongDecimal(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 0)
            def synthesize_with_full_text(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 1024)
            def transcribe(self, audio, language):
                return '实验结果是一点九五七，下面继续比较分布。'
        with self.assertRaises(DubbingError):
            dub([line], self.job, WrongDecimal(), strict=True)
        self.assertFalse(read_json(self.job / 'dubs.json')['results'])

    def test_readback_equivalence_keeps_number_values_strict(self):
        from videodub.synthesis import _error_rate
        self.assertEqual(_error_rate('是点二，点二，点一。', '是点二点二点一。'), 0)
        self.assertGreater(_error_rate('结果是1.956。', '结果是1956。'), .18)

    def test_pronunciation_hint_does_not_override_a_confirmed_numeric_change(self):
        from videodub.readback_text import compare_readback_variants
        result = compare_readback_variants('1.956。', '1956。', '1956。')
        self.assertTrue(result.numeric_mismatch)
        self.assertGreater(result.error_rate, .18)

    def test_readback_uses_the_full_real_gap_when_midpoint_clipping_rejects_a_quantized_end(self):
        from types import SimpleNamespace
        from videodub.media import AudioPlacement, render_audio
        from videodub.synthesis import _observe
        from videodub.timeline import Cue

        cues = [Cue('prev', Span(0, 499_917), '前一句。', 's'),
                Cue('middle', Span(500_000, 1_920_854), '数字。', 's'),
                Cue('next', Span(1_940_000, 2_940_000), '后一句。', 's')]
        lengths = [23_996, 68_201, 48_000]
        placements = [AudioPlacement(cue, wav(self.job / f'{cue.id}.wav', frames, 1024))
                      for cue, frames in zip(cues, lengths)]
        track = self.job / 'track.wav'
        render_audio(placements, duration_us=3_000_000, background=wav(self.job / 'bed.wav', 144_000, 0), dest=track)
        results = [SimpleNamespace(id=cue.id, text=cue.text, spoken=cue.text, tts_input=None) for cue in cues]

        class Quantized(SynthFixture):
            def align(self, audio, text, language):
                self.last_text = text
                if text == '数字。':
                    return Span(0, 1_440_000)
                span = super().align(audio, text, language)
                return Span(0, span.end_us) if text == '后一句。' else span
            def transcribe(self, audio, language):
                return self.last_text

        measured, issues = _observe(track, placements, results, 3_000_000, Quantized(), self.job)
        self.assertEqual([cue.id for cue in measured], ['prev', 'middle', 'next'])
        middle = measured[1]
        self.assertLessEqual(abs(middle.span.end_us - 1_940_000), 100_000)
        self.assertLessEqual(middle.span.end_us, cues[2].span.start_us)
        self.assertLessEqual(middle.span.end_us, measured[2].span.start_us)
        self.assertFalse(any(item['kind'] == 'readback_window_unresolved' for item in issues))
        self.assertTrue(any(item['kind'] == 'readback_silence_boundary_reconciled' for item in issues))

    def test_readback_reconciliation_does_not_hide_overlap_outside_a_real_pcm_transition(self):
        from videodub.media import AudioPlacement
        from videodub.synthesis import _reconcile_readback_gaps
        from videodub.timeline import Cue

        planned = [AudioPlacement(Cue('a', Span(0, 600_000), '前句。', 's'), self.job / 'a.wav'),
                   AudioPlacement(Cue('b', Span(700_000, 1_000_000), '后句。', 's'), self.job / 'b.wav')]
        measured = [Cue('a', Span(0, 880_000), '前句。', 's'), Cue('b', Span(840_000, 1_000_000), '后句。', 's')]
        actual, issues = _reconcile_readback_gaps(measured, planned)
        self.assertEqual(actual, measured)
        self.assertEqual(issues, [])

    def test_old_numeric_list_audio_missing_a_repeated_value_is_not_reused(self):
        line = replace(self.lines[0], en='two, point two, point one.', zh='0.2、0.2、0.1。', zh_spoken='零点二，零点二，零点一。')
        save_lines(self.job, [line])
        model = SynthFixture()
        old, = dub([line], self.job, model)
        path = self.job / 'dubs' / old.key / 'result.json'
        data = read_json(path)
        data['spoken'] = '零点二，零点一。'
        write_json(path, data)
        model.clips.clear()
        result, = dub([line], self.job, model)
        self.assertEqual(result.spoken, '零点二，零点二，零点一。')
        self.assertTrue(model.clips)
        self.assertNotEqual(result.key, old.key)

    def test_numeric_list_reading_cannot_drop_a_value_completed_from_the_previous_cue(self):
        line = replace(self.lines[0], en='two, point two, point one.', zh='0.2、0.2、0.1。', zh_spoken='零点二，零点一。')
        save_lines(self.job, [line])
        with self.assertRaisesRegex(ValueError, 'numeric list pronunciation'):
            dub([line], self.job, SynthFixture(), strict=True)

    def test_numeric_list_can_drop_spoken_leading_zeros_without_changing_values(self):
        line = replace(self.lines[0], en='point two, point two, point one.', zh='0.2、0.2、0.1。', zh_spoken='零点二，零点二，零点一。')
        save_lines(self.job, [line])
        class CompactList(SynthFixture):
            durations = {line.zh_spoken: 43_200}
            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken

        result, = dub([line], self.job, CompactList(), strict=True)
        self.assertEqual(result.text, '0.2、0.2、0.1。')
        self.assertEqual(result.spoken, '点二，点二，点一。')
        self.assertLessEqual(result.tempo, 1.15)

    def test_number_only_translation_is_spoken_in_mandarin_when_source_is_a_numeric_list(self):
        line = replace(self.lines[0], en='two, point two, point one.', zh='0.2、0.2、0.1。', zh_spoken='0.2、0.2、0.1。')
        save_lines(self.job, [line])
        result, = dub([line], self.job, SynthFixture(), strict=True)
        self.assertEqual(result.text, '0.2、0.2、0.1。')
        self.assertEqual(result.spoken, '零点二，零点二，零点一。')

    def test_alignment_outlier_can_be_retained_only_with_an_explicit_global_budget(self):
        from videodub.synthesis import _render_line, _CandidateFitError
        from videodub.pronunciation import PronunciationLexicon
        from videodub.project import load_source

        line = replace(self.lines[0], source_span=Span(0, 600_000))
        save_lines(self.job, [line])
        (self.job / 'dubs').mkdir(exist_ok=True)
        class Outlier(SynthFixture):
            def align(self, audio, text, language):
                span = super().align(audio, text, language)
                return Span(span.start_us + 120_000, span.end_us) if audio.name == 'preview-observation.wav' else span

        manifest = load_source(self.job)
        lexicon = PronunciationLexicon.load(self.job)
        result = _render_line(line, manifest, self.job, Outlier(), 'outlier', line.source_span, lexicon,
                              allow_alignment_outlier=True)
        self.assertIn('alignment_outlier', result.notes)
        self.assertNotIn('best_effort', result.notes)
        self.assertLessEqual(result.tempo, 1.15)
        self.assertEqual(result.preview_start_delta_us, 120_000)
        with self.assertRaises(_CandidateFitError):
            _render_line(line, manifest, self.job, Outlier(), 'strict', line.source_span, lexicon,
                         strict=True, allow_alignment_outlier=True)

    def test_new_recovery_policy_retries_old_best_effort_once_without_a_cli_flag(self):
        class Recoverable(SynthFixture):
            durations = {self.lines[0].zh_spoken: 14_400}
            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken

        model = Recoverable()
        old, = dub(self.lines[:1], self.job, model)
        checkpoint = read_json(self.job / 'dubs.json')
        checkpoint.pop('quality_recovery_keys', None)
        write_json(self.job / 'dubs.json', checkpoint)
        model.durations = {}
        improved, = dub(self.lines[:1], self.job, model)
        self.assertNotIn('best_effort', improved.notes)
        self.assertTrue((self.job / old.pcm).is_file())
        self.assertEqual(dub(self.lines[:1], self.job, model), [improved])

    def test_failed_numeric_translation_recovers_from_source_audio_without_manual_drafts(self):
        line = replace(self.lines[0], en='We have point point four plus point two.', zh='第四点。', zh_spoken='第四点。')
        save_lines(self.job, [line])

        class AudioRepair(SynthFixture):
            def retranslate_for_window(self, line, target_units, **kwargs):
                raise ValueError('ambiguous decimal in source transcription')

            def retranslate_audio_for_window(self, line, audio, target_units, **kwargs):
                if not audio.is_file() or not pcm(audio):
                    raise AssertionError('needs the original source speech')
                return '我们得到0.2。'

        result, = dub([line], self.job, AudioRepair(), strict=True)
        self.assertIn('source_audio_retranslation', result.notes)
        self.assertEqual(result.text, '我们得到0.2。')

    def test_mixed_boundary_recovery_uses_free_gap_without_changing_tempo(self):
        # A full PCM window leaves no internal shift room, but the following
        # inter-cue gap can safely absorb a small late placement.
        line = replace(self.lines[0], source_span=Span(400_000, 1_000_000))
        save_lines(self.job, [line])

        class Shiftable(SynthFixture):
            def align(self, audio, text, language):
                span = super().align(audio, text, language)
                if audio.name == 'preview-observation.wav':
                    return Span(span.start_us + 110_000, span.end_us - 10_000)
                return span

        result, = dub([line], self.job, Shiftable(), strict=True)
        self.assertNotIn('best_effort', result.notes)
        self.assertIn('timing_slack', result.notes)
        self.assertLessEqual(max(abs(result.preview_start_delta_us), abs(result.preview_end_delta_us)), 100_000)
        self.assertLess(result.placement_window.start_us, line.source_span.start_us)
        self.assertGreaterEqual(result.placement_window.start_us, 300_000)

    def test_retry_subset_keeps_unselected_best_effort_results(self):
        from shutil import copytree

        class Short(SynthFixture):
            durations = {self.lines[0].zh_spoken: 14_400}

            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken

        model = Short()
        old = dub(self.lines, self.job, model)
        model.durations = {}
        for name, options in [('only', {'only': {self.lines[0].id}}), ('batch', {'batch_size': 1})]:
            with self.subTest(name=name):
                job = self.job.parent / name
                copytree(self.job, job)
                results = dub(self.lines, job, model, retry_failed=True, **options)
                self.assertEqual(len(results), 2)
                self.assertNotIn('best_effort', results[0].notes)
                self.assertEqual(results[1], old[1])

    def test_paced_readback_accepts_the_original_spelling_of_a_pronunciation_hint(self):
        line = replace(self.lines[0], en='Deduplicate.', zh='需要去重。', zh_spoken='需要去重。')
        save_lines(self.job, [line])
        write_json(self.job / 'pronunciations.json', {'去重': '去虫'})

        class Pronounced(SynthFixture):
            durations = {'需要去虫。': 14_400}

            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken

            def synthesize_with_timing_reference(self, text, reference, ref_text, output, seed, max_new_tokens,
                                                 *, timing_reference):
                wav(output, 28_800, 1024)

            def transcribe(self, audio, language):
                return line.zh_spoken

        result, = dub([line], self.job, Pronounced(), strict=True)
        self.assertIn('reference_tempo', result.notes)
        self.assertEqual(result.spoken, line.zh_spoken)
        self.assertEqual(result.tts_input, '需要去虫。')

    def test_reference_pacing_uses_the_closest_measured_draft(self):
        shortened = '我们比较分布。'

        class Closest(SynthFixture):
            durations = {self.lines[0].zh_spoken: 57_600, shortened: 43_200}

            def rewrite_for_window(self, line, target_units, **kwargs):
                return shortened

            def synthesize_with_timing_reference(self, text, reference, ref_text, output, seed, max_new_tokens,
                                                 *, timing_reference):
                if text != shortened:
                    raise AssertionError('pace the closest measured variant, not the overlong original')
                wav(output, 28_800, 1024)

            def transcribe(self, audio, language):
                return shortened

        result, = dub(self.lines[:1], self.job, Closest(), strict=True)
        self.assertEqual(result.spoken, shortened)
        self.assertIn('reference_tempo', result.notes)
        self.assertIn('duration_rewrite', result.notes)

    def test_letter_connector_can_be_shortened_without_changing_labels(self):
        line = replace(self.lines[0], en='E, and then E.', zh='E，然后是 E。', zh_spoken='E，然后是 E。')
        save_lines(self.job, [line])

        class Labels(SynthFixture):
            durations = {line.zh_spoken: 43_200}

        result, = dub([line], self.job, Labels(), strict=True)
        self.assertEqual(result.text, line.zh)
        self.assertEqual(result.spoken, 'E，然后 E。')
        self.assertTrue(.90 <= result.tempo <= 1.15)

    def test_readback_compares_equivalent_decimal_spellings_without_hiding_sign_or_digit_changes(self):
        from videodub.synthesis import _error_rate

        self.assertEqual(_error_rate('数值是负一点九五六。', '数值是-1.956。'), 0)
        self.assertGreater(_error_rate('负一点九五六。', '1.956。'), .18)
        self.assertGreater(_error_rate('一点九五六。', '1.955。'), .18)
        self.assertGreater(_error_rate('一一对应。', '11对应。'), .18)
        self.assertGreater(_error_rate('一点一点来。', '1.1点来。'), .18)

    def test_retry_failed_improves_a_cached_best_effort_and_keeps_its_old_audio(self):
        class Recoverable(SynthFixture):
            durations = {self.lines[0].zh_spoken: 14_400}

            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken

        model = Recoverable()
        old, = dub(self.lines[:1], self.job, model)
        self.assertIn('best_effort', old.notes)
        model.durations = {}
        improved, = dub(self.lines[:1], self.job, model, retry_failed=True)
        self.assertNotIn('best_effort', improved.notes)
        self.assertNotEqual(improved.key, old.key)
        self.assertTrue((self.job / old.pcm).exists())
        self.assertEqual(dub(self.lines[:1], self.job, model), [improved])

    def test_fast_reference_recovers_long_speech_without_widening_tempo_limits(self):
        class Faster(SynthFixture):
            durations = {self.lines[0].zh_spoken: 43_200}
            paced = []

            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken

            def synthesize_with_timing_reference(self, text, reference, ref_text, output, seed, max_new_tokens,
                                                 *, timing_reference):
                self.paced.append(timing_reference)
                wav(output, 28_800, 1024)

        model = Faster()
        result, = dub([self.lines[0]], self.job, model, strict=True)
        self.assertEqual(result.spoken, self.lines[0].zh_spoken)
        self.assertIn('reference_tempo', result.notes)
        self.assertTrue(.90 <= result.tempo <= 1.15)
        self.assertGreater(result.reference_tempo, 1.0)
        self.assertEqual(len(model.paced), 2)

    def test_short_numeric_cue_uses_an_exact_literal_with_a_neutral_prefix(self):
        line = replace(self.lines[0], en='one point nine five six.', zh='1.956。', zh_spoken='一点九五六。')
        save_lines(self.job, [line])

        class Numeric(SynthFixture):
            durations = {line.zh_spoken: 14_400}

            def rewrite_for_window(self, *args, **kwargs):
                raise AssertionError('literal numbers must not be rewritten by a language model')

        result, = dub([line], self.job, Numeric(), strict=True)
        self.assertEqual(result.text, line.zh)
        self.assertIn('一点九五六', result.spoken)
        self.assertNotEqual(result.spoken, line.zh_spoken)
        self.assertTrue(.90 <= result.tempo <= 1.15)

    def test_duration_rewrite_cannot_change_a_spoken_integer(self):
        from videodub.synthesis import DubbingError

        original = '七十一。'
        line = replace(self.lines[0], en='seventy one.', zh=original, zh_spoken=original)
        save_lines(self.job, [line])

        class ChangedNumber(SynthFixture):
            durations = {original: 48_000}

            def rewrite_for_window(self, line, target_units, **kwargs):
                return '十二。'

        model = ChangedNumber()
        with self.assertRaises(DubbingError):
            dub([line], self.job, model, strict=True)
        self.assertNotIn('十二。', [text for text, _, _ in model.clips])

    def test_cached_numeric_rewrite_is_checked_against_source(self):
        from dataclasses import asdict

        line = replace(self.lines[0], en='seventy one.', zh='71。', zh_spoken='七十一。')
        save_lines(self.job, [line])
        model = SynthFixture()
        old, = dub([line], self.job, model)
        write_json(self.job / 'dubs' / old.key / 'result.json', asdict(replace(old, text='12。', spoken='十二。')))
        corrected, = dub([line], self.job, model)
        self.assertEqual((corrected.text, corrected.spoken), ('71。', '七十一。'))
        self.assertNotEqual(corrected.key, old.key)
        self.assertEqual(dub([line], self.job, model), [corrected])

    def test_legacy_misread_digit_sequence_is_repaired_from_source(self):
        line = replace(self.lines[0], en='one nine five six.', zh='21。', zh_spoken='二十一。')
        save_lines(self.job, [line])
        result, = dub([line], self.job, SynthFixture())
        self.assertEqual((result.text, result.spoken), ('1956。', '一九五六。'))

    def test_strict_mode_rechecks_a_cached_best_effort_instead_of_accepting_it(self):
        from videodub.synthesis import DubbingError

        line = replace(self.lines[0], zh='比较这些分布。', zh_spoken='比较这些分布。')
        save_lines(self.job, [line])

        class Short(SynthFixture):
            durations = {line.zh_spoken: 14_400}

            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken

        model = Short()
        previous, = dub([line], self.job, model)
        self.assertIn('best_effort', previous.notes)
        with self.assertRaises(DubbingError):
            dub([line], self.job, model, strict=True)
        self.assertTrue((self.job / previous.pcm).is_file())
        model.durations = {}
        improved, = dub([line], self.job, model, strict=True, retry_failed=True)
        self.assertNotIn('best_effort', improved.notes)
        self.assertNotEqual(improved.key, previous.key)
        export(self.job, model)
        self.assertEqual(dub([line], self.job, model), [improved])

    def test_dub_recovers_a_wrong_legacy_decimal_draft_without_model_retranslation(self):
        line = replace(self.lines[0], en="It's point one zero zero zero zero zero zero one zero two four.",
                       zh='它的值为1.0000000000000001。', zh_spoken='它的值为1.0000000000000001。')
        save_lines(self.job, [line])
        result, = dub([line], self.job, SynthFixture())
        self.assertEqual(result.text, '是 0.10000001024。')
        self.assertEqual(result.spoken, '是零点一零零零零零零一零二四。')
        self.assertIn('source_retranslation', result.notes)
        self.assertEqual(load_lines(self.job), [line])

    def test_slower_reference_recovers_short_speech_only_without_quality_regression(self):
        from shutil import copyfile, copytree
        from videodub.synthesis import DubbingError

        for rejection in (None, 'voice', 'words'):
            with self.subTest(rejection=rejection):
                job = self.job.parent / str(rejection or 'accepted')
                job.mkdir()
                copytree(self.job / 'prepared', job / 'prepared')
                for name in ('source.json', 'segments.json'):
                    copyfile(self.job / name, job / name)
                line = self.lines[0]

                class Slow(SynthFixture):
                    attempts = []

                    def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                        wav(output, 14_400, 1024)

                    def rewrite_for_window(self, line, target_units, **kwargs):
                        return line.zh_spoken

                    def synthesize_with_timing_reference(self, text, reference, ref_text, output, seed, max_new_tokens,
                                                         *, timing_reference):
                        self.attempts.append(seed)
                        self.assert_reference_paths(reference, timing_reference)
                        wav(output, 28_800, 1536)

                    @staticmethod
                    def assert_reference_paths(reference, timing_reference):
                        if reference == timing_reference or not timing_reference.is_file():
                            raise AssertionError('tempo reference must not replace the original identity reference')

                    def voice_similarity(self, ref_audio, candidate):
                        return 0.50 if rejection == 'voice' and max(pcm(candidate)) > 1300 else 0.85

                    def transcribe(self, audio, language):
                        return '完全无关的话。' if rejection == 'words' else line.zh_spoken

                model = Slow()
                if rejection:
                    with self.assertRaisesRegex(DubbingError, 'slower reference'):
                        dub([line], job, model, strict=True)
                else:
                    result, = dub([line], job, model)
                    self.assertIn('reference_tempo', result.notes)
                    self.assertEqual(result.text, line.zh)
                    self.assertLessEqual(max(abs(result.preview_start_delta_us), abs(result.preview_end_delta_us)), 100_000)
                self.assertEqual(len(model.attempts), 2)

    def test_short_literal_label_can_expand_without_changing_the_subtitle(self):
        line = replace(self.lines[0], en='d.', zh='D。', zh_spoken='D。')
        save_lines(self.job, [line])

        class Labels(SynthFixture):
            durations = {'D。': 9_600}

            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken  # Matching the real rewriter's repeated-label failure.

        models = Labels()
        result, = dub([line], self.job, models)
        self.assertEqual(result.text, 'D。')
        self.assertIn('D', result.spoken)
        self.assertNotEqual(result.spoken, 'D。')
        self.assertIn('duration_rewrite', result.notes)
        self.assertGreaterEqual(result.tempo, .90)
        self.assertEqual(load_lines(self.job), [line])

    def test_source_retranslation_rescues_saved_failure_without_touching_ready_line_or_script(self):
        from videodub.synthesis import DubbingError
        from videodub.quality import review_template

        bad, repaired = '原稿错误地扩写成一段统计学说明。', '分布有何差异？'
        lines = [replace(self.lines[0], zh=bad, zh_spoken=bad), self.lines[1]]
        save_lines(self.job, lines)
        original = (self.job / 'segments.json').read_bytes()

        class BrokenDraft(SynthFixture):
            def synthesize(self, text, *args, **kwargs):
                if text == bad:
                    raise ValueError('cannot produce intelligible audio from this draft')
                return super().synthesize(text, *args, **kwargs)

        with self.assertRaises(DubbingError):
            dub(lines, self.job, BrokenDraft())
        prior = read_json(self.job / 'dubs.json')['results']

        class Repair(BrokenDraft):
            requests = []

            def retranslate_for_window(self, line, target_units, *, before, after, glossary):
                self.requests.append((line.en, target_units))
                return repaired

        model = Repair()
        results = dub(lines, self.job, model)
        self.assertEqual([row.text for row in results], [repaired, lines[1].zh])
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(model.requests[0][0], lines[0].en)
        self.assertIn('source_retranslation', results[0].notes)
        self.assertEqual(results[1].key, prior[lines[1].id])
        self.assertEqual((self.job / 'segments.json').read_bytes(), original)
        self.assertFalse(read_json(self.job / 'dubs.json')['issues'])
        export(self.job, model)
        self.assertIn('retranslate:' + lines[0].id, review_template(self.job)['issue_resolutions'])

    def test_source_retranslation_can_fit_its_own_measured_speech(self):
        wrong = '这不是本句的意思。'
        clean = '现在我们来比较这几个不同的分布。'
        fitted = '现在比较这些分布。'
        lines = [replace(self.lines[0], zh=wrong, zh_spoken=wrong)]
        save_lines(self.job, lines)

        class Repair(SynthFixture):
            durations = {clean: 60_000}

            def synthesize(self, text, *args, **kwargs):
                if text == wrong:
                    raise ValueError('original draft is unusable')
                return super().synthesize(text, *args, **kwargs)

            def retranslate_for_window(self, line, target_units, **kwargs):
                return clean

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                if line.zh_spoken != clean or direction != 'shorten':
                    raise AssertionError('recovery must use measured timing of the corrected text')
                return fitted

        result, = dub(lines, self.job, Repair())
        self.assertEqual(result.spoken, fitted)
        self.assertIn('source_retranslation', result.notes)
        self.assertIn('duration_rewrite', result.notes)
        self.assertEqual(self.lines[0].source_span, lines[0].source_span)

    def test_reopened_failure_reuses_its_measured_budget_without_regenerating_old_speech(self):
        from videodub.synthesis import DubbingError

        original = '比较这两个概率分布。'
        longer = '现在我们来详细比较这两个不同的概率分布。'
        line = replace(self.lines[0], zh=original, zh_spoken=original)
        save_lines(self.job, [line])

        class FirstRun(SynthFixture):
            durations = {original: 14_400}

            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken

        with self.assertRaises(DubbingError):
            dub([line], self.job, FirstRun(), strict=True)

        class Reopened(FirstRun):
            offered = []

            def retranslate_for_window(self, line, target_units, **kwargs):
                self.offered.append(target_units)
                return longer if target_units == 18 else original

            def synthesize(self, text, *args, **kwargs):
                if text == original:
                    raise AssertionError('should reuse the saved timing evidence')
                return super().synthesize(text, *args, **kwargs)

        model = Reopened()
        result, = dub([line], self.job, model, strict=True)
        self.assertEqual(model.offered, [18])
        self.assertEqual(result.spoken, longer)
        self.assertNotIn('repair_units', read_json(self.job / 'dubs.json'))

    def test_retranslation_of_short_speech_gets_a_larger_measured_text_budget(self):
        original = '比较这两个概率分布。'
        longer = '现在我们来详细比较这两个不同的概率分布。'
        line = replace(self.lines[0], zh=original, zh_spoken=original)
        save_lines(self.job, [line])

        class Repair(SynthFixture):
            durations = {original: 14_400}
            targets = []

            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken  # The model cannot produce a useful rewrite of this draft.

            def retranslate_for_window(self, line, target_units, **kwargs):
                self.targets.append(target_units)
                return longer if target_units > sum(c.isalnum() for c in original) else original

        model = Repair()
        result, = dub([line], self.job, model)
        self.assertEqual(model.targets, [18])
        self.assertEqual(result.spoken, longer)
        self.assertEqual(load_lines(self.job), [line])

    def test_measured_repair_does_not_synthesize_a_draft_that_lost_a_glossary_term(self):
        from videodub.synthesis import DubbingError

        clean = '下面来详细比较两组分布的散度。'
        wrong = '原稿没有对应的内容。'
        line = replace(self.lines[0], en='Compare divergence.', zh=wrong, zh_spoken=wrong)
        write_json(self.job / 'glossary.json', {'divergence': '散度'})

        class Repair(SynthFixture):
            durations = {clean: 60_000}

            def synthesize(self, text, *args, **kwargs):
                if text == wrong:
                    raise ValueError('original draft is unusable')
                if '散度' not in text:
                    raise AssertionError('glossary must be checked before synthesizing a measured rewrite')
                return super().synthesize(text, *args, **kwargs)

            def retranslate_for_window(self, line, target_units, **kwargs):
                return clean

            def rewrite_for_window(self, line, target_units, **kwargs):
                return '比较距离。'

        with self.assertRaisesRegex(DubbingError, 'changed numeric values or technical terms'):
            dub([line], self.job, Repair(), strict=True)

    def test_source_retranslation_cannot_drop_a_verified_glossary_term(self):
        from videodub.synthesis import DubbingError

        line = replace(self.lines[0], en='KL divergence', zh='KL 散度。', zh_spoken='KL 散度。')
        save_lines(self.job, [line])
        write_json(self.job / 'glossary.json', {'KL divergence': 'KL 散度'})

        class Repair(SynthFixture):
            def synthesize(self, text, *args, **kwargs):
                if text == 'KL 散度。':
                    raise ValueError('candidate is too long')
                raise AssertionError('unapproved terminology must not be dubbed')

            def retranslate_for_window(self, line, target_units, **kwargs):
                return 'KL 距离。'

        with self.assertRaisesRegex(DubbingError, 'changes numbers or technical terms'):
            dub([line], self.job, Repair())

    def test_candidate_generation_failures_keep_valid_alternatives(self):
        from concurrent.futures import Future
        from contextlib import contextmanager
        from shutil import copytree, copyfile
        from videodub.tts_process import VoiceFrameBudgetError

        for prefetched in (False, True):
            for failed_candidate in (0, 1):
                with self.subTest(prefetched=prefetched, failed_candidate=failed_candidate):
                    job = self.job.parent / f'candidate-{prefetched}-{failed_candidate}'
                    job.mkdir()
                    copytree(self.job / 'prepared', job / 'prepared')
                    for name in ('source.json', 'segments.json'):
                        copyfile(self.job / name, job / name)

                    class Candidates(SynthFixture):
                        calls = 0

                        def synthesize(self, *args, **kwargs):
                            index = self.calls
                            self.calls += 1
                            if index == failed_candidate:
                                raise VoiceFrameBudgetError('Qwen3-TTS: 80 frames without end of speech')
                            return super().synthesize(*args, **kwargs)

                    class Prefetched(Candidates):
                        @contextmanager
                        def prefetch_synthesis(self, requests):
                            futures = []
                            for request in requests:
                                future = Future()
                                try:
                                    self.synthesize(*request[:4], seed=request[4], max_new_tokens=request[5])
                                except ValueError as exc:
                                    future.set_exception(exc)
                                else:
                                    future.set_result(None)
                                futures.append(future)
                            yield futures

                    model = Prefetched() if prefetched else Candidates()
                    results = dub(self.lines[:1], job, model)
                    self.assertEqual(model.calls, 2)
                    self.assertEqual(len(results), 1)
                    self.assertEqual(results[0].candidate, 1 - failed_candidate)
                    self.assertEqual(read_json(job / 'dubs.json')['issues'], {})
                    self.assertEqual(dub(self.lines[:1], job, model), results)
                    self.assertEqual(model.calls, 2)

    def test_all_initial_eos_capped_candidates_try_a_shorter_variant(self):
        import sys
        from videodub.tts_process import VoicePool, VoiceProcess

        original, shorter = "我们来比较一下这些分布。", "比较这些分布。"
        worker = '''
import json, sys, wave
for line in sys.stdin:
    request = json.loads(line)
    if request['text'] == sys.argv[1]:
        budget = request['max_new_tokens']
        print(json.dumps({'error': f'Qwen3-TTS: {budget} frames without end of speech'}), flush=True)
        continue
    with wave.open(request['output'], 'wb') as audio:
        audio.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
        audio.writeframes(b'\\x00\\x04\\x00\\x04' * 28800)
    print(json.dumps({'sample_rate': 48000}), flush=True)
'''
        voice = VoicePool([[sys.executable, '-u', '-c', worker, original]] * 2)
        self.addCleanup(voice.close)

        class Capped(SynthFixture):
            requests = []
            rewrites = []

            def prefetch_synthesis(self, requests):
                self.requests.extend(requests)
                return voice.prefetch([(VoiceProcess.synthesize, request) for request in requests])

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                self.rewrites.append((line.zh_spoken, target_units, direction, attempt))
                return shorter

        line = replace(self.lines[0], zh=original, zh_spoken=original)
        model = Capped()
        result, = dub([line], self.job, model)
        self.assertEqual(result.spoken, shorter)
        self.assertEqual(result.duration_us, 600_000)
        self.assertIsNone(result.source_tempo_before_rewrite)
        self.assertEqual(result.notes, ('duration_rewrite',))
        self.assertEqual([request[0] for request in model.requests], [original] * 2 + [shorter] * 4)
        seed = model.requests[0][4]
        self.assertEqual([request[4] - seed for request in model.requests], [0, 1, 4, 5, 6, 7])
        self.assertEqual([request[5] for request in model.requests], [80] * 6)
        self.assertEqual(model.rewrites, [(original, result.rewrite_target_units, 'shorten', 0)])
        self.assertLess(result.rewrite_target_units, len(original.rstrip('。')))
        self.assertEqual(read_json(self.job / 'dubs.json')['issues'], {})
        self.assertEqual(dub([line], self.job, model), [result])
        self.assertEqual(len(model.requests), 6)

    def test_generic_candidate_errors_do_not_trigger_unmeasured_shortening(self):
        class Invalid(SynthFixture):
            def synthesize(self, *args, **kwargs):
                raise ValueError('Qwen3-TTS: 80 frames without end of speech')

            def rewrite_for_window(self, *args, **kwargs):
                raise AssertionError('only a typed frame-budget rejection can trigger unmeasured shortening')

        with self.assertRaisesRegex(ValueError, 'without end of speech'):
            dub(self.lines[:1], self.job, Invalid())

    def test_capped_shortening_is_bounded_and_keeps_protected_terms(self):
        from videodub.tts_process import VoiceFrameBudgetError

        original = '这些分布的KL散度为12.5%。'

        class Capped(SynthFixture):
            attempts = []

            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                self.clips.append(text)
                raise VoiceFrameBudgetError('frame budget exhausted')

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                self.attempts.append((target_units, direction, attempt))
                return ('KL散度为15%。', 'KL散度为12.5%。', original, '')[attempt]

        line = replace(self.lines[0], zh=original, zh_spoken=original)
        model = Capped()
        with self.assertRaisesRegex(ValueError, 'changed numeric values or technical terms'):
            dub([line], self.job, model)
        self.assertEqual(model.clips, [original] * 2 + ['KL散度为12.5%。'] * 4)
        self.assertEqual([(direction, attempt) for _, direction, attempt in model.attempts],
                         [('shorten', 0), ('shorten', 1), ('shorten', 2), ('shorten', 3)])
        targets = [target for target, _, _ in model.attempts]
        self.assertEqual(targets, sorted(set(targets), reverse=True))
        self.assertEqual(dub([line], self.job, model), [])
        self.assertEqual(len(model.attempts), 4)

    def test_old_failure_skip_key_retries_without_invalidating_accepted_audio(self):
        from dataclasses import asdict
        from videodub.project import load_source
        from videodub.pronunciation import PronunciationLexicon
        from videodub.synthesis import _key, _line_key
        from videodub.timing_slack import safe_windows

        blocked, accepted = self.lines
        model = SynthFixture()
        previous, = dub(self.lines, self.job, model, only={accepted.id})
        state = read_json(self.job / 'dubs.json')
        manifest = load_source(self.job)
        key = _line_key(blocked, manifest, self.job, model.voice_identity)
        window = safe_windows(self.lines, manifest['duration_us'])[blocked.id]
        lexicon = PronunciationLexicon.load(self.job)
        state['issues'] = {blocked.id: 'candidate 0: 80 frames without end of speech'}
        state['issue_keys'] = {blocked.id: _key(['failure-v2', key, asdict(window), lexicon.fingerprint])}
        state['pending'] = []
        write_json(self.job / 'dubs.json', state)
        model.clips.clear()

        retried, cached = dub(self.lines, self.job, model)
        self.assertEqual(retried.id, blocked.id)
        self.assertEqual(cached, previous)
        self.assertEqual(len(model.clips), 2)
        self.assertEqual(read_json(self.job / 'dubs.json')['issues'], {})

    def test_candidate_checks_report_current_sentence_and_operation(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from videodub.progress import ProgressSession
        from videodub import progress as module

        observed = []

        class ReportingFixture(SynthFixture):
            def align(self, audio, text, language):
                state = module._current.get().state
                observed.append((state['task'], state['detail']))
                return super().align(audio, text, language)

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            with ProgressSession(self.job / 'logs' / 'test.log') as reporter:
                reporter.phase('中文配音', 3, 5)
                dub(self.lines, self.job, ReportingFixture())
                self.assertIsNotNone(reporter.state['task_finished'])
        self.assertEqual({task for task, _ in observed}, {line.id for line in self.lines})
        self.assertTrue(all('核验候选' in detail for _, detail in observed), observed)

    def test_prefetched_candidates_keep_original_order_and_selected_audio(self):
        from contextlib import contextmanager
        from concurrent.futures import Future
        from shutil import copytree, copyfile

        baseline=dub(self.lines,self.job,SynthFixture())
        other=self.job.parent/'prefetched'
        other.mkdir()
        copytree(self.job/'prepared',other/'prepared')
        for name in ('source.json','segments.json'):copyfile(self.job/name,other/name)

        class Prefetched(SynthFixture):
            batches=0

            @contextmanager
            def prefetch_synthesis(self,requests):
                self.batches+=1
                futures=[]
                for request in requests:
                    self.synthesize(*request[:4],seed=request[4])
                    future=Future()
                    future.set_result(None)
                    futures.append(future)
                yield futures

        model=Prefetched()
        results=dub(self.lines,other,model)
        self.assertGreater(model.batches,0)
        self.assertEqual([r.pcm_sha256 for r in results],[r.pcm_sha256 for r in baseline])
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.job = root / "job"
        src = root / "source.mp4"
        from test_media import ffmpeg
        ffmpeg("-f", "lavfi", "-i", "testsrc2=duration=3:size=160x90:rate=20",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
               "-c:v", "libx264", "-c:a", "aac", src)
        self.lines = translate(prepare(src, self.job, LocalModels()), LocalModels())
        save_lines(self.job, self.lines)

    def test_dub_binds_reference_by_speaker_and_reuses_unchanged_lines(self):
        synth = SynthFixture()
        outputs = dub(self.lines, self.job, synth)
        self.assertEqual(len(outputs), 2)
        references = {name for text, name, _ in synth.clips}
        self.assertEqual(len(references), 2)
        self.assertEqual({ref_text for _, _, ref_text in synth.clips}, {"We compare distributions."})
        for result in outputs:
            with wave.open(str(self.job / result.pcm), "rb") as audio:
                self.assertEqual(audio.getnframes(), 28_800)
        modified = [replace(self.lines[0], zh="另外比较。", zh_spoken="另外比较。"), self.lines[1]]
        save_lines(self.job, modified)
        synth.clips.clear()
        updated = dub(modified, self.job, synth, only={modified[0].id})
        self.assertTrue(synth.clips)
        self.assertEqual({text for text, _, _ in synth.clips}, {"另外比较。"})
        self.assertNotEqual(updated[0].pcm, outputs[0].pcm)
        self.assertEqual(updated[1].pcm, outputs[1].pcm)

    def test_pronunciation_changes_only_tts_input_and_matching_cache(self):
        lines = [replace(self.lines[0], zh="先去重。", zh_spoken="先去重。"),
                 replace(self.lines[1], zh="重量不变。", zh_spoken="重量不变。")]
        save_lines(self.job, lines)
        synth = SynthFixture()
        baseline = dub(lines, self.job, synth)
        self.assertEqual({text for text, *_ in synth.clips}, {"先去崇。", "重量不变。"})
        self.assertEqual(baseline[0].spoken, "先去重。")
        self.assertEqual(baseline[0].tts_input, "先去崇。")
        write_json(self.job / "pronunciations.json", {"去重": "去虫"})
        synth.clips.clear()
        updated = dub(lines, self.job, synth)
        self.assertEqual({text for text, *_ in synth.clips}, {"先去虫。"})
        self.assertNotEqual(updated[0].key, baseline[0].key)
        self.assertEqual(updated[1].key, baseline[1].key)
        output = export(self.job, synth)
        self.assertIn("先去重。", (output / "zh.srt").read_text())
        self.assertNotIn("去虫", (output / "zh.srt").read_text())

    def test_pronunciation_rewritten_cue_updates_even_if_source_input_is_unchanged(self):
        class NeedsRewrite(SynthFixture):
            durations = {"请清除重复项。": 110_400}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                return "去重。"

        lines = [replace(self.lines[0], zh="请清除重复项。", zh_spoken="请清除重复项。"), self.lines[1]]
        save_lines(self.job, lines)
        synth = NeedsRewrite()
        write_json(self.job / "pronunciations.json", {"去重": None})
        before = dub(lines, self.job, synth)
        self.assertEqual(before[0].spoken, "去重。")
        write_json(self.job / "pronunciations.json", {"去重": "去崇"})
        synth.clips.clear()
        after = dub(lines, self.job, synth)
        self.assertEqual(after[0].tts_input, "去崇。")
        self.assertNotEqual(after[0].key, before[0].key)
        self.assertEqual(after[1].key, before[1].key)
        self.assertEqual(dub(lines, self.job, synth), after)
        self.assertIn("去重。", (export(self.job, synth) / "zh.srt").read_text())

    def test_same_speaker_local_reference_wins_when_it_preserves_the_f0_shape(self):
        class Registers(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                local = reference.name == "original.wav"
                wav(output, 96_000, 1700 if local else 900)
                self.clips.append((text, reference.name, ref_text))

            def pitch_profile(self, audio):
                source = (-4.0, -2.0, 0.0, 2.0, 4.0)
                matches = audio.name == "original.wav" or pcm(audio)[0] == 1700
                return PitchProfile((130.0, 150.0, 180.0), source if matches else tuple(reversed(source)))

        line = replace(self.lines[0], source_span=Span(0, 2_000_000), en="This is the local phrase.")
        synth = Registers()
        result = dub([line], self.job, synth)[0]
        self.assertEqual(result.style_reference, "utterance")
        self.assertEqual(result.contour_distance_st, 0)
        self.assertIn((line.zh_spoken, "original.wav", line.en), synth.clips)
        comparison = {item["reference"]: item for item in result.reference_trials}
        self.assertGreater(comparison["speaker"]["contour_distance_st"], 4)
        self.assertEqual(comparison["utterance"]["contour_distance_st"], 0)

    def test_overlapping_source_is_never_a_local_voice_reference(self):
        class LongVoice(SynthFixture):
            durations = {"我们比较这些分布。": 96_000}

        line = replace(self.lines[0], source_span=Span(0, 2_000_000))
        manifest = read_json(self.job / "source.json")
        manifest["issues"] = [{"kind": "overlapping_speech", "lines": [line.id, "other"],
                                "span": {"start_us": 400_000, "end_us": 600_000}}]
        write_json(self.job / "source.json", manifest)
        synth = LongVoice()
        result = dub([line], self.job, synth)[0]
        self.assertEqual(result.style_reference, "speaker")
        self.assertNotIn("original.wav", {clip[1] for clip in synth.clips})

    def test_uncertain_source_cannot_return_as_an_utterance_reference(self):
        from shutil import copytree, copyfile

        class LongVoice(SynthFixture):
            durations = {"我们比较这些分布。": 96_000}

        for kind in ('source_speaker_uncertain', 'source_context_boundary_mismatch'):
            with self.subTest(kind=kind):
                job = self.job.parent / kind
                job.mkdir()
                copytree(self.job / 'prepared', job / 'prepared')
                copyfile(self.job / 'segments.json', job / 'segments.json')
                line = replace(self.lines[0], source_span=Span(0, 2_000_000))
                manifest = read_json(self.job / 'source.json')
                manifest['issues'] = [{'kind': kind, 'span': {'start_us': 400_000, 'end_us': 600_000}}]
                write_json(job / 'source.json', manifest)
                synth = LongVoice()
                result = dub([line], job, synth)[0]
                self.assertEqual(result.style_reference, 'speaker')
                self.assertTrue(synth.clips)
                self.assertNotIn('original.wav', {clip[1] for clip in synth.clips})

    def test_literal_symbol_cue_is_synthesized_without_a_han_character(self):
        token = replace(self.lines[0], en="B, C,", zh="B、C。", zh_spoken="B，C。")
        output = dub([token], self.job, SynthFixture())[0]
        self.assertEqual(output.spoken, "B，C。")
        wrong = replace(token, zh_spoken="C，C。")
        with self.assertRaisesRegex(ValueError, "symbol sequence"):
            dub([wrong], self.job, SynthFixture())

    def test_measured_atempo_overrun_uses_remaining_gap_instead_of_cutting_pcm(self):
        class LabelVoice(SynthFixture):
            durations = {"D。": 38_400}

        line = replace(self.lines[0], en="D.", zh="D。", zh_spoken="D。", source_span=Span(400_000, 960_000))
        model = LabelVoice()

        def write_actual_pcm(*args):
            wav(Path(args[-1]), 34_560, 1024)  # measured .720 s, larger than the predicted .708 s

        with patch("videodub.synthesis._ffmpeg", side_effect=write_actual_pcm):
            result = dub([line, self.lines[1]], self.job, model, only={line.id})[0]
        self.assertEqual(result.duration_us, 720_000)
        with wave.open(str(self.job / result.pcm), "rb") as audio:
            self.assertEqual(audio.getnframes(), 34_560)
        self.assertLessEqual(result.tempo, 1.15)
        self.assertLessEqual(max(abs(result.preview_start_delta_us), abs(result.preview_end_delta_us)), 100_000)

    def test_explicit_source_decimal_cannot_be_replaced_by_different_digits(self):
        en = "This is a tiny number, it's point zero zero zero zero zero zero four zero nine six."
        wrong = replace(self.lines[0], en=en, zh="这是很小的数，0.000009606。", zh_spoken="零点零零零零零九六零六。")
        with self.assertRaisesRegex(ValueError, "source decimal"):
            dub([wrong], self.job, SynthFixture())
        correct = replace(wrong, zh="这是很小的数，0.0000004096。", zh_spoken="零点，零零零、零零零，四零九六。")
        result = dub([correct], self.job, SynthFixture())[0]
        self.assertIn("0.0000004096", result.text)

    def test_short_cue_can_use_a_gap_without_moving_source_subtitle_or_exceeding_original_gate(self):
        class GapVoice(SynthFixture):
            durations = {"准备好？": 32_000}

        line = replace(self.lines[0], en="Are you ready?", zh="准备好？", zh_spoken="准备好？",
                       source_span=Span(400_000, 880_000))
        original = line.source_span
        results = dub([line, self.lines[1]], self.job, GapVoice(), only={line.id})
        result = next(item for item in results if item.id == line.id)
        self.assertEqual(line.source_span, original)
        self.assertIsNotNone(result.placement_window)
        self.assertLessEqual(400_000 - result.placement_window.start_us, 100_000)
        self.assertLessEqual(result.placement_window.end_us - 880_000, 100_000)
        self.assertLessEqual(result.tempo, 1.15)
        self.assertLessEqual(max(abs(result.preview_start_delta_us), abs(result.preview_end_delta_us)), 100_000)
        self.assertEqual(dub([line, self.lines[1]], self.job, GapVoice(), only={line.id})[0], result)

    def test_short_cue_cannot_borrow_a_neighboring_word(self):
        class GapVoice(SynthFixture):
            durations = {"准备好？": 36_000}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                return line.zh_spoken

        first = replace(self.lines[0], en="Are you ready?", zh="准备好？", zh_spoken="准备好？",
                        source_span=Span(0, 480_000))
        second = replace(self.lines[1], source_span=Span(480_000, 1_100_000))
        with self.assertRaisesRegex(ValueError, first.id):
            dub([first, second], self.job, GapVoice(), only={first.id}, strict=True)

    def test_next_batch_preserves_previous_failure_and_advances_to_pending_cues(self):
        class OneBlocked(SynthFixture):
            durations = {"失败句。": 76_800}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                return line.zh_spoken

        blocked = replace(self.lines[0], zh="失败句。", zh_spoken="失败句。")
        lines = [blocked, self.lines[1]]
        model = OneBlocked()
        with self.assertRaisesRegex(ValueError, blocked.id):
            dub(lines, self.job, model, batch_size=1, strict=True)
        first = read_json(self.job / "dubs.json")
        self.assertEqual(first["pending"], [lines[1].id])
        dub(lines, self.job, model, batch_size=1, strict=True)
        second = read_json(self.job / "dubs.json")
        self.assertEqual(second["issues"], first["issues"])
        self.assertEqual(set(second["results"]), {lines[1].id})
        self.assertEqual(second["pending"], [])
        fixed = [replace(blocked, zh="就绪。", zh_spoken="就绪。"), lines[1]]
        dub(fixed, self.job, model, batch_size=1, strict=True)
        final = read_json(self.job / "dubs.json")
        self.assertEqual(final["issues"], {})
        self.assertEqual(set(final["results"]), {line.id for line in fixed})

    def test_resume_skips_unchanged_failures_and_retries_changed_input(self):
        class OneBlocked(SynthFixture):
            durations={'失败句。':76800}

            def rewrite_for_window(self,line,target_units,*,direction,attempt):
                return line.zh_spoken

        blocked=replace(self.lines[0],zh='失败句。',zh_spoken='失败句。')
        lines=[blocked,self.lines[1]]
        model=OneBlocked()
        with self.assertRaises(ValueError):dub(lines,self.job,model,batch_size=1,strict=True)
        model.clips.clear()
        results=dub(lines,self.job,model,strict=True)
        self.assertEqual([r.id for r in results],[self.lines[1].id])
        self.assertNotIn('失败句。',[clip[0] for clip in model.clips])
        self.assertIn(blocked.id,read_json(self.job/'dubs.json')['issues'])
        with self.assertRaises(ValueError):dub(lines,self.job,model,retry_failed=True,strict=True)
        fixed=[replace(blocked,zh='就绪。',zh_spoken='就绪。'),self.lines[1]]
        results=dub(fixed,self.job,model)
        self.assertEqual(len(results),2)
        self.assertFalse(read_json(self.job/'dubs.json')['issues'])

    def test_failure_cache_changes_with_neighbour_window_or_pronunciation_rules(self):
        class OneBlocked(SynthFixture):
            durations={'失败句。':76800}

            def rewrite_for_window(self,line,target_units,*,direction,attempt):
                return line.zh_spoken

        blocked=replace(self.lines[0],zh='失败句。',zh_spoken='失败句。')
        lines=[blocked,replace(self.lines[1],source_span=Span(850000,1450000))]
        model=OneBlocked()
        with self.assertRaises(ValueError):dub(lines,self.job,model,only={blocked.id},strict=True)
        changed=[blocked,replace(lines[1],source_span=Span(2300000,2900000))]
        model.clips.clear()
        try:dub(changed,self.job,model,strict=True)
        except ValueError:pass
        self.assertIn('失败句。',[clip[0] for clip in model.clips])
        write_json(self.job/'pronunciations.json',{'行情':None})
        model.clips.clear()
        try:dub(changed,self.job,model,strict=True)
        except ValueError:pass
        self.assertIn('失败句。',[clip[0] for clip in model.clips])

    def test_runtime_failure_stays_pending_and_is_retried_after_recovery(self):
        from videodub.tts_process import VoiceRuntimeError

        class Unavailable(SynthFixture):
            def synthesize(self,*args,**kwargs):
                raise VoiceRuntimeError('runtime unavailable')

        with self.assertRaises(VoiceRuntimeError):dub(self.lines,self.job,Unavailable())
        state=read_json(self.job/'dubs.json')
        self.assertFalse(state['issues'])
        self.assertEqual(state['pending'],[line.id for line in self.lines])
        self.assertEqual(len(dub(self.lines,self.job,SynthFixture())),2)

    def test_serial_synthesis_saves_the_first_result_before_a_later_interruption(self):
        class Interrupted(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                if text == "下一句。":
                    raise KeyboardInterrupt
                return super().synthesize(text, reference, ref_text, output, seed)

        lines = [self.lines[0], replace(self.lines[1], zh="下一句。", zh_spoken="下一句。")]
        with self.assertRaises(KeyboardInterrupt):
            dub(lines, self.job, Interrupted())
        checkpoint = read_json(self.job / "dubs.json")
        self.assertEqual(set(checkpoint["results"]), {lines[0].id})
        self.assertEqual(checkpoint["pending"], [lines[1].id])

    def test_dub_retries_semantic_rewrite_instead_of_trimming(self):
        synth = SynthFixture()
        synth.durations = {"我们比较这些分布。": 76_800}
        result = dub(self.lines, self.job, synth)
        self.assertEqual([item.text for item in result], ["比较。", "比较。"])
        for item in result:
            self.assertIn("duration_rewrite", item.notes)

    def test_duration_budget_uses_observed_voice_instead_of_fixed_chars_per_second(self):
        class TargetAware(SynthFixture):
            durations = {"一二三四五六七八九十": 43_200}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                if (target_units, direction) == (7, "shorten"):
                    return "一二三四五六七"
                return line.zh

        line = replace(self.lines[0], zh="一二三四五六七八九十", zh_spoken="一二三四五六七八九十")
        result = dub([line], self.job, TargetAware())[0]
        self.assertEqual(result.text, "一二三四五六七")
        self.assertEqual(result.rewrite_target_units, 7)
        self.assertAlmostEqual(result.source_tempo_before_rewrite, 1.5, places=5)

    def test_rewrite_uses_both_sides_when_first_shortening_overshoots(self):
        class Bracketed(SynthFixture):
            durations = {"一二三四五六七八九十": 108_000, "一二三四": 50_400, "一二三四五六": 72_000}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                if attempt == 0:
                    return "一二三四"
                if (line.zh_spoken, target_units, direction) == ("一二三四", 6, "expand"):
                    return "一二三四五六"
                return line.zh_spoken

        base = "一二三四五六七八九十"
        line = replace(self.lines[0], source_span=Span(0, 1_500_000), zh=base, zh_spoken=base)
        result = dub([line], self.job, Bracketed())[0]
        self.assertEqual(result.text, "一二三四五六")
        self.assertEqual(result.rewrite_target_units, 6)

    def test_near_fit_is_centered_without_lowering_minimum_tempo(self):
        class NearFit(SynthFixture):
            durations = {"比较。": 50_400}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                raise AssertionError("near fit should not have to add words")

        line = replace(self.lines[0], source_span=Span(0, 1_200_000), zh="比较。", zh_spoken="比较。")
        result = dub([line], self.job, NearFit())[0]
        self.assertEqual(result.tempo, 0.9)
        self.assertGreater(result.leading_hold_us, 0)
        self.assertLessEqual(result.leading_hold_us, 100_000)
        self.assertLessEqual(result.leading_hold_us + result.duration_us, 1_200_000)

    def test_short_audio_can_gain_words_without_excessive_slowdown(self):
        class Expand(SynthFixture):
            durations = {"比较。": 14_400}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                return "进行比较。" if (target_units, direction) == (4, "expand") else line.zh

        line = replace(self.lines[0], zh="比较。", zh_spoken="比较。")
        result = dub([line], self.job, Expand())[0]
        self.assertEqual(result.text, "进行比较。")
        self.assertEqual(result.tempo, 1.0)

    def test_rewrite_that_moves_the_wrong_way_is_never_synthesized(self):
        original = '现在我们来详细比较这两个不同的概率分布。'
        line = replace(self.lines[0], zh=original, zh_spoken=original)

        class WrongWay(SynthFixture):
            durations = {original: 14_400}
            requests = []

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                return '比较。' if direction == 'expand' else original

            def synthesize(self, text, *args, **kwargs):
                self.requests.append(text)
                return super().synthesize(text, *args, **kwargs)

        model = WrongWay()
        with self.assertRaisesRegex(ValueError, 'no longer Mandarin variant'):
            dub([line], self.job, model, strict=True)
        self.assertEqual(set(model.requests), {original})

    def test_rewrite_that_pads_far_past_the_measured_budget_is_rejected(self):
        original = '比较这些分布。'
        padded = '现在我们来详细比较这两个不同的概率分布，看看它们之间究竟有什么样的差异。'
        line = replace(self.lines[0], zh=original, zh_spoken=original)

        class Padding(SynthFixture):
            durations = {original: 14_400}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                return padded

        with self.assertRaisesRegex(ValueError, 'far beyond the measured budget'):
            dub([line], self.job, Padding(), strict=True)

    def test_short_speech_fills_its_window_with_pauses_at_clause_boundaries(self):
        from array import array
        from videodub.quality import review_template
        from videodub.source_words import AlignedWord

        spoken = '我们比较，这些分布。'
        line = replace(self.lines[0], zh=spoken, zh_spoken=spoken)
        save_lines(self.job, [line])

        class Pauses(SynthFixture):
            gap = 90_000

            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                # 0.12 s of speech, a pause, then 0.09 s of speech in a 0.60 s window.
                with wave.open(str(output), 'wb') as sound:
                    sound.setparams((2, 2, 48_000, 0, 'NONE', 'not compressed'))
                    sound.writeframes((array('h', [1024, 1024]) * 5_760).tobytes())
                    sound.writeframes(bytes(4 * round(self.gap * 48 / 1_000)))
                    sound.writeframes((array('h', [1024, 1024]) * 4_320).tobytes())

            def align_words(self, audio, text, language):
                return ([AlignedWord(char, i * 30_000, (i + 1) * 30_000) for i, char in enumerate(text[:4])]
                        + [AlignedWord(char, 120_000 + self.gap + i * 22_500, 120_000 + self.gap + (i + 1) * 22_500)
                           for i, char in enumerate(text[5:9])])

        model = Pauses()
        result, = dub([line], self.job, model)
        self.assertEqual(result.spoken, spoken)
        self.assertEqual(result.duration_us, 600_000)
        self.assertEqual(result.tempo, 1.0)
        self.assertIn('pause_filled', result.notes)
        self.assertEqual(result.pauses['count'], 1)
        self.assertAlmostEqual(result.pauses['total_us'] / 1_000_000, 0.3, places=2)
        frames = pcm(self.job / result.pcm)
        self.assertEqual(len(frames), 28_800)
        self.assertGreaterEqual(sum(abs(value) < 100 for value in frames), 14_400)  # the inserted pause is silent
        self.assertTrue(all(frames[:2_000]) and all(frames[-2_000:]))
        self.assertEqual(dub([line], self.job, model), [result])
        export(self.job, model)
        self.assertIn('pauses:' + line.id, review_template(self.job)['issue_resolutions'])

        class NoGap(Pauses):
            gap = 40_000  # shorter than one aligner frame, so it is not a safe place to pause
            voice_identity = "no-gap-voice"

        with self.assertRaisesRegex(ValueError, 'cannot fit'):
            dub([line], self.job, NoGap(), strict=True)
        placed, = dub([line], self.job, NoGap())
        self.assertNotIn('pause_filled', placed.notes)
        self.assertIn('best_effort', placed.notes)

    def test_atempo_overrun_without_slack_is_refitted_for_a_best_effort_placement(self):
        from videodub.synthesis import DubbingError

        class Overrun(SynthFixture):
            durations = {"我们比较这些分布。": 27_840}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                return "比较。"  # moves the wrong way, so every rewrite is rejected

        # The next line starts immediately, so the window has no slack to lend.
        lines = [self.lines[0], replace(self.lines[1], source_span=Span(750_000, 1_350_000))]
        save_lines(self.job, lines)
        model = Overrun()
        calls = []

        def atempo_overruns(*args):
            # atempo's real output can exceed its nominal length on a short cue; the
            # tightened re-fit on the "spare-" path then lands inside the window.
            calls.append(Path(args[-1]).name)
            wav(Path(args[-1]), 33_120 if Path(args[-1]).name.startswith("fit-") else 28_000, 1024)

        with patch("videodub.synthesis._ffmpeg", side_effect=atempo_overruns):
            with self.assertRaisesRegex(DubbingError, "cannot fit"):
                dub(lines, self.job, model, strict=True)
            result = dub(lines, self.job, model)[0]
        self.assertIn("best_effort", result.notes)
        self.assertEqual(result.deviation["kind"], "long")
        self.assertLessEqual(result.duration_us, 600_000)
        self.assertTrue(any(name.startswith("spare-") for name in calls))

    def test_fallback_fit_replaces_a_stale_output_when_it_tightens_the_tempo(self):
        from videodub.media import _wav_length
        from videodub.synthesis import _fallback_fit

        raw = wav(self.job / "raw.wav", 96_000, 1024)
        stale = wav(self.job / "spare.wav", 1_000, 0)
        # 2.0 s of speech for a 1.2 s window: the first fit overruns and is tightened.
        tempo, frames = _fallback_fit(raw, Span(0, 2_000_000), 1_200_000, stale, 96_000 / 57_600)
        self.assertLessEqual(frames, 57_600)
        self.assertEqual(_wav_length(stale), frames)
        self.assertGreater(tempo, 1.6)

    def test_unfittable_line_is_placed_from_the_closest_candidate_and_flagged(self):
        from videodub.quality import review_template

        original = '比较这两个概率分布。'
        line = replace(self.lines[0], zh=original, zh_spoken=original)
        save_lines(self.job, [line])

        class TooShort(SynthFixture):
            durations = {original: 14_400}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                return '比较。'  # moves the wrong way, so every rewrite is rejected

        model = TooShort()
        with self.assertRaisesRegex(ValueError, 'cannot fit'):
            dub([line], self.job, model, strict=True)
        result, = dub([line], self.job, model)
        self.assertEqual(result.spoken, original)
        self.assertEqual(result.tempo, 0.9)
        self.assertIn('best_effort', result.notes)
        self.assertEqual(result.deviation['kind'], 'short')
        self.assertLess(result.deviation['preview_end_delta_us'], -200_000)
        self.assertEqual(read_json(self.job / 'dubs.json')['issues'], {})
        self.assertEqual(dub([line], self.job, model), [result])
        export(self.job, model)
        self.assertIn('best-effort:' + line.id, review_template(self.job)['issue_resolutions'])

    def test_window_rewrite_cannot_change_numeric_values_or_technical_terms(self):
        class Protected(SynthFixture):
            durations = {"这个KL散度的值等于12.5%。": 43_200}

            def rewrite_for_window(self, line, target_units, *, direction, attempt):
                return ["KL散度为15%。", "散度为12.5%。", "KL为12.5%。"][attempt]

        synth = Protected()
        baseline = "这个KL散度的值等于12.5%。"
        result = dub([replace(self.lines[0], zh=baseline, zh_spoken=baseline)], self.job, synth)[0]
        self.assertEqual(result.text, "KL为12.5%。")
        self.assertEqual({text for text, _, _ in synth.clips}, {baseline, "KL为12.5%。"})

    def test_impossible_or_silent_voice_never_publishes_an_export(self):
        synth = SynthFixture()
        synth.durations = {"我们比较这些分布。": 120_000, "比较。": 130_000}
        with self.assertRaisesRegex(ValueError, self.lines[0].id):
            dub(self.lines, self.job, synth, strict=True)
        with self.assertRaisesRegex(ValueError, "dubbing"):
            export(self.job, synth)
        self.assertFalse((self.job / "export.json").exists())

        class Silent(SynthFixture):
            voice_identity = "silent-voice"

            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                wav(output, 28_800, 0)

        with self.assertRaisesRegex(ValueError, "silence"):
            dub(self.lines, self.job, Silent())
        self.assertFalse((self.job / "export.json").exists())

    def test_aac_readback_rejects_a_dry_candidate_with_late_mixed_onset(self):
        class MaskedAfterMix(SynthFixture):
            def align(self, audio, text, language):
                if audio.name == "preview-observation.wav" and text == "我们比较这些分布。":
                    # The start/end error spread exceeds 200 ms, so even a safe
                    # shift cannot put both endpoints within the 100 ms budget.
                    return Span(300_000, 650_000)
                return super().align(audio, text, language)

        synth = MaskedAfterMix()
        with self.assertRaisesRegex(ValueError, "boundary errors"):
            dub(self.lines[:1], self.job, synth, strict=True)
        result = dub(self.lines[:1], self.job, synth)[0]
        # No candidate passes the mixed read-back, so the closest one is placed and flagged.
        self.assertEqual(result.text, "我们比较这些分布。")
        self.assertIn("best_effort", result.notes)
        self.assertEqual(result.deviation["kind"], "placement")
        self.assertEqual(result.deviation["preview_start_delta_us"], 240_000)
        self.assertEqual(dub(self.lines[:1], self.job, synth), [result])

    def test_preview_only_selects_shifts_feasible_inside_the_source_window(self):
        from videodub.synthesis import _preferred_shift

        self.assertIsNone(_preferred_shift(180_010, -59_990, 80_000, 145_167))
        self.assertEqual(_preferred_shift(125_000, -10_000, 65_000, 150_000), -57_500)
        self.assertIsNone(_preferred_shift(125_000, -10_000, 0, 150_000))

    def test_fractional_utterance_offset_does_not_drop_one_pcm_frame(self):
        from videodub.media import _sample
        from videodub.synthesis import _placement

        span = Span(6_959_719, 12_159_719)
        line = replace(self.lines[0], source_span=span)
        path = wav(self.job / "fractional.wav", 242_632, 1024)
        placed = _placement(line, "数值小说明两个分布相似；数值大说明它们不同。", path, 80_000)
        self.assertEqual(_sample(placed.cue.span.end_us) - _sample(placed.cue.span.start_us), 242_632)
        self.assertLessEqual(placed.cue.span.end_us, span.end_us)

    def test_readback_can_rephase_a_full_physical_window_without_accepting_synthetic_silence(self):
        from types import SimpleNamespace
        from videodub.media import AudioPlacement
        from videodub.synthesis import _observe
        from videodub.timeline import Cue

        class Quantized(SynthFixture):
            def align(self, audio, text, language):
                if "model-lead-20000" in audio.stem:
                    return Span(30_000, 610_000)
                return Span(0, 602_000)

        track = wav(self.job / "tight.wav", 28_800, 1024)
        cue = Cue("a", Span(0, 600_000), "中文。", "speaker")
        result = SimpleNamespace(id=cue.id, spoken=cue.text, text=cue.text, tts_input=None)
        actual, _ = _observe(track, [AudioPlacement(cue, track)], [result], 600_000, Quantized(), self.job)
        self.assertEqual(actual[0].span, Span(10_000, 590_000))

    def test_readback_checkpoints_survive_a_later_inference_failure(self):
        from types import SimpleNamespace
        from videodub.media import AudioPlacement
        from videodub.synthesis import _observe
        from videodub.timeline import Cue

        class Readback(SynthFixture):
            voice_identity = "checkpoint-readback"

            def __init__(self, stop):
                super().__init__()
                self.stop = stop
                self.observed = []

            def align(self, audio, text, language):
                self.observed.append(text)
                if self.stop and text == "下一句。":
                    raise RuntimeError("worker interrupted")
                return Span(60_000, 550_000)

        track = wav(self.job / "already-rendered.wav", 96_000, 1024)
        source = [Cue("a", Span(200_000, 800_000), "这一句。", "same"),
                  Cue("b", Span(1_000_000, 1_600_000), "下一句。", "same")]
        placements = [AudioPlacement(c, track) for c in source]
        results = [SimpleNamespace(id=c.id, text=c.text, spoken=c.text, tts_input=None) for c in source]
        checkpoint = self.job / "readback"
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            _observe(track, placements, results, 2_000_000, Readback(True), self.job, checkpoint=checkpoint)
        model = Readback(False)
        measured, _ = _observe(track, placements, results, 2_000_000, model, self.job, checkpoint=checkpoint)
        self.assertEqual([x.id for x in measured], ["a", "b"])
        self.assertEqual(model.observed, ["下一句。"])

    def test_adjacent_same_speaker_readback_partitions_the_physical_gap(self):
        from types import SimpleNamespace
        from videodub.media import AudioPlacement
        from videodub.synthesis import _observe
        from videodub.timeline import Cue, write_srt

        class GapEdges(SynthFixture):
            def align(self, audio, text, language):
                with wave.open(str(audio), "rb") as source:
                    width = round(source.getnframes() * 1_000_000 / source.getframerate())
                return Span(20_000, width - 10_000) if text == "原音一。" else Span(0, width - 30_000)

        first = Cue("a", Span(200_000, 800_000), "原音一。", "same")
        second = Cue("b", Span(846_000, 1_446_000), "原音二。", "same")
        track = wav(self.job / "already-rendered.wav", 96_000, 1024)
        placed = [AudioPlacement(c, track) for c in (first, second)]
        actual, _ = _observe(track, placed, [SimpleNamespace(id=c.id, spoken=c.text, text=c.text, tts_input=None) for c in (first, second)],
                             2_000_000, GapEdges(), self.job)
        self.assertLessEqual(actual[0].span.end_us, actual[1].span.start_us)
        self.assertIn("原音二。", write_srt(actual, 2_000_000))

    def test_export_reprobes_a_quantized_end_outside_the_initial_observation(self):
        class RoundedEnd(SynthFixture):
            voice_identity = "rounded-end-fixture"

            def __init__(self):
                super().__init__()
                self.first_windows = []

            def align(self, audio, text, language):
                stem = audio.stem
                if stem == "observation-0" or stem.startswith("observation-0-"):
                    with wave.open(str(audio), "rb") as wav_file:
                        width_us = round(wav_file.getnframes() * 1_000_000 / wav_file.getframerate())
                    self.first_windows.append(width_us)
                    if len(self.first_windows) == 1:
                        return Span(60_000, width_us + 20_000)
                return super().align(audio, text, language)

        synth = RoundedEnd()
        dub(self.lines, self.job, synth)
        output = export(self.job, synth)
        self.assertEqual(len(synth.first_windows), 2)
        self.assertGreater(synth.first_windows[1], synth.first_windows[0])
        self.assertTrue((output / "zh.srt").is_file())
        self.assertTrue(read_json(output / "alignment.json")["metrics"]["passed"])

    def test_export_uses_chinese_speech_measured_on_exported_audio(self):
        class Realigned(SynthFixture):
            def align(self, audio, text, language):
                if audio.name.startswith("observation-"):
                    return Span(120_000, 690_000)
                return super().align(audio, text, language)

        synth = Realigned()
        dub(self.lines, self.job, synth)
        output = export(self.job, synth)
        self.assertTrue((output / "dubbed.mp4").is_file())
        en = (output / "en.srt").read_text()
        zh = (output / "zh.srt").read_text()
        self.assertIn("00:00:00,150 --> 00:00:00,750", en)
        self.assertIn("00:00:00,210 --> 00:00:00,780", zh)
        self.assertIn("我们比较这些分布。", zh)
        self.assertNotIn("00:00:00,150 --> 00:00:00,750", zh)
