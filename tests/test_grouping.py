from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from test_media import ffmpeg, wav
from test_project import LocalModels
from test_synthesis import SynthFixture
from videodub.project import prepare, translate, save_lines, load_lines, read_json
from videodub.timeline import Span


class GroupingTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.job = Path(temp.name) / 'job'
        source = Path(temp.name) / 'source.mp4'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=duration=3:size=160x90:rate=20', '-f', 'lavfi', '-i',
               'sine=frequency=440:sample_rate=48000:duration=3', '-c:v', 'libx264', '-c:a', 'aac', source)
        base = translate(prepare(source, self.job, LocalModels()), LocalModels())[0]
        self.lines = [replace(base, id=f'u{i+1}', source_span=Span(i*600_000, (i+1)*600_000),
                              en=f'Example {i+1}.', zh=char+'段。', zh_spoken=char+'段。')
                      for i, char in enumerate('甲乙丙丁戊')]
        save_lines(self.job, self.lines)

    def test_groups_preserve_order_content_and_speaker(self):
        from videodub.grouping import group_lines
        grouped = group_lines(self.lines, [['u1', 'u2'], ['u3'], ['u4'], ['u5']])
        self.assertEqual([line.id for line in grouped], ['u1', 'u3', 'u4', 'u5'])
        self.assertEqual(grouped[0].source_span, Span(0, 1_200_000))
        self.assertEqual(grouped[0].en, 'Example 1. Example 2.')
        self.assertEqual(grouped[0].zh_spoken, '甲段。 乙段。')
        self.assertEqual(grouped[0].speaker, self.lines[0].speaker)

    def test_group_plan_cannot_drop_reorder_or_mix_speakers(self):
        from videodub.grouping import group_lines
        for groups in [[['u2','u1'],['u3'],['u4'],['u5']], [['u1','u2'],['u4'],['u5']],
                       [['u1','u2'],['u2','u3'],['u4'],['u5']]]:
            with self.assertRaises(ValueError):
                group_lines(self.lines, groups)
        changed = [self.lines[0], replace(self.lines[1], speaker='another'), *self.lines[2:]]
        with self.assertRaises(ValueError):
            group_lines(changed, [['u1','u2'],['u3'],['u4'],['u5']])

    def model(self):
        class TooFast(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                self.clips.append(text)
                wav(output, 96_000 if '甲段' in text else 28_800, 1024)
            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken
            def align(self, audio, text, language):
                self.last_text = text
                return super().align(audio, text, language)
            def transcribe(self, audio, language):
                return self.last_text
        return TooFast()

    def test_overspeed_recursively_merges_12_then_123_and_resynthesizes(self):
        from videodub.grouping import run_automerge, load_dubbing_lines
        original = (self.job/'segments.json').read_bytes()
        model = self.model()
        result = run_automerge(self.job, model, max_tempo=1.5)
        self.assertEqual([row.id for row in result], ['u1', 'u4', 'u5'])
        self.assertEqual(read_json(self.job/'dubbing_groups.json')['groups'], [['u1','u2','u3'],['u4'],['u5']])
        self.assertIn('甲段。 乙段。', model.clips)
        self.assertIn('甲段。 乙段。 丙段。', model.clips)
        self.assertTrue(all(row.tempo <= 1.5 for row in result))
        self.assertEqual((self.job/'segments.json').read_bytes(), original)
        self.assertEqual(load_dubbing_lines(self.job)[0].source_span, Span(0, 1_800_000))

    def short_model(self):
        class TooShort(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                self.clips.append(text)
                # The pair remains >200ms short at tempo .9; adding the third
                # cue fits. A 1s pair would already fit the allowed boundary gap.
                frames = (86_400 if '丙段' in text else 38_400 if '乙段' in text else 9_600) if '甲段' in text else 28_800
                wav(output, frames, 1024)
            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken
            def align(self, audio, text, language):
                self.last_text = text
                return super().align(audio, text, language)
            def transcribe(self, audio, language):
                return self.last_text
        return TooShort()

    def assert_short_groups(self, strict):
        from videodub.grouping import run_automerge
        original = (self.job / 'segments.json').read_bytes()
        result = run_automerge(self.job, self.short_model(), strict=strict)
        self.assertEqual(read_json(self.job / 'dubbing_groups.json')['groups'], [['u1', 'u2', 'u3'], ['u4'], ['u5']])
        self.assertEqual([row.id for row in result], ['u1', 'u4', 'u5'])
        self.assertTrue(all('best_effort' not in row.notes for row in result))
        self.assertTrue(all(.9 <= row.tempo <= 1.5 for row in result))
        self.assertEqual((self.job / 'segments.json').read_bytes(), original)

    def test_short_failed_group_merges_without_expanding_the_original_facts(self):
        self.assert_short_groups(strict=True)

    def test_short_best_effort_group_merges_in_normal_run(self):
        self.assert_short_groups(strict=False)

    def test_export_keeps_original_english_subtitles_and_seals_group_plan(self):
        from videodub.grouping import run_automerge
        from videodub.synthesis import export, ExportInputs
        from videodub.quality import audit
        model = self.model()
        run_automerge(self.job, model, max_tempo=1.5)
        inputs = ExportInputs.read(self.job)
        self.assertIn('dubbing_groups.json', dict(inputs.files()))
        output = export(self.job, model, inputs=inputs)
        observation = read_json(output/'alignment.json')
        self.assertEqual(len(observation['original_source']), 5)
        self.assertEqual(len(observation['source']), 3)
        self.assertEqual((output/'en.srt').read_text().count('-->'), 5)
        report = audit(self.job)
        self.assertTrue(all(report.technical.values()), report.errors)
        from videodub.cli import main
        with patch('videodub.cli._models', return_value=model):
            self.assertEqual(main(['--device', 'cpu', 'export', '--job', str(self.job)]), 0)
        self.assertIn('dubbing_groups.json', read_json(self.job/'attempt.json')['artifacts'])
        plan = read_json(self.job/'dubbing_groups.json')
        plan['groups'] = [['u1','u2'],['u3'],['u4'],['u5']]
        from videodub.project import write_json
        write_json(self.job/'dubbing_groups.json', plan)
        self.assertFalse(audit(self.job).technical['script_identity'])

    def test_last_group_can_merge_backwards_without_crossing_speakers(self):
        from videodub.grouping import merge_next
        joined = merge_next(self.job, 'u5')
        self.assertEqual(joined, ['u4', 'u5'])
        self.assertEqual(read_json(self.job/'dubbing_groups.json')['groups'][-1], ['u4','u5'])

    def test_export_snapshot_rejects_a_group_plan_added_after_capture(self):
        from videodub.synthesis import dub, ExportInputs
        from videodub.grouping import merge_next
        dub(self.lines, self.job, SynthFixture())
        inputs = ExportInputs.read(self.job)
        merge_next(self.job, 'u1')
        with self.assertRaises(ValueError):
            inputs.check_current(self.job)

    def test_group_plan_must_belong_to_this_source(self):
        from videodub.grouping import load_dubbing_lines
        from videodub.project import write_json
        write_json(self.job/'dubbing_groups.json', {'schema': 1, 'source_sha256': '0'*64,
                                                  'groups': [[line.id] for line in self.lines]})
        with self.assertRaises(ValueError):
            load_dubbing_lines(self.job)

    def test_strict_merge_recognizes_a_tiny_real_overspeed(self):
        from videodub.grouping import run_automerge
        lines = [replace(self.lines[i], source_span=Span(i*1_000_000, (i+1)*1_000_000)) for i in range(3)]
        save_lines(self.job, lines)
        class BarelyTooFast(SynthFixture):
            def synthesize(self, text, reference, ref_text, output, seed, max_new_tokens=2048):
                frames = 86_400 if '甲段' in text and '乙段' in text else 72_005 if '甲段' in text else 48_000
                wav(output, frames, 1024)
            def rewrite_for_window(self, line, target_units, **kwargs):
                return line.zh_spoken
        result = run_automerge(self.job, BarelyTooFast(), strict=True, max_tempo=1.5)
        self.assertEqual(read_json(self.job/'dubbing_groups.json')['groups'], [['u1','u2'],['u3']])
        self.assertTrue(all(item.tempo <= 1.5 for item in result))
