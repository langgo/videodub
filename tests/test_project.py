from dataclasses import replace
from pathlib import Path
from shutil import copyfile, which
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import wave

from test_media import ffmpeg, wav
from videodub.project import Line, Turn, fetch, load_lines, prepare, read_json, save_lines, translate
from videodub.timeline import Span


class LocalModels:
    identity = "fake-test-models"

    def separate(self, audio, vocals, background):
        copyfile(audio, vocals)
        wav(background, 144_000, 0)

    def diarize(self, audio):
        return [Turn("s0", Span(200_000, 1_100_000)), Turn("s1", Span(1_400_000, 2_700_000))]

    def transcribe(self, audio):
        return "We compare distributions."

    def align(self, audio, text, language):
        return Span(100_000, 700_000)

    def translate(self, text, *, before, after, glossary):
        return "我们比较这些分布。"


@skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg and FFprobe are required")
class PreparationTests(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = self.root / "source.mp4"
        self.job = self.root / "job"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=duration=3:size=160x90:rate=20",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
               "-c:v", "libx264", "-c:a", "aac", self.source)

    def test_prepare_uses_speaker_specific_timeline_and_retains_edits(self):
        models = LocalModels()
        lines = prepare(self.source, self.job, models)
        self.assertEqual([(line.speaker, line.source_span) for line in lines], [
            ("s0", Span(150_000, 750_000)), ("s1", Span(1_350_000, 1_950_000)),
        ])
        self.assertNotEqual(lines[0].ref_id, lines[1].ref_id)
        lines[0] = replace(lines[0], zh="手动翻译。", zh_spoken="手动翻译。")
        save_lines(self.job, lines)
        with patch.object(models, "transcribe", side_effect=AssertionError("should reuse preparation")):
            self.assertEqual(prepare(self.source, self.job, models), lines)
        self.assertEqual(load_lines(self.job), lines)
        self.assertTrue((self.job / "prepared" / "background.wav").is_file())

    def test_empty_asr_fails_without_creating_prepared_files(self):
        models = LocalModels()
        with patch.object(models, "transcribe", return_value=" "), self.assertRaisesRegex(ValueError, "transcript"):
            prepare(self.source, self.job, models)
        self.assertFalse((self.job / "source.json").exists())
        self.assertFalse((self.job / "prepared").exists())

    def test_retry_reuses_the_validated_stems_after_asr_failure(self):
        models = LocalModels()
        with patch.object(models, "transcribe", return_value=""), self.assertRaisesRegex(ValueError, "transcript"):
            prepare(self.source, self.job, models)
        with patch.object(models, "separate", side_effect=AssertionError("already separated")):
            lines = prepare(self.source, self.job, models)
        self.assertEqual(len(lines), 2)
        self.assertTrue((self.job / "prepared" / "background.wav").is_file())

    def test_alignment_retries_without_neighbor_audio_before_failing(self):
        class BoundaryRetry(LocalModels):
            def diarize(self, audio):
                return [Turn("s0", Span(500_000, 700_000))]

            def transcribe(self, audio):
                with wave.open(str(audio), "rb") as clip:
                    return "Correct turn." if clip.getnframes() == 9600 else "From the neighbor."

            def align(self, audio, text, language):
                return Span(40_000, 160_000) if text == "Correct turn." else Span(0, 100_000)

        line, = prepare(self.source, self.job, BoundaryRetry())
        self.assertEqual((line.en, line.source_span), ("Correct turn.", Span(540_000, 660_000)))

    def test_failure_records_both_actual_windows_without_publishing_an_incomplete_transcript(self):
        models = LocalModels()
        with patch.object(models, "transcribe", return_value=""), self.assertRaisesRegex(ValueError, "u00001"):
            prepare(self.source, self.job, models)
        diagnostic = read_json(self.job / "prepare-failure.json")
        self.assertEqual(diagnostic["id"], "u00001")
        self.assertEqual(diagnostic["turn"], {"start_us": 200_000, "end_us": 1_100_000})
        self.assertEqual([item["window"] for item in diagnostic["attempts"]], [
            {"start_us": 50_000, "end_us": 1_250_000}, {"start_us": 200_000, "end_us": 1_100_000},
        ])
        for window in diagnostic["attempts"]:
            self.assertTrue((self.job / window["clip"]).is_file())
        self.assertFalse((self.job / "segments.json").exists())

    def test_incomplete_background_fails(self):
        class MissingBackground(LocalModels):
            def separate(self, audio, vocals, background):
                copyfile(audio, vocals)
                wav(background, 4_800, 0)

        with self.assertRaisesRegex(ValueError, "background"):
            prepare(self.source, self.job, MissingBackground())
        self.assertFalse((self.job / "segments.json").exists())

    def test_speaker_overlap_is_recorded_and_not_used_as_reference(self):
        import json
        class Crosstalk(LocalModels):
            def diarize(self, audio):
                return [Turn("s0", Span(0, 1_100_000)), Turn("s1", Span(600_000, 1_700_000)),
                        Turn("s0", Span(1_900_000, 2_900_000))]

        lines = prepare(self.source, self.job, Crosstalk())
        self.assertEqual([line.speaker for line in lines], ["s0", "s1", "s0"])
        source = json.loads((self.job / "source.json").read_text())
        self.assertEqual(source["issues"][0]["kind"], "overlapping_speech")
        self.assertEqual(source["issues"][0]["span"], {"start_us": 600_000, "end_us": 1_100_000})
        self.assertEqual(source["references"][lines[0].ref_id]["line_id"], lines[2].id)
        # The overlapped line is never a reference itself; it borrows the voice it
        # overlaps most so that dubbing does not stop on a diarization artifact.
        lent = source["references"][lines[1].ref_id]
        self.assertEqual((lent["line_id"], lent["speaker"], lent["borrowed_from"]), (lines[2].id, "s1", "s0"))
        self.assertEqual(lent["path"], source["references"][lines[0].ref_id]["path"])
        self.assertIn({"kind": "borrowed_reference", "speaker": "s1", "from": "s0", "lines": [lines[1].id]},
                      source["issues"])

    def test_reuse_refuses_tampered_prepared_audio(self):
        prepare(self.source, self.job, LocalModels())
        (self.job / "prepared" / "vocals.wav").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "vocals.wav"):
            prepare(self.source, self.job, LocalModels())

    def test_batch_failure_never_drops_source_lines_from_the_saved_job(self):
        from videodub.cli import _translate_job

        original = prepare(self.source, self.job, LocalModels())[0]
        lines = [replace(original, id=f"c{i:02}", source_span=Span(i * 150_000, (i + 1) * 150_000),
                         en=f"Sentence {i}.") for i in range(18)]
        for failure_batch in (1, 2):
            for invalid_result in (False, True):
                with self.subTest(failure_batch=failure_batch, invalid_result=invalid_result):
                    class BatchTranslator(LocalModels):
                        translation_batch_size = 8
                        batches = 0

                        def translate_many(self, requests):
                            self.batches += 1
                            if self.batches == failure_batch:
                                if invalid_result:
                                    return []
                                raise RuntimeError("batch unavailable")
                            return ["<target>我们比较这些分布。</target>"] * len(requests)

                    save_lines(self.job, lines)
                    with self.assertLogs("videodub.project", level="WARNING"):
                        _translate_job(self.job, BatchTranslator())
                    saved = load_lines(self.job)
                    self.assertEqual([line.id for line in saved], [line.id for line in lines])
                    self.assertEqual([line.en for line in saved], [line.en for line in lines])
                    self.assertTrue(all(line.zh and line.zh_spoken for line in saved))
                    self.assertEqual(prepare(self.source, self.job, LocalModels()), saved)

    def test_legacy_contextual_timeline_is_checked_before_reuse_without_losing_edits(self):
        from test_background import Words
        from videodub.project import load_source, write_json

        model = Words()
        lines = prepare(self.source, self.job, model)
        lines[0] = replace(lines[0], zh="保留人工翻译。", zh_spoken="保留人工翻译。")
        save_lines(self.job, lines)
        manifest = load_source(self.job)
        original_script = (self.job / 'segments.json').read_bytes()
        for version in (None, 2):
            with self.subTest(version=version):
                legacy = dict(manifest)
                if version is None:
                    legacy.pop('source_timeline')
                else:
                    legacy['source_timeline'] = {'method': 'contextual', 'version': version}
                write_json(self.job / 'source.json', legacy)
                with self.assertRaisesRegex(ValueError, 'prepare'):
                    load_source(self.job)
                with patch.object(model, 'transcribe', side_effect=AssertionError('reuse raw word observations')), \
                        patch.object(model, 'align_words', side_effect=AssertionError('reuse raw word timings')), \
                        patch.object(model, 'diarize', side_effect=AssertionError('reuse diarization')):
                    self.assertEqual(prepare(self.source, self.job, model), lines)
                self.assertEqual((self.job / 'segments.json').read_bytes(), original_script)
                self.assertEqual(load_source(self.job)['source_timeline'], {'method': 'contextual', 'version': 6})

    def test_changed_legacy_timeline_is_preserved_and_cannot_be_silently_reused(self):
        from test_background import Words
        from videodub.project import load_source, write_json

        model = Words()
        lines = prepare(self.source, self.job, model)
        manifest = load_source(self.job)
        manifest.pop('source_timeline', None)
        write_json(self.job / 'source.json', manifest)
        save_lines(self.job, [replace(lines[0], en='Truncated source.', zh='已有人工译稿。')])
        old_script = (self.job / 'segments.json').read_bytes()
        old_source = (self.job / 'source.json').read_bytes()
        with self.assertRaisesRegex(ValueError, 'new.*--job'):
            prepare(self.source, self.job, model)
        self.assertEqual((self.job / 'segments.json').read_bytes(), old_script)
        self.assertEqual((self.job / 'source.json').read_bytes(), old_source)
        with self.assertRaisesRegex(ValueError, 'prepare'):
            load_source(self.job)


class TranslationTests(TestCase):
    def test_numeric_translation_failure_leaves_only_that_line_for_automatic_audio_recovery(self):
        from videodub.symbols import TranslationQualityError

        lines = [Line('a', 's', Span(0, 1_000_000), 'We have point point four plus point two.'),
                 Line('b', 's', Span(1_000_000, 2_000_000), 'We compare the results.')]
        class NumericFailure:
            def translate(self, text, **kwargs):
                if 'point' in text:
                    raise TranslationQualityError('ambiguous decimal in source transcription')
                return '比较结果。'
        result = translate(lines, NumericFailure())
        self.assertEqual(result[0].zh, '')
        self.assertEqual(result[0].en, lines[0].en)
        self.assertEqual(result[1].zh, '比较结果。')

    def test_literal_numeric_transcripts_receive_chinese_readings_without_a_model(self):
        lines = [Line(str(i), 's', Span(i * 500_000, (i + 1) * 500_000), text)
                 for i, text in enumerate(('1.956.', '.48', '71.', '0.', '-0.48'))]
        with patch.object(LocalModels, 'translate', side_effect=AssertionError('literal values need no translation model')):
            result = translate(lines, LocalModels())
        self.assertEqual([line.zh_spoken for line in result], ['一点九五六。', '零点四八。', '七十一。', '零。', '负零点四八。'])

    def test_short_decimals_in_prose_are_protected_without_treating_outline_points_as_numbers(self):
        from videodub.symbols import explicit_source_decimals, preserves_decimals

        self.assertEqual(explicit_source_decimals('And for the third case we get one point nine five six.'), ('1.956',))
        self.assertEqual(explicit_source_decimals('We have point one for A, point two for B.'), ('0.1', '0.2'))
        self.assertEqual(explicit_source_decimals('Point one: speak slowly.'), ())
        self.assertEqual(explicit_source_decimals('We get one point four.'), ('1.4',))
        self.assertEqual(explicit_source_decimals('We get one point four seventy one.'), ('1.471',))
        self.assertTrue(preserves_decimals('A 的概率是40%。', ('0.4',)))
        self.assertFalse(preserves_decimals('A 的概率是4%。', ('0.4',)))

    def test_repeated_digits_are_not_summed_as_a_cardinal_number(self):
        from videodub.symbols import number_utterance

        for source, value, spoken in [('one nine five six.', '1956', '一九五六。'),
                                      ('zero zero four zero', '0040', '零零四零。')]:
            result = number_utterance(source)
            self.assertEqual((result.value, result.spoken), (value, spoken))
        self.assertIsNone(number_utterance('twenty thirty.'))
        self.assertIsNone(number_utterance('one hundred hundred.'))
        self.assertEqual(number_utterance('one thousand twenty.').spoken, '一千零二十。')

    def test_symbol_only_sequences_keep_letters_and_do_not_import_context(self):
        lines = [Line("a", "s0", Span(0, 1_000_000), "B, C,"),
                 Line("b", "s0", Span(1_200_000, 2_000_000), "E, and then E."),
                 Line("c", "s0", Span(2_100_000, 2_800_000), "D.")]
        models = LocalModels()
        with patch.object(models, "translate", side_effect=AssertionError("literal labels do not need translation")):
            result = translate(lines, models)
        self.assertEqual([x.zh for x in result], ["B、C。", "E，然后是 E。", "D。"])
        self.assertEqual([x.zh_spoken for x in result], ["B，C。", "E，然后是 E。", "D。"])

    def test_unambiguous_spoken_decimal_is_not_sent_to_the_translator(self):
        line = Line('n', 's0', Span(0, 4_000_000), "It's point One zero zero zero zero zero zero one zero two four.")
        with patch.object(LocalModels, 'translate', side_effect=AssertionError('decimal must not be guessed')):
            result, = translate([line], LocalModels())
        self.assertEqual(result.zh, '是 0.10000001024。')
        self.assertEqual(result.zh_spoken, '是零点一零零零零零零一零二四。')

    def test_unambiguous_signed_decimal_requires_the_exact_sign(self):
        from videodub.symbols import explicit_source_decimals, preserves_decimals

        expected = explicit_source_decimals('Minus zero point four eight.')
        self.assertEqual(expected, ('-0.48',))
        self.assertTrue(preserves_decimals('负零点四八。', expected))
        self.assertFalse(preserves_decimals('零点四八。', expected))
        self.assertFalse(preserves_decimals('负零点四八。', ('0.48',)))
        self.assertEqual(explicit_source_decimals('Point one: speak slowly.'), ())

    def test_lowercase_diagram_labels_are_not_sent_to_the_translator(self):
        labels = [Line('a', 's0', Span(0, 400_000), 'b,'),
                  Line('b', 's0', Span(400_000, 800_000), 'b, c,')]
        with patch.object(LocalModels, 'translate', side_effect=AssertionError('diagram labels are literal')):
            rows = translate(labels, LocalModels())
        self.assertEqual([row.zh for row in rows], ['B。', 'B、C。'])

    def test_lowercase_labels_before_a_trailing_then_stay_letters(self):
        from videodub.symbols import letter_sequence

        # The speaker reads die results; "a" is a label, not the interjection 啊.
        lines = [Line('a', 's0', Span(0, 2_160_000), 'a, a, then'),
                 Line('b', 's0', Span(2_160_000, 2_600_000), 'a, then'),
                 Line('c', 's0', Span(2_600_000, 3_000_000), 'a b')]
        with patch.object(LocalModels, 'translate', return_value='啊，然后'):
            rows = translate(lines, LocalModels())
        self.assertEqual((rows[0].zh, rows[0].zh_spoken), ('A、A，然后', 'A，A，然后'))
        self.assertEqual([row.zh for row in rows[1:]], ['啊，然后'] * 2)
        self.assertIsNone(letter_sequence('A, then'))

    def test_spoken_integer_is_read_in_chinese_without_translation(self):
        from videodub.symbols import number_utterance

        line = Line('n', 's0', Span(0, 1_200_000), 'seventy one.')
        with patch.object(LocalModels, 'translate', side_effect=AssertionError('numbers are literal')):
            result, = translate([line], LocalModels())
        self.assertEqual((result.zh, result.zh_spoken), ('71。', '七十一。'))
        for source, display, spoken in (('one hundred and five.', '105。', '一百零五。'),
                                        ('one hundred ten.', '110。', '一百一十。'),
                                        ('two thousand ten.', '2010。', '两千零一十。'),
                                        ('one.', '1。', '一。')):
            reading = number_utterance(source)
            self.assertEqual((reading.display, reading.spoken), (display, spoken), source)
        self.assertIsNone(number_utterance('one more thing.'))

    def test_label_without_clean_speech_borrows_the_nearest_labelled_voice(self):
        from videodub.project import _references

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav(root / 'vocals.wav', 480_000, 1000)
            lines = [Line('u1', 'speaker-03', Span(0, 2_000_000), 'Clean line one.', '一。', '一。'),
                     Line('u2', 'speaker-04', Span(2_100_000, 3_100_000), 'zero four', '零四', '零四'),
                     Line('u3', 'speaker-03', Span(3_200_000, 5_000_000), 'Clean line two.', '二。', '二。')]
            # u2 overlapped another turn, so it is not a clean reference of its own.
            lent, refs, issues = _references(root, lines, {'u2'})
        self.assertEqual([line.ref_id for line in lent], ['ref-0001', 'ref-0002', 'ref-0001'])
        self.assertEqual((refs['ref-0002']['speaker'], refs['ref-0002']['borrowed_from'], refs['ref-0002']['path']),
                         ('speaker-04', 'speaker-03', 'refs/ref-0001.wav'))
        self.assertEqual(issues, [{'kind': 'borrowed_reference', 'speaker': 'speaker-04', 'from': 'speaker-03',
                                   'lines': ['u2']}])

    def test_overlong_short_cue_retries_without_copying_context(self):
        long = '统计学和机器学习会处理各种各样的概率分布。这里会讲比较分布的完整方法。'
        lines = [Line('a', 's0', Span(0, 2_000_000), 'How different two distributions', '两个分布', '两个分布'),
                 Line('b', 's0', Span(2_000_000, 2_800_000), 'are from each other.'),
                 Line('c', 's0', Span(2_800_000, 5_000_000), 'One useful way.', '一个有用的方法', '一个有用的方法')]
        calls = []

        class FragmentTranslator(LocalModels):
            def translate(self, text, *, before, after, glossary):
                calls.append((before, after))
                return long if before or after else '彼此有多不同。'

        rows = translate(lines, FragmentTranslator())
        self.assertEqual(rows[1].zh, '彼此有多不同。')
        self.assertEqual(calls[-1], ('', ''))
        self.assertEqual(rows[0], lines[0])
        self.assertEqual(rows[2], lines[2])

    def test_translate_preserves_ids_times_and_manual_translation(self):
        first = Line("a", "s0", Span(0, 900_000), "The KL divergence", "KL 散度", "K L 散度", "ref-s0")
        second = Line("b", "s0", Span(1_000_000, 2_000_000), "Compare distributions.", ref_id="ref-s0")
        observed = {}

        class ContextTranslator(LocalModels):
            def translate(self, text, *, before, after, glossary):
                observed[text] = (before, after, glossary)
                return "比较这些分布。"

        result = translate([first, second], ContextTranslator(), glossary={"KL divergence": "KL 散度"})
        self.assertEqual(result, [first, replace(second, zh="比较这些分布。", zh_spoken="比较这些分布。")])
        self.assertEqual(observed, {"Compare distributions.": ("The KL divergence", "", {"KL divergence": "KL 散度"})})

    def test_batched_translation_keeps_context_order_and_retries_only_malformed_rows(self):
        lines = [Line(f"c{i}", "s0", Span(i * 1_000_000, i * 1_000_000 + 500_000), f"Line {i}.") for i in range(5)]
        lines[2] = replace(lines[2], zh="已有译稿", zh_spoken="已有译稿")
        calls = []

        class BatchTranslator(LocalModels):
            translation_batch_size = 3

            def translate(self, text, *, before, after, glossary):
                # Like the real backend, the per-cue path returns already-unwrapped text.
                return "戊" if text == "Line 4." else text

            def translate_many(self, requests):
                calls.append([(r["text"], r["before"], r["after"]) for r in requests])
                # Every row is well-formed except "Line 4.", which must be retried on its own.
                return ["broken" if r["text"] == "Line 4." else f"<target>{name}</target>"
                        for r, name in zip(requests, ("甲", "乙", "丁"), strict=True)]

        model = BatchTranslator()
        result = translate(lines, model)
        self.assertEqual([x.zh for x in result], ["甲", "乙", "已有译稿", "丁", "戊"])
        self.assertEqual([x.id for x in result], [f"c{i}" for i in range(5)])
        # The pre-translated cue is skipped, so the only multi-row batch is c0,c1,c3; c4 is a single row.
        # Context is always the neighbouring English line, never its Chinese draft.
        self.assertEqual(calls, [[("Line 0.", "", "Line 1."), ("Line 1.", "Line 0.", "Line 2."),
                                  ("Line 3.", "Line 2.", "Line 4.")]])

    def test_batched_translation_falls_back_to_single_calls_when_batch_fails(self):
        lines = [Line(f"c{i}", "s0", Span(0, 1_000_000), f"Line {i}.") for i in range(3)]

        class FlakyTranslator(LocalModels):
            translation_batch_size = 8

            def translate_many(self, requests):
                raise RuntimeError("backend rejected the batch")

        model = FlakyTranslator()
        with self.assertLogs("videodub.project", level="WARNING"):
            result = translate(lines, model)
        self.assertEqual([x.zh for x in result], ["我们比较这些分布。"] * 3)

    def test_fetch_rejects_option_like_inputs_before_running_downloader(self):
        with TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "HTTPS"):
            fetch("--cookies=/not-a-url", Path(folder))
