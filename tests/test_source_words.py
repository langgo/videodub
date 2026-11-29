from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from test_media import wav
from videodub.project import Turn, _references
from videodub.source_words import AlignedWord, _group_words, reconcile_source_words, restore_display, scan_source_words
from videodub.synthesis import _allows_local_reference
from videodub.timeline import Span


class ContextWordTests(TestCase):
    def test_same_word_at_same_start_uses_real_duration_instead_of_padding_duplicate(self):
        left = [AlignedWord('for', 890_000, 980_000), AlignedWord('short.', 980_000, 980_000)]
        right = [AlignedWord('for', 890_000, 980_000), AlignedWord('short.', 980_000, 1_200_000)]
        words, issues = reconcile_source_words([left, right], 2_000_000, core_us=1_000_000)
        self.assertEqual(words, right)
        self.assertEqual(issues, [])

    def test_long_utterance_splits_at_a_breath_before_a_sustained_clause(self):
        left = [AlignedWord('word', i * 1_000_000, (i + 1) * 1_000_000) for i in range(5)]
        left.append(AlignedWord('distributions,', 5_000_000, 5_600_000))
        right = [AlignedWord('and', 6_000_000, 6_240_000), AlignedWord('sometimes', 6_240_000, 7_040_000),
                 AlignedWord("you're", 7_040_000, 7_320_000), AlignedWord('comparing', 7_320_000, 8_480_000),
                 AlignedWord('them.', 8_480_000, 8_800_000)]
        same_speaker = [Turn('speaker', Span(0, 9_000_000))]
        self.assertEqual(_group_words([*left, *right], same_speaker), [left, right])
        # A pause in an enumeration is not a reason to create a tiny orphan cue.
        list_tail = [right[0], AlignedWord('B.', 6_240_000, 6_600_000)]
        self.assertEqual(_group_words([*left, *list_tail], same_speaker), [[*left, *list_tail]])

    def test_target_length_does_not_isolate_a_contiguous_sentence_tail(self):
        prefix = [AlignedWord('word', i * 1_000_000, (i + 1) * 1_000_000) for i in range(10)]
        tail = [AlignedWord('are', 10_000_000, 10_240_000), AlignedWord('from', 10_240_000, 10_400_000),
                AlignedWord('each', 10_400_000, 10_640_000), AlignedWord('other.', 10_640_000, 10_800_000)]
        following = AlignedWord('Next.', 10_880_000, 11_300_000)
        words = [*prefix, *tail, following]
        all_one = [Turn('speaker', Span(0, 11_300_000))]
        self.assertEqual(_group_words(words, all_one), [[*prefix, *tail], [following]])

        change = [Turn('first', Span(0, 10_000_000)), Turn('second', Span(10_000_000, 11_300_000))]
        self.assertEqual(_group_words(words, change), [prefix, tail, [following]])
        pause = [AlignedWord('Later.', 10_600_000, 10_800_000)]
        self.assertEqual(_group_words([*prefix, *pause], all_one), [prefix, pause])

    def test_short_dialogue_splits_reliable_speaker_switch_before_reference_selection(self):
        class Dialogue:
            def transcribe(self, clip):
                return "Hello. Goodbye."

            def align_words(self, clip, text, language):
                return [AlignedWord("Hello", 100_000, 450_000),
                        AlignedWord("Goodbye", 550_000, 1_000_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 57_600, 1000)
            turns = [Turn("alice", Span(0, 500_000)), Turn("bob", Span(500_000, 1_100_000))]
            lines, issues, excluded = scan_source_words(pcm, turns, Dialogue(), 1_200_000, root)
        self.assertEqual([(line.en, line.source_span, line.speaker) for line in lines], [
            ("Hello.", Span(100_000, 450_000), "alice"),
            ("Goodbye.", Span(550_000, 1_000_000), "bob"),
        ])
        self.assertEqual(issues, [])
        self.assertEqual(excluded, set())

    def test_word_crossing_speaker_switch_is_uncertain_and_cannot_be_a_clean_reference(self):
        class Dialogue:
            def transcribe(self, clip):
                return "Hello."

            def align_words(self, clip, text, language):
                return [AlignedWord("Hello", 100_000, 500_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 28_800, 1000)
            turns = [Turn("alice", Span(0, 300_000)), Turn("bob", Span(300_000, 600_000))]
            lines, issues, excluded = scan_source_words(pcm, turns, Dialogue(), 600_000, root)
        self.assertEqual([line.en for line in lines], ["Hello."])
        self.assertTrue(any(item["kind"] == "source_speaker_uncertain" for item in issues))
        self.assertEqual(excluded, {lines[0].id})

    def test_default_window_boundary_retains_word_when_both_centers_belong_to_other_window(self):
        class BoundaryJitter:
            def transcribe(self, clip):
                return "First bridge" if clip.stem == "context-0000" else "bridge next."

            def align_words(self, clip, text, language):
                if clip.stem == "context-0000":
                    return [AlignedWord("First", 10_800_000, 11_200_000),
                            AlignedWord("bridge", 11_880_000, 12_160_000)]
                return [AlignedWord("bridge", 880_000, 1_080_000),
                        AlignedWord("next", 1_400_000, 1_800_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 672_000, 1000)
            lines, issues, _ = scan_source_words(
                pcm, [Turn("s0", Span(10_700_000, 12_900_000))], BoundaryJitter(), 14_000_000, root)
        self.assertEqual(" ".join(line.en for line in lines), "First bridge next.")
        self.assertEqual(issues, [])

    def test_window_reconciliation_preserves_two_legitimate_repeated_words(self):
        class RepeatedWords:
            def transcribe(self, clip):
                return "go go."

            def align_words(self, clip, text, language):
                if clip.stem == "context-0000":
                    return [AlignedWord("go", 880_000, 1_020_000),
                            AlignedWord("go", 1_000_000, 1_140_000)]
                return [AlignedWord("go", 100_000, 250_000),
                        AlignedWord("go", 230_000, 360_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 96_000, 1000)
            lines, issues, _ = scan_source_words(
                pcm, [Turn("s0", Span(800_000, 1_400_000))], RepeatedWords(), 2_000_000, root,
                core_us=1_000_000, pad_us=200_000)
        self.assertEqual(" ".join(line.en for line in lines), "go go.")
        self.assertEqual(issues, [])

    def test_unmatched_padding_word_is_preserved_with_a_review_issue(self):
        class MissingInOwner:
            def transcribe(self, clip):
                return "First bridge" if clip.stem == "context-0000" else "next."

            def align_words(self, clip, text, language):
                if clip.stem == "context-0000":
                    return [AlignedWord("First", 650_000, 800_000),
                            AlignedWord("bridge", 980_000, 1_140_000)]
                return [AlignedWord("next", 380_000, 550_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 96_000, 1000)
            lines, issues, _ = scan_source_words(
                pcm, [Turn("s0", Span(600_000, 1_400_000))], MissingInOwner(), 2_000_000, root,
                core_us=1_000_000, pad_us=200_000)
        self.assertEqual(" ".join(line.en for line in lines), "First bridge next.")
        self.assertTrue(any(item["kind"] == "source_context_boundary_mismatch" for item in issues))

    def test_brief_overlap_does_not_collapse_distinct_repeated_words(self):
        class RepeatedWords:
            def transcribe(self, clip):
                return "go" if clip.stem == "context-0000" else "go."

            def align_words(self, clip, text, language):
                if clip.stem == "context-0000":
                    return [AlignedWord("go", 900_000, 1_010_000)]
                return [AlignedWord("go", 200_000, 310_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 96_000, 1000)
            lines, issues, _ = scan_source_words(
                pcm, [Turn("s0", Span(850_000, 1_150_000))], RepeatedWords(), 2_000_000, root,
                core_us=1_000_000, pad_us=200_000)
        self.assertEqual(" ".join(line.en for line in lines), "go go.")
        self.assertTrue(any(item["kind"] == "source_context_boundary_mismatch" for item in issues))

    def test_conflicting_window_text_is_reported_and_excluded_from_clean_references(self):
        class ConflictingWords:
            def transcribe(self, clip):
                return "bridge" if clip.stem == "context-0000" else "ridge."

            def align_words(self, clip, text, language):
                if clip.stem == "context-0000":
                    return [AlignedWord("bridge", 860_000, 1_040_000)]
                return [AlignedWord("ridge", 160_000, 340_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 96_000, 1000)
            lines, issues, excluded = scan_source_words(
                pcm, [Turn("s0", Span(800_000, 1_200_000))], ConflictingWords(), 2_000_000, root,
                core_us=1_000_000, pad_us=200_000)
        self.assertTrue(any(item["kind"] == "source_context_boundary_mismatch" for item in issues))
        self.assertEqual(excluded, {line.id for line in lines})

    def test_unmatched_word_contained_by_matched_word_disqualifies_reference(self):
        class BoundaryDisagreement:
            def transcribe(self, clip):
                return "Clean. We should keep moving forward." if clip.stem == "context-0000" else "forward forward."

            def align_words(self, clip, text, language):
                if clip.stem == "context-0000":
                    return [AlignedWord("Clean", 1_000_000, 3_200_000),
                            AlignedWord("We", 9_800_000, 10_100_000),
                            AlignedWord("should", 10_100_000, 10_500_000),
                            AlignedWord("keep", 10_500_000, 10_900_000),
                            AlignedWord("moving", 10_900_000, 11_600_000),
                            AlignedWord("forward", 11_600_000, 12_500_000)]
                return [AlignedWord("forward", 600_000, 1_080_000),
                        AlignedWord("forward", 1_080_000, 1_500_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "vocals.wav", 672_000, 1000)
            lines, issues, excluded = scan_source_words(
                pcm, [Turn("s0", Span(0, 14_000_000))], BoundaryDisagreement(), 14_000_000, root)
            clean, affected = lines
            self.assertEqual(affected.en, "We should keep moving forward. forward.")
            with self.subTest("review evidence"):
                self.assertEqual(issues, [{"kind": "source_context_boundary_mismatch",
                                           "span": {"start_us": 11_600_000, "end_us": 12_500_000},
                                           "contexts": [0, 1],
                                           "words": [{"text": "forward.", "start_us": 11_600_000, "end_us": 12_500_000},
                                                     {"text": "forward.", "start_us": 12_080_000, "end_us": 12_500_000}]}])
            with self.subTest("clean and global reference selection"):
                self.assertEqual(excluded, {affected.id})
                _, refs, _ = _references(root, lines, excluded)
                self.assertEqual([ref["line_id"] for ref in refs.values()], [clean.id])
            with self.subTest("utterance reference eligibility"):
                self.assertFalse(_allows_local_reference(affected, {"issues": issues}))
                self.assertTrue(_allows_local_reference(clean, {"issues": issues}))

    def test_batched_recognition_skips_cached_windows_and_keeps_single_alignment(self):
        class BatchContext:
            source_asr_batch_size = 4

            def __init__(self):
                self.batches, self.aligned = [], []

            def transcribe(self, clip):
                raise AssertionError(f"unexpected single recognition: {clip}")

            def transcribe_many(self, clips):
                self.batches.append([clip.stem for clip in clips])
                return ["New." for _ in clips]

            def align_words(self, clip, text, language):
                self.aligned.append((clip.stem, text, language))
                return [AlignedWord("New", 200_000, 850_000)]

        from videodub.project import write_json

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 144_000, 1000)
            cache = root / "context-v1-1000000-0"
            cache.mkdir()
            write_json(cache / "context-0001.json", {"window": {"start_us": 1_000_000, "end_us": 2_000_000},
                       "raw_text": "Cached.", "warnings": [],
                       "words": [{"text": "Cached.", "start_us": 1_200_000, "end_us": 1_850_000}]})
            models = BatchContext()
            lines, issues, _ = scan_source_words(pcm, [Turn("speaker", Span(0, 3_000_000))], models,
                                                  3_000_000, root, core_us=1_000_000, pad_us=0)
            self.assertEqual(models.batches, [["context-0000", "context-0002"]])
            self.assertEqual(models.aligned, [("context-0000", "New.", "English"),
                                               ("context-0002", "New.", "English")])
            self.assertEqual([line.en for line in lines], ["New.", "Cached.", "New."])
            self.assertEqual(issues, [])

    def test_failed_batch_retries_individually_without_losing_earlier_checkpoint(self):
        class FlakyContext:
            source_asr_batch_size = 2

            def __init__(self):
                self.batch_attempts = 0
                self.singles = []

            def transcribe_many(self, clips):
                self.batch_attempts += 1
                if self.batch_attempts == 1:
                    return ["Text." for _ in clips]
                raise RuntimeError("fixture backend rejected batch")

            def transcribe(self, clip):
                self.singles.append(clip.stem)
                return "Text."

            def align_words(self, clip, text, language):
                return [AlignedWord("Text", 200_000, 850_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 288_000, 1000)
            models = FlakyContext()
            with self.assertLogs("videodub.source_words", level="WARNING"):
                result = scan_source_words(pcm, [Turn("speaker", Span(0, 6_000_000))], models,
                                           6_000_000, root, core_us=1_000_000, pad_us=0)
            self.assertEqual(len(result[0]), 6)
            self.assertEqual(models.batch_attempts, 2)
            self.assertEqual(models.singles, [f"context-{i:04}" for i in range(2, 6)])
            self.assertEqual(len(list((root / "context-v1-1000000-0").glob("*.json"))), 6)

    def test_display_restores_original_punctuation_and_hyphenated_terminology(self):
        speech = [AlignedWord("KullbackLeibler", 0, 800_000), AlignedWord("divergence", 800_000, 1_200_000)]
        self.assertEqual([word.text for word in restore_display("Kullback-Leibler divergence.", speech)],
                         ["Kullback-Leibler", "divergence."])

    def test_overlap_owns_shared_word_once_and_keeps_zero_length_token(self):
        class LocalContext:
            def transcribe(self, clip):
                if clip.stem == "context-0000":
                    return "First bridge"
                return "bridge next step."

            def align_words(self, clip, text, language):
                if clip.stem == "context-0000":
                    return [AlignedWord("First", 200_000, 400_000), AlignedWord("bridge", 900_000, 1_100_000)]
                return [AlignedWord("bridge", 100_000, 300_000), AlignedWord("next", 320_000, 320_000),
                        AlignedWord("step", 330_000, 600_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 96_000, 1000)
            windows = [Turn("s0", Span(170_000, 850_000)), Turn("s1", Span(960_000, 1_030_000)),
                       Turn("s0", Span(1_020_000, 1_450_000))]
            lines, issues, _ = scan_source_words(pcm, windows, LocalContext(), 2_000_000, root,
                                                 core_us=1_000_000, pad_us=200_000)
        self.assertEqual([(line.en, line.source_span, line.speaker) for line in lines], [
            ("First bridge next step.", Span(200_000, 1_400_000), "s0"),
        ])
        self.assertFalse(any(item["kind"] == "source_speech_without_words" for item in issues))

    def test_missing_context_words_during_detected_speech_create_a_review_issue(self):
        class Context:
            def transcribe(self, clip):
                return "Some words." if clip.stem == "context-0000" else ""

            def align_words(self, clip, text, language):
                return [AlignedWord("Some", 200_000, 400_000), AlignedWord("words", 400_000, 700_000)]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = wav(root / "source.wav", 96_000, 1000)
            windows = [Turn("s0", Span(100_000, 750_000)), Turn("s1", Span(1_180_000, 1_930_000))]
            lines, issues, _ = scan_source_words(pcm, windows, Context(), 2_000_000, root,
                                                 core_us=1_000_000, pad_us=200_000)
        self.assertEqual([line.en for line in lines], ["Some words."])
        finding = next(item for item in issues if item["kind"] == "source_speech_without_words")
        self.assertEqual(finding["span"], {"start_us": 1_180_000, "end_us": 1_930_000})
