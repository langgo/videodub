from dataclasses import asdict
from unittest import TestCase

from videodub.timeline import Cue, Span, check_alignment, write_srt


class SubtitleTests(TestCase):
    def test_srt_sorts_cues_and_respects_millisecond_and_hour_boundaries(self):
        self.assertEqual(
            write_srt([
                Cue("2", Span(3_601_000_499, 3_601_002_501), "KL 散度"),
                Cue("1", Span(2_999, 3_101), "Hello.\n\nWorld."),
            ], 3_601_002_789),
            "1\n00:00:00,002 --> 00:00:00,004\nHello.\nWorld.\n\n"
            "2\n01:00:01,000 --> 01:00:01,002\nKL 散度\n",
        )

    def test_rejects_invalid_spans(self):
        for start, end in [(-1, 2), (10, 10), (20, 10), (False, 10), (0.1, 10)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Span(start, end)

    def test_rejects_duplicate_and_empty_cues_and_overshoots(self):
        cue = Cue("a", Span(0, 1_000), "Hello")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            write_srt([cue, cue], 5_000)
        with self.assertRaisesRegex(ValueError, "text"):
            Cue("b", Span(0, 1_000), " \n")
        with self.assertRaisesRegex(ValueError, "duration"):
            write_srt([cue], 999)
        with self.assertRaisesRegex(ValueError, "millisecond"):
            write_srt([Cue("b", Span(1_100, 1_900), "时长")], 1_900)

    def test_overlap_between_different_speakers_keeps_both_boundaries(self):
        a = Cue("a", Span(0, 1_005_000), "One", "speaker-1")
        b = Cue("b", Span(604_000, 1_802_000), "Two", "speaker-2")
        self.assertIn("00:00:00,604 --> 00:00:01,802", write_srt([a, b], 2_000_000))
        with self.assertRaisesRegex(ValueError, "overlap"):
            write_srt([a, Cue("b", b.span, "Two", "speaker-1")], 2_000_000)


class AlignmentTests(TestCase):
    def test_start_and_end_statistics_measure_signed_offsets_separately(self):
        report = check_alignment(
            [Cue("a", Span(200_000, 3_000_000), "Today", "speaker-1")],
            [Cue("a", Span(100_000, 3_100_000), "今天", "speaker-1")],
        )
        self.assertTrue(report.passed)
        self.assertEqual((report.start_p95_us, report.end_p95_us), (100_000, 100_000))
        self.assertEqual(asdict(report)["deltas"][0], {
            "id": "a", "start_us": -100_000, "end_us": 100_000,
        })

    def test_one_late_end_fails_even_when_p95_and_all_starts_pass(self):
        source = [Cue(str(i), Span(i * 200_000, i * 200_000 + 100_000), "a") for i in range(20)]
        dubbed = [*source[:-1], Cue("19", Span(3_800_000, 4_100_001), "甲")]
        report = check_alignment(source, dubbed)
        self.assertFalse(report.passed)
        self.assertEqual((report.start_p95_us, report.end_p95_us, report.end_max_us), (0, 0, 200_001))

    def test_consistently_late_start_fails_p95_without_exceeding_max(self):
        s = Cue("a", Span(100_000, 2_000_000), "Today")
        d = Cue("a", Span(215_000, 2_000_000), "今天")
        report = check_alignment([s], [d])
        self.assertFalse(report.passed)
        self.assertEqual(report.start_max_us, 115_000)

    def test_missing_extra_and_wrong_speaker_are_distinguished(self):
        span = Span(0, 1_000)
        report = check_alignment(
            [Cue("a", span, "A", "speaker-1"), Cue("b", span, "B", "speaker-2")],
            [Cue("a", span, "甲", "speaker-3"), Cue("c", span, "丙", "speaker-2")],
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.missing, ("b",))
        self.assertEqual(report.unexpected, ("c",))
        self.assertEqual(report.speaker_mismatches, ("a",))

    def test_empty_tracks_cannot_pass(self):
        self.assertFalse(check_alignment([], []).passed)
