from unittest import TestCase

from videodub.project import Line
from videodub.timeline import Span
from videodub.timing_slack import fitting_window, safe_windows


class TimingSlackTests(TestCase):
    def test_long_cue_can_use_available_neighboring_gap_for_a_small_overrun(self):
        first = Line('one', 'a', Span(1_000_000, 3_000_000), 'A longer phrase.')
        second = Line('two', 'a', Span(3_180_000, 5_000_000), 'The next phrase.')
        limits = safe_windows([first, second], 5_000_000)
        limit = limits[first.id]
        self.assertEqual(limit, Span(900_000, 3_090_000))
        self.assertEqual(limits[second.id].start_us, limit.end_us)
        small = fitting_window(first.source_span, limit, 2_325_000, 1.15)
        self.assertGreater(small.end_us - small.start_us, 2_000_000)
        self.assertLessEqual(limit.start_us, small.start_us)
        self.assertLessEqual(small.end_us, limit.end_us)
        # Ordinary fits stay on the original cue and large ones cannot spill past the limit.
        self.assertEqual(fitting_window(first.source_span, limit, 2_250_000, 1.15), first.source_span)
        self.assertEqual(fitting_window(first.source_span, limit, 3_000_000, 1.15), first.source_span)

    def test_overlapping_cues_never_receive_additional_room(self):
        lines = [Line('a', 's0', Span(0, 2_000_000), 'One cue.'),
                 Line('b', 's1', Span(1_800_000, 4_000_000), 'Another cue.')]
        self.assertEqual(safe_windows(lines, 5_000_000), {line.id: line.source_span for line in lines})
