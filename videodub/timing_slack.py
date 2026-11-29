"""在相邻非重叠句段的空白中划定安全时间窗。

不改变原时间轴；候选只能使用事先分配的空白，不能侵占邻句样本。
"""

from math import ceil
from typing import Iterable

from .project import Line
from .timeline import P95_LIMIT_US, Span

FIT_ROUNDING_BUFFER_US = 12_000


def safe_windows(lines: Iterable[Line], duration_us: int) -> dict[str, Span]:
    """把非重叠源句的相邻空白各分一半，避免扩展窗口新增样本争抢。"""
    ordered = sorted(lines, key=lambda item: (item.source_span.start_us, item.source_span.end_us, item.id))
    result = {}
    prior_end = 0
    for i, line in enumerate(ordered):
        span = line.source_span
        next_start = ordered[i + 1].source_span.start_us if i + 1 < len(ordered) else duration_us
        if prior_end <= span.start_us and span.end_us <= next_start:
            # Split unclaimed time at the midpoint so adjacent candidates can
            # never claim the same samples, regardless of their cue length.
            left = min(P95_LIMIT_US, (span.start_us - prior_end) // 2)
            right = min(P95_LIMIT_US, (next_start - span.end_us) // 2)
            result[line.id] = Span(span.start_us - left, span.end_us + right)
        else:
            result[line.id] = span
        prior_end = max(prior_end, span.end_us)
    return result


def fitting_window(source: Span, limit: Span, raw_speech_us: int, max_tempo: float) -> Span:
    """只在已划定的安全窗口内分配额外时长；空白不足时仍返回原时间窗。"""
    duration = source.end_us - source.start_us
    if raw_speech_us <= duration * max_tempo:
        return source
    available_left = source.start_us - limit.start_us
    available_right = limit.end_us - source.end_us
    additional = ceil(raw_speech_us / max_tempo) - duration
    if additional > available_left + available_right:
        return source
    additional = min(available_left + available_right, additional + FIT_ROUNDING_BUFFER_US)
    left = min(available_left, max(additional - available_right, additional // 2))
    return Span(source.start_us - left, source.end_us + additional - left)


def centered_lead(source: Span, placement: Span, audio_us: int) -> int:
    center = (source.start_us + source.end_us - audio_us) // 2
    return max(0, min(center - placement.start_us, placement.end_us - placement.start_us - audio_us))
