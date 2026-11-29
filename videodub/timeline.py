"""与模型无关的时间轴数据、字幕格式和起止误差检查。

_us 表示微秒；Span 描述半开区间 [start_us, end_us)。
字幕使用毫秒，对齐先按 ID 配对，再比较起点和终点。
"""

from dataclasses import dataclass
from typing import Iterable

P95_LIMIT_US = 100_000
MAX_LIMIT_US = 200_000


@dataclass(frozen=True)
class Span:
    """整数微秒的半开区间；时间原点由调用方决定，要求 start_us < end_us。"""
    start_us: int
    end_us: int

    def __post_init__(self) -> None:
        if (type(self.start_us) is not int or type(self.end_us) is not int
                or not 0 <= self.start_us < self.end_us):
            raise ValueError("span requires increasing non-negative integer microseconds")


@dataclass(frozen=True)
class Cue:
    """用于字幕或对齐的一条记录，ID 将源时间轴与成片观测对应起来。"""
    id: str
    span: Span
    text: str
    speaker: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("cue ID is required")
        if not isinstance(self.text, str) or not self.text.strip() or "\x00" in self.text:
            raise ValueError(f"cue {self.id!r} has invalid text")
        if not isinstance(self.span, Span) or not isinstance(self.speaker, str):
            raise ValueError(f"cue {self.id!r} has invalid span or speaker")


@dataclass(frozen=True)
class BoundaryDelta:
    """成片时间减源时间的有符号偏差；正值表示更晚，负值表示更早。"""
    id: str
    start_us: int
    end_us: int


@dataclass(frozen=True)
class AlignmentReport:
    passed: bool
    deltas: tuple[BoundaryDelta, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    speaker_mismatches: tuple[str, ...]
    start_p95_us: int | None
    end_p95_us: int | None
    start_max_us: int | None
    end_max_us: int | None


def _by_id(cues: Iterable[Cue]) -> dict[str, Cue]:
    indexed = {}
    for cue in cues:
        if cue.id in indexed:
            raise ValueError(f"duplicate cue ID {cue.id!r}")
        indexed[cue.id] = cue
    return indexed


def _srt_time(ms: int) -> str:
    seconds, millis = divmod(ms, 1_000)
    minutes, second = divmod(seconds, 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02d}:{minute:02d}:{second:02d},{millis:03d}"


def write_srt(cues: Iterable[Cue], duration_us: int) -> str:
    """排序后生成 SRT；微秒边界转换到毫秒，并拒绝越界或同说话人重叠。"""
    if type(duration_us) is not int or duration_us <= 0:
        raise ValueError("duration must be positive integer microseconds")
    ordered = sorted(_by_id(cues).values(), key=lambda c: (c.span.start_us, c.span.end_us, c.id))
    if not ordered:
        raise ValueError("cannot write subtitles with no cues")
    blocks = []
    speaker_end = {}
    for i, cue in enumerate(ordered, 1):
        start, end = cue.span.start_us, cue.span.end_us
        if end > duration_us:
            raise ValueError(f"cue {cue.id!r} extends beyond media duration")
        if start < speaker_end.get(cue.speaker, 0):
            raise ValueError(f"cue {cue.id!r} has a same-speaker overlap")
        speaker_end[cue.speaker] = end
        start_ms, end_ms = start // 1_000, min((end + 999) // 1_000, duration_us // 1_000)
        if start_ms >= end_ms:
            raise ValueError(f"cue {cue.id!r} cannot fit a millisecond time range")
        text = "\n".join(line.strip() for line in cue.text.splitlines() if line.strip())
        blocks.append(f"{i}\n{_srt_time(start_ms)} --> {_srt_time(end_ms)}\n{text}")
    return "\n\n".join(blocks) + "\n"


def _errors(values: Iterable[int]) -> tuple[int | None, int | None]:
    errors = sorted(abs(v) for v in values)
    if not errors:
        return None, None
    rank = (95 * len(errors) + 99) // 100
    return errors[rank - 1], errors[-1]


def check_alignment(source: Iterable[Cue], dubbed: Iterable[Cue]) -> AlignmentReport:
    """按 ID 对齐源/成片记录，再分别判断起点和终点的 P95 与最大绝对误差。"""
    orig, output = _by_id(source), _by_id(dubbed)
    missing = tuple(id_ for id_ in orig if id_ not in output)
    unexpected = tuple(id_ for id_ in output if id_ not in orig)
    paired = [(s, output[s.id]) for s in orig.values() if s.id in output]
    mismatches = tuple(s.id for s, d in paired if s.speaker != d.speaker)
    deltas = tuple(BoundaryDelta(s.id, d.span.start_us - s.span.start_us,
                                 d.span.end_us - s.span.end_us) for s, d in paired)
    start_p95, start_max = _errors(d.start_us for d in deltas)
    end_p95, end_max = _errors(d.end_us for d in deltas)
    passed = (not (missing or unexpected or mismatches)
              and start_p95 is not None and end_p95 is not None
              and start_max is not None and end_max is not None
              and max(start_p95, end_p95) <= P95_LIMIT_US
              and max(start_max, end_max) <= MAX_LIMIT_US)
    return AlignmentReport(passed, deltas, missing, unexpected, mismatches,
                           start_p95, end_p95, start_max, end_max)
