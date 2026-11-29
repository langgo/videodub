"""在候选阶段模拟最终 AAC 混音，测量真实发声起止。

裸 WAV 的边界不等于混音、编码后的边界；这里用于提前发现偏移。
"""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from .media import AAC_AUDIO_ARGS, SAMPLE_RATE, AudioPlacement, _ffmpeg, _sample, _wav_length, render_audio
from .project import slice_pcm
from .timeline import P95_LIMIT_US, Cue, Span

OBSERVATION_PAD_US = 60_000
AAC_FRAME_SAMPLES = 1024
AAC_CONTEXT_FRAMES = 4


def _us(samples: int) -> int:
    return round(Fraction(samples * 1_000_000, SAMPLE_RATE))


def preferred_shift(start_error: int, end_error: int, lead: int, max_lead: int) -> int | None:
    low = max(-lead, -P95_LIMIT_US - start_error, -P95_LIMIT_US - end_error)
    high = min(max_lead - lead, P95_LIMIT_US - start_error, P95_LIMIT_US - end_error)
    if low > high:
        return None
    return min(high, max(low, round(-(start_error + end_error) / 2)))


def mixed_boundaries(placement: AudioPlacement, expected: Span, background: Path,
                     align: Callable[[Path, str, str], Span], scratch: Path) -> tuple[int, int]:
    cue = placement.cue
    total = _wav_length(background)
    pad = _sample(OBSERVATION_PAD_US)
    start = max(0, _sample(cue.span.start_us) - pad)
    end = min(total, _sample(cue.span.end_us) + pad)
    first = max(0, (start // AAC_FRAME_SAMPLES - AAC_CONTEXT_FRAMES) * AAC_FRAME_SAMPLES)
    last = min(total, ((end + AAC_FRAME_SAMPLES - 1) // AAC_FRAME_SAMPLES + AAC_CONTEXT_FRAMES) * AAC_FRAME_SAMPLES)
    with TemporaryDirectory(prefix=".mix-check-", dir=scratch) as folder:
        root = Path(folder)
        bed, mixed = root / "background.wav", root / "mix.wav"
        encoded, decoded = root / "mix.m4a", root / "decoded.wav"
        slice_pcm(background, Span(_us(first), _us(last)), bed)
        voice_start = _sample(cue.span.start_us) - first
        voice_end = voice_start + _wav_length(placement.pcm)
        local = AudioPlacement(Cue(cue.id, Span(_us(voice_start), _us(voice_end)), cue.text, cue.speaker), placement.pcm)
        render_audio([local], duration_us=_us(last - first), background=bed, dest=mixed)
        _ffmpeg("-i", mixed, *AAC_AUDIO_ARGS, encoded)
        # FFmpeg can expose encoder padding on the final packet. Remove only samples beyond the clip timeline.
        _ffmpeg("-i", encoded, "-af", f"atrim=end_sample={last - first}", "-c:a", "pcm_s16le", decoded)
        if _wav_length(decoded) != last - first:
            raise ValueError("AAC read-back length does not match the candidate preview")
        observation = root / "preview-observation.wav"
        slice_pcm(decoded, Span(_us(start - first), _us(end - first)), observation)
        actual = align(observation, cue.text, "Chinese")
        if actual.end_us > _us(end - start):
            raise ValueError("AAC read-back alignment exceeds the candidate preview window")
    origin = _us(start)
    return origin + actual.start_us - expected.start_us, origin + actual.end_us - expected.end_us
