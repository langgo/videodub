"""在源对白时间范围内抑制残留人声，生成候选背景音。

非对白范围保持原样；频谱处理后的对白范围使用淡入淡出过渡。
这是背景候选构建，不是“英文必然全部去除”的质量证明。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import wave

from .media import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH, _check_wav, _output, _sample
from .timeline import Span

LEAD_US = 80_000
TAIL_US = 120_000
FADE_SAMPLES = 960
CORE_SAMPLES = 12 * SAMPLE_RATE
CONTEXT_SAMPLES = SAMPLE_RATE // 2


@dataclass(frozen=True)
class BedEvidence:
    samples: int
    untouched_frames: int
    dialogue_ranges: int


def _regions(windows: Iterable[Span], frames: int) -> list[tuple[int, int]]:
    widths = sorted((max(0, _sample(s.start_us - LEAD_US)), min(frames, _sample(s.end_us + TAIL_US)))
                    for s in windows)
    regions: list[tuple[int, int]] = []
    for first, last in widths:
        if last <= first:
            continue
        if regions and first <= regions[-1][1]:
            regions[-1] = regions[-1][0], max(regions[-1][1], last)
        else:
            regions.append((first, last))
    return regions


def _read(audio: wave.Wave_read, start: int, count: int):
    import numpy as np

    audio.setpos(start)
    frames = np.frombuffer(audio.readframes(count), dtype="<i2").reshape(-1, CHANNELS)
    if len(frames) != count:
        raise ValueError("truncated PCM samples while building the dialogue bed")
    return frames


def _suppress(original, speech):
    import numpy as np
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import istft, stft

    length = len(original)
    block, overlap = 960, 720
    if length < block:
        padding = [(0, block - length), (0, 0)]
        original, speech = np.pad(original, padding), np.pad(speech, padding)
    result = []
    for raw, voice in zip(original.T, speech.T, strict=True):
        _, _, s = stft(voice, fs=SAMPLE_RATE, nperseg=block, noverlap=overlap)
        _, _, r = stft(raw - voice, fs=SAMPLE_RATE, nperseg=block, noverlap=overlap)
        voice_power = uniform_filter1d(np.abs(s) ** 2, size=9, axis=1)
        residual_power = uniform_filter1d(np.abs(r) ** 2, size=9, axis=1)
        cross = uniform_filter1d(r * s.conj(), size=9, axis=1)
        coherence = np.clip(np.abs(cross) ** 2 / np.maximum(voice_power * residual_power, 1e-18), 0, 1)
        strength = np.clip((coherence - 0.12) / 0.50, 0, 1) * (voice_power > residual_power * 0.15)
        masked = r * (1 - 0.997 * strength) ** 2
        result.append(istft(masked, fs=SAMPLE_RATE, nperseg=block, noverlap=overlap)[1][:length])
    return np.stack(result, axis=1)


def build_dialogue_bed(source: Path, speech: Path, words: Iterable[Span], dest: Path) -> BedEvidence:
    """仅在源对白范围构建候选背景，非对白样本保持原样，并记录处理范围证据。"""
    import numpy as np

    with wave.open(str(source), "rb") as original, wave.open(str(speech), "rb") as foreground:
        _check_wav(original, source)
        _check_wav(foreground, speech)
        length = original.getnframes()
        if not length or foreground.getnframes() != length:
            raise ValueError("speech and source must have the same non-empty sample timeline")
        regions = _regions(words, length)
        unchanged = 0
        with _output(dest) as temp, wave.open(str(temp), "wb") as output:
            output.setparams((CHANNELS, SAMPLE_WIDTH, SAMPLE_RATE, length, "NONE", "not compressed"))
            for start in range(0, length, CORE_SAMPLES):
                stop = min(length, start + CORE_SAMPLES)
                alpha = np.zeros(stop - start)
                for first, last in regions:
                    if first >= stop:
                        break
                    if last <= start:
                        continue
                    lo, hi = max(first, start), min(last, stop)
                    indices = np.arange(lo, hi)
                    fade = min(FADE_SAMPLES, (last - first) // 2)
                    if fade > 0:
                        alpha[lo - start:hi - start] = np.clip(np.minimum(indices - first, last - 1 - indices) / fade, 0, 1)
                    else:
                        alpha[lo - start:hi - start] = 1
                protected = alpha == 0
                unchanged += int(np.count_nonzero(protected))
                if protected.all():
                    output.writeframesraw(_read(original, start, stop - start).tobytes())
                    continue
                first, last = max(0, start - CONTEXT_SAMPLES), min(length, stop + CONTEXT_SAMPLES)
                raw = _read(original, first, last - first).astype(np.float64) / 32_768
                voice = _read(foreground, first, last - first).astype(np.float64) / 32_768
                bounds = slice(start - first, stop - first)
                residual = _suppress(raw, voice)[bounds]
                result = np.rint(32_768 * ((1 - alpha[:, None]) * raw[bounds] + alpha[:, None] * residual))
                if not np.isfinite(result).all() or np.max(result) > 32_767 or np.min(result) < -32_768:
                    raise ValueError("dialogue bed would clip")
                output.writeframesraw(result.astype("<i2").tobytes())
    return BedEvidence(length, unchanged, len(regions))
