"""提取基频和粗略语调轮廓，供候选排序与音高校正使用。

Hz 是基频单位，st 是相对半音；这些特征不能直接评判中文声调或自然度。
"""

from dataclasses import dataclass
from math import log2, sqrt
from pathlib import Path
from subprocess import run


@dataclass(frozen=True)
class PitchProfile:
    """quantiles_hz 是基频的10/50/90分位值；contour_st 是五段相对半音轮廓。

    缺乏可信有声数据的分段记为 None，不填成零。
    """
    quantiles_hz: tuple[float, float, float]
    contour_st: tuple[float | None, ...]


def contour_distance(source: PitchProfile | None, dubbed: PitchProfile | None) -> float | None:
    if source is None or dubbed is None:
        return None
    differences = [(a - b) ** 2 for a, b in zip(source.contour_st, dubbed.contour_st, strict=True)
                   if a is not None and b is not None]
    return sqrt(sum(differences) / len(differences)) if len(differences) >= 3 else None


def mono_samples(audio: Path, rate: int):
    import numpy as np

    result = run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(rate),
                  "-f", "f32le", "-"], capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype="<f4").copy()


def pitch_profile(audio: Path) -> PitchProfile | None:
    """估计有声基频和粗略相对运动；不能直接用来判定普通话声调是否正确。"""
    import numpy as np

    rate = 8_000
    waveform = mono_samples(audio, rate)
    points = []
    lo, hi = rate // 400, rate // 65
    window = rate // 20
    for start in range(0, len(waveform) - window + 1, rate // 40):
        frame = waveform[start:start + window].astype(np.float64)
        frame -= frame.mean()
        energy = np.dot(frame, frame)
        if energy < window * 0.003 ** 2:
            continue
        lag = np.arange(lo, hi + 1)
        cumsum = np.concatenate(([0.0], np.cumsum(frame * frame)))
        norms = np.sqrt(cumsum[window - lag] * (cumsum[-1] - cumsum[lag]))
        corr = np.correlate(frame, frame, mode="full")[window - 1 + lag] / np.maximum(norms, 1e-12)
        peaks = np.nonzero((corr[1:-1] > corr[:-2]) & (corr[1:-1] >= corr[2:]))[0] + 1
        if not len(peaks):
            continue
        cutoff = max(0.66, 0.92 * float(np.max(corr[peaks])))
        peaks = peaks[corr[peaks] >= cutoff]
        if len(peaks):
            points.append((start, rate / int(lag[peaks[0]])))
    if len(points) < 3:
        return None
    quantiles = tuple(float(value) for value in np.percentile([hz for _, hz in points], (10, 50, 90)))
    floor, span = points[0][0], points[-1][0] - points[0][0] + 1
    bins = [[] for _ in range(5)]
    for position, hz in points:
        bins[(position - floor) * len(bins) // span].append(hz)
    contour = tuple(12 * log2(float(np.median(values)) / quantiles[1]) if len(values) >= 3 else None
                    for values in bins)
    return PitchProfile(quantiles, contour)


def pitch_hz(audio: Path) -> tuple[float, float, float] | None:
    profile = pitch_profile(audio)
    return profile.quantiles_hz if profile is not None else None
