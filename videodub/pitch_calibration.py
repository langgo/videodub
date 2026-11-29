"""提出小幅音高调整，并检查音色和源语调是否退化。

基频以 Hz 表示，调整量以半音表示；不满足保护条件时保留原候选。
"""

from math import isfinite, log2
from pathlib import Path
import wave

from .media import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH, _check_wav
from .prosody import PitchProfile, contour_distance
from .timeline import P95_LIMIT_US

MAX_SHIFT_ST = 1.5
MIN_TRIGGER_ST = 0.75
MIN_IMPROVEMENT_ST = 0.25
MAX_CONTOUR_CHANGE_ST = 0.85
MAX_SOURCE_CONTOUR_REGRESSION_ST = 0.4
MAX_IDENTITY_REGRESSION = 0.04
MAX_ALIGNMENT_REGRESSION_US = 40_000


def median_error(source: PitchProfile, dubbed: PitchProfile) -> float:
    return abs(12 * log2(source.quantiles_hz[1] / dubbed.quantiles_hz[1]))


def proposal_steps(source: PitchProfile | None, dubbed: PitchProfile | None) -> tuple[float, ...]:
    if source is None or dubbed is None or contour_distance(source, dubbed) is None:
        return ()
    diff = 12 * log2(source.quantiles_hz[1] / dubbed.quantiles_hz[1])
    if abs(diff) < MIN_TRIGGER_ST:
        return ()
    bounded = min(MAX_SHIFT_ST, max(-MAX_SHIFT_ST, diff))
    return bounded / 2, bounded


def calibration_safe(source: PitchProfile, original: PitchProfile, corrected: PitchProfile,
                     voice_before: float | None, voice_after: float | None,
                     edges_before: tuple[int, int], edges_after: tuple[int, int]) -> bool:
    if voice_before is None or voice_after is None or not (isfinite(voice_before) and isfinite(voice_after)):
        return False
    shape_before = contour_distance(source, original)
    shape_after = contour_distance(source, corrected)
    shape_change = contour_distance(original, corrected)
    if shape_before is None or shape_after is None or shape_change is None:
        return False
    timing_limit = min(P95_LIMIT_US, max(map(abs, edges_before)) + MAX_ALIGNMENT_REGRESSION_US)
    return (median_error(source, original) - median_error(source, corrected) >= MIN_IMPROVEMENT_ST
            and shape_change <= MAX_CONTOUR_CHANGE_ST
            and shape_after <= shape_before + MAX_SOURCE_CONTOUR_REGRESSION_ST
            and voice_after >= voice_before - MAX_IDENTITY_REGRESSION
            and max(map(abs, edges_after)) <= timing_limit)


def shift_pitch(source: Path, dest: Path, steps: float) -> None:
    """Translate the median pitch while retaining duration, formants and pitch range."""
    import numpy as np
    import parselmouth
    from parselmouth.praat import call

    if not 0 < abs(steps) <= MAX_SHIFT_ST:
        raise ValueError("pitch correction must stay within the bounded semitone range")
    with wave.open(str(source), "rb") as audio:
        _check_wav(audio, source)
        count = audio.getnframes()
        samples = np.frombuffer(audio.readframes(count), dtype="<i2").reshape(-1, CHANNELS)
    if len(samples) != count or not count or not np.array_equal(samples[:, 0], samples[:, 1]):
        raise ValueError("pitch correction requires a complete dual-mono synthetic track")
    sound = parselmouth.Sound(samples[:, 0].astype(np.float64) / 32_768.0, sampling_frequency=SAMPLE_RATE)
    try:
        pitch = sound.to_pitch_ac(time_step=0.01, pitch_floor=65, pitch_ceiling=400)
        frequencies = pitch.selected_array["frequency"]
        voiced = frequencies[frequencies > 0]
        if len(voiced) < 10:
            raise ValueError("not enough voiced samples for pitch correction")
        target = float(np.median(voiced)) * 2 ** (steps / 12)
        if not 65 <= target <= 400:
            raise ValueError("pitch correction would leave the measured pitch band")
        result = call([sound, pitch], "Change gender", 1.0, target, 1.0, 1.0).values[0]
    except parselmouth.PraatError as exc:
        raise ValueError(f"Praat rejected pitch correction: {exc}") from exc
    if len(result) != count or not np.isfinite(result).all() or np.max(np.abs(result)) >= 32_767 / 32_768:
        raise ValueError("pitch correction changed duration or would clip")
    pcm = np.rint(result * 32_768).astype("<i2")
    with wave.open(str(dest), "wb") as audio:
        audio.setparams((CHANNELS, SAMPLE_WIDTH, SAMPLE_RATE, count, "NONE", "not compressed"))
        audio.writeframes(np.repeat(pcm[:, None], CHANNELS, axis=1).tobytes())
