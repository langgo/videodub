"""中文配音的核心调度、候选恢复、缓存与导出。

建议阅读顺序：DubbingResult → _fit → _render_line → dub → ExportInputs → export。
dub 为当前句段/配音组生成音频；grouping 在外层决定是否扩大分组。
内部时间用微秒，音频处理用 PCM 帧；缓存版本与生成种子版本独立维护。
"""

from dataclasses import asdict, dataclass, replace
from contextlib import contextmanager
from hashlib import sha256
from math import isfinite, log2
from pathlib import Path
from statistics import median
from shutil import copyfile, rmtree
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from typing import Callable, Protocol, Sequence
from uuid import uuid4
import json
import re
import unicodedata
import wave

from .media import (CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH, AudioPlacement, _ffmpeg, _read_pcm, _sample, _wav_length,
                    extract_audio, mux, render_audio)
from .mix_preview import OBSERVATION_PAD_US, mixed_boundaries, preferred_shift as _preferred_shift
from .pitch_calibration import (
    MAX_IDENTITY_REGRESSION, MAX_SOURCE_CONTOUR_REGRESSION_ST,
    calibration_safe, median_error, proposal_steps, shift_pitch,
)
from .project import Line, _checked_path, digest, load_lines, load_source, read_json, slice_pcm, write_json
from .pronunciation import PronunciationLexicon
from .prosody import PitchProfile, contour_distance
from .progress import activity, issue_reason, progress
from .symbols import (canonical_numbers, decimal_utterance, explicit_source_decimals, letter_sequence, number_utterance,
                      DecimalReading, numeric_list_reading, numeric_list_values,
                      preserves_decimals, preserves_letters, preserves_number)
from .timeline import P95_LIMIT_US, MAX_LIMIT_US, Cue, Span, check_alignment, write_srt
from .timing_slack import centered_lead, fitting_window, safe_windows
from .tts_process import VoiceFrameBudgetError, frame_budget, retryable_runtime_issue
from .readback_text import compare_readback, compare_readback_variants, punctuation_only
from .grouping import GROUPS_FILE, group_lines, read_group_data

# tempo 是对原生 TTS 音频的变速倍率，不是中文的每秒字数。
MIN_TEMPO = 0.90
PREFERRED_MAX_TEMPO = 1.15
MAX_TEMPO = 1.50
CACHE_VERSION = 6  # Retire duration expansions made before the source-only text policy.
FAILURE_KEY_VERSION = "failure-v7"  # Immutable pause plans replace unconstrained punctuation rewriting.
RETRANSLATION_VERSION = 7
QUALITY_RECOVERY_VERSION = 'quality-recovery-v7'
# 缓存策略升级与随机种子分开：同一原稿的初始候选不用随缓存版本改变。
SYNTHESIS_SEED_VERSION = 3
CAPPED_SHORTEN_FRACTIONS = (0.90, 0.82, 0.75, 0.67)
MIN_STYLE_REFERENCE_US = 2_000_000
MAX_STYLE_REFERENCE_US = 12_000_000
MAX_REFERENCE_PITCH_REGRESSION_ST = 1.0
# Speech shorter than its window is slowed (never below MIN_TEMPO) so that each
# inserted pause stays comfortable; a longer pause means the text should change.
COMFORTABLE_PAUSE_US = 600_000
MAX_PAUSE_US = 1_500_000
PAUSE_MARKS = "，。！？；：,.!?;:…—"
ALIGNER_FRAME_US = 80_000


class DubbingError(ValueError):
    """本轮仍有句段未解决；issues 按 ID 记录原因，供外层合段和续跑使用。"""
    def __init__(self, issues: dict[str, str], *, remaining=False):
        self.issues = dict(issues)
        self.remaining = remaining
        super().__init__("dubbing unresolved: " + "; ".join(f"{id_}: {issue}" for id_, issue in issues.items()))


class _TempoError(ValueError):
    """原生语音无法在指定语速范围内适配；ratio 保留精确值供外层判断。"""
    def __init__(self, ratio: float, max_tempo: float = PREFERRED_MAX_TEMPO):
        self.ratio = ratio
        super().__init__(f"tempo {ratio:.17g} cannot fit at bounded speed [{MIN_TEMPO}, {max_tempo}]")


class _CandidateFitError(ValueError):
    """候选尝试未成功，携带实测时长及可选最佳候选，供下一层恢复决策。"""
    def __init__(self, message: str, measured: list[tuple[str, float]], fallback: dict | None = None):
        self.measured = tuple(measured)
        self.fallback = fallback
        super().__init__(message)


class _ContentMismatch(ValueError):
    pass


@contextmanager
def _prefetched_candidates(models, requests, *, timing_reference: Path | None = None, full_text: bool = False):
    def serial(index):
        request = requests[index]
        if full_text:
            models.synthesize_with_full_text(*request[:4], seed=request[4], max_new_tokens=request[5])
        elif timing_reference is None:
            models.synthesize(*request[:4], seed=request[4], max_new_tokens=request[5])
        else:
            models.synthesize_with_timing_reference(*request, timing_reference=timing_reference)

    prefetch = getattr(models, "prefetch_synthesis", None)
    if not full_text and timing_reference is None and callable(prefetch):
        with prefetch(requests) as futures:
            yield serial if futures is None else lambda index: futures[index].result()
    else:
        yield serial


class DubbingModels(Protocol):
    """配音需要的模型接口；完整文本和预取等可选能力在调用处另行检查。"""
    voice_identity: str

    def synthesize(self, text: str, reference: Path, ref_text: str, output: Path, seed: int,
                   max_new_tokens: int = 2048) -> None: ...
    def rewrite_for_window(self, line: Line, target_units: int, *, direction: str, attempt: int) -> str: ...
    def align(self, audio: Path, text: str, language: str) -> Span: ...
    def align_words(self, audio: Path, text: str, language: str) -> Sequence: ...
    def transcribe(self, audio: Path, language: str) -> str: ...
    def pitch_profile(self, audio: Path) -> PitchProfile | None: ...
    def voice_similarity(self, ref_audio: Path, candidate: Path) -> float | None: ...


@dataclass(frozen=True)
class DubbingResult:
    """一份已保存、可按指纹复核的配音结果。

    text/spoken 是字幕稿和朗读稿；pcm 是相对任务目录的音频路径。
    tempo 是对原生合成音频的变速倍率，duration_us 是实际音频时长。
    notes/deviation 保留恢复方式或偏差，不能把最佳候选当作质量通过。
    """
    id: str
    key: str
    pcm: str
    pcm_sha256: str
    # 字幕/朗读文本与实际送给模型的 tts_input 分开，避免把同音提示写入字幕。
    text: str
    spoken: str
    ref_id: str
    tempo: float
    candidate: int
    duration_us: int
    source_pitch_hz: tuple[float, float, float] | None
    dubbed_pitch_hz: tuple[float, float, float] | None
    voice_similarity: float | None
    notes: tuple[str, ...]
    rewrite_target_units: int | None = None
    source_tempo_before_rewrite: float | None = None
    leading_hold_us: int = 0
    preview_start_delta_us: int | None = None
    preview_end_delta_us: int | None = None
    style_reference: str = "speaker"
    style_reference_sha256: str | None = None
    source_contour_st: tuple[float | None, ...] | None = None
    dubbed_contour_st: tuple[float | None, ...] | None = None
    contour_distance_st: float | None = None
    reference_trials: tuple[dict, ...] = ()
    pitch_calibration: dict | None = None
    placement_window: Span | None = None
    tts_input: str | None = None
    pronunciation_hits: tuple[dict, ...] = ()
    pauses: dict | None = None
    deviation: dict | None = None
    reference_tempo: float | None = None
    # 记录上限切换恢复缓存的来源，不应按当前调用的上限猜测旧缓存键。
    tempo_recovery_cap: float | None = None


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _key(value: object) -> str:
    return sha256(_canonical(value).encode()).hexdigest()


def _reference(line: Line, manifest: dict, job: Path) -> tuple[Path, str, str]:
    ref = manifest["references"].get(line.ref_id)
    if ref is None or ref["speaker"] != line.speaker:
        raise ValueError(f"no verified speaker reference for {line.id}")
    return _checked_path(job / "prepared", ref["path"]), ref["text"], manifest["assets"][ref["path"]]


def _allows_local_reference(line: Line, manifest: dict) -> bool:
    width = line.source_span.end_us - line.source_span.start_us
    if not MIN_STYLE_REFERENCE_US <= width <= MAX_STYLE_REFERENCE_US:
        return False
    for item in manifest["issues"]:
        if item.get("kind") not in ("overlapping_speech", "source_speaker_uncertain",
                                    "source_context_boundary_mismatch"):
            continue
        if line.id in item.get("lines", ()):
            return False
        span = item.get("span")
        if span and max(span["start_us"], line.source_span.start_us) < min(span["end_us"], line.source_span.end_us):
            return False
    return True


def _line_key(line: Line, manifest: dict, job: Path, backend: str, *, version: int = CACHE_VERSION) -> str:
    """由当前稿件、参考音和模型身份派生内容键。

    缓存键使用当前缓存版本；生成 seed 另传固定种子版本。
    两者分开，避免只升级缓存策略就改变原始候选的随机序列。
    """
    _, text, ref_hash = _reference(line, manifest, job)
    stems = manifest["assets"]
    factors = [version, backend, asdict(line), text, ref_hash, stems["vocals.wav"], stems["background.wav"],
               _allows_local_reference(line, manifest)]
    if version == CACHE_VERSION and (reading := decimal_utterance(line.en)) is not None and not all(
            preserves_decimals(draft, (reading.value,)) for draft in (line.zh, line.zh_spoken)):
        factors.append("literal-decimal-v1")
    if version == CACHE_VERSION and (reading := number_utterance(line.en)) is not None and not all(
            preserves_number(draft, reading) for draft in (line.zh, line.zh_spoken)):
        factors.append("literal-number-v1")
    return _key(factors)


def _slack_key(base: str, limit: Span) -> str:
    return _key([base, "timing-slack-v1", asdict(limit)])


def _strict_recovery_key(base: str) -> str:
    return _key([base, "strict-recovery-v1"])


def _tempo_recovery_key(base: str, cap: float) -> str:
    return _key([base, 'tempo-policy-recovery-v1', cap])


def _full_text_key(base: str) -> str:
    return _key([base, 'full-text-quality-v1'])


def _read_result(job: Path, key: str) -> DubbingResult | None:
    path = job / "dubs" / key / "result.json"
    if not path.is_file():
        return None
    data = read_json(path)
    if data["key"] != key or data["pcm"] != f"dubs/{key}/voice.wav":
        raise ValueError("cached dubbing result disagrees with its key")
    audio = _checked_path(job, data["pcm"])
    if not audio.is_file() or digest(audio) != data["pcm_sha256"]:
        raise ValueError(f"cached voice has changed: {data['id']}")
    for attr in ("source_pitch_hz", "dubbed_pitch_hz", "notes", "source_contour_st", "dubbed_contour_st",
                 "reference_trials", "pronunciation_hits"):
        if data.get(attr) is not None:
            data[attr] = tuple(data[attr])
    if data.get("placement_window") is not None:
        data["placement_window"] = Span(**data["placement_window"])
    return DubbingResult(**data)


def _cached_in_window(job: Path, line: Line, key: str, limit: Span, *, indexed_key: str | None = None
                      ) -> DubbingResult | None:
    """寻找合法的缓存变体，并确认其输入身份和可用时间窗。"""
    options = []
    active = indexed_key
    if active is None and (job / 'dubs.json').is_file():
        active = read_json(job / 'dubs.json').get('results', {}).get(line.id)
    bases = [_strict_recovery_key(key), key]
    if isinstance(active, str) and re.fullmatch(r'[0-9a-f]{64}', active):
        path = job / 'dubs' / active / 'result.json'
        try:
            data = read_json(path) if path.is_file() else None
            cap = data.get('tempo_recovery_cap') if isinstance(data, dict) else None
        except (ValueError, OSError):
            cap = None
        if type(cap) in (int, float) and isfinite(cap) and MIN_TEMPO <= cap <= MAX_TEMPO:
            capped = _tempo_recovery_key(key, cap)
            if active in (capped, _slack_key(capped, limit), _full_text_key(capped),
                          _slack_key(_full_text_key(capped), limit)):
                bases.insert(0, capped)
    for base in bases:
        candidate = _full_text_key(base)
        if candidate == active:
            options.append((candidate, False))
        if limit != line.source_span and _slack_key(candidate, limit) == active:
            options.append((_slack_key(candidate, limit), True))
    for base in bases:
        options.append((base, False))
        if limit != line.source_span:
            options.append((_slack_key(base, limit), True))
    for candidate, extended in options:
        if indexed_key is not None and candidate != indexed_key:
            continue
        cached = _read_result(job, candidate)
        if cached is None:
            continue
        window = cached.placement_window
        valid = (window is None if not extended else window is not None
                 and limit.start_us <= window.start_us <= line.source_span.start_us
                 and line.source_span.end_us <= window.end_us <= limit.end_us)
        if not valid:
            raise ValueError(f"cached placement exceeds the current gap at {line.id}")
        return cached
    return None


def _pronunciation_cache(job: Path, line: Line, key: str, limit: Span, lexicon: PronunciationLexicon
                         ) -> tuple[str, DubbingResult | None]:
    actual = lexicon.apply(line.zh_spoken).text
    if actual != line.zh_spoken:
        key = _key([key, "pronunciation-v1", actual])
    while True:
        cached = _cached_in_window(job, line, key, limit)
        if cached is None:
            return key, None
        if (decimals := explicit_source_decimals(line.en)) and not all(
                preserves_decimals(text, decimals) for text in (cached.text, cached.spoken)):
            key = _key([key, 'rewritten-decimal-v1', decimals])
            continue
        if (number := number_utterance(line.en)) is not None and not all(
                preserves_number(text, number) for text in (cached.text, cached.spoken)):
            key = _key([key, 'rewritten-number-v1', number.value])
            continue
        if (numeric_list_reading(line.en) and (values := numeric_list_values(cached.text)) is not None
                and numeric_list_values(cached.spoken) != values):
            key = _key([key, 'rewritten-number-list-v1', values])
            continue
        actual = lexicon.apply(cached.spoken).text
        if actual == (cached.tts_input or cached.spoken):
            return key, cached
        # A duration rewrite can introduce words absent from the original spoken line.
        key = _key([key, "rewritten-pronunciation-v1", cached.spoken, actual])


def _signals(audio: Path) -> bool:
    with wave.open(str(audio), "rb") as sound:
        for block in range(0, sound.getnframes(), 4096):
            values = _read_pcm(sound, min(sound.getnframes() - block, 4096))
            if values and (max(values) > 100 or min(values) < -100):
                return True
    return False


def _pitch_penalty(source: PitchProfile | None, dubbed: PitchProfile | None,
                   shape_distance: float | None) -> float:
    if source is None or dubbed is None:
        return 3.0
    a, b = source.quantiles_hz, dubbed.quantiles_hz
    median = abs(12 * log2(b[1] / a[1]))
    range_delta = abs(12 * log2((b[2] / b[0]) / (a[2] / a[0])))
    shape = min(5.0, shape_distance) if shape_distance is not None else 2.0
    return median + 0.35 * range_delta + 0.55 * shape


def _fit(raw: Path, speech: Span, duration_us: int, dest: Path, *, capacity_us: int | None = None,
         max_tempo: float = PREFERRED_MAX_TEMPO
         ) -> tuple[float, int, bool]:
    """把局部发声范围适配到时间窗，返回变速倍率、实际微秒时长及偏短标记。

    speech 是 raw 内的相对时间；duration_us 是目标窗口长度。
    只保留已测出的发声范围，再变速并复核实际帧数，不截尾词强行达标。
    """
    if type(max_tempo) not in (int, float) or not isfinite(max_tempo) or not MIN_TEMPO <= max_tempo <= MAX_TEMPO:
        raise ValueError('maximum tempo must be finite and between 0.90 and 1.50')
    target = _sample(duration_us)
    capacity = target if capacity_us is None else _sample(capacity_us)
    a, b = _sample(speech.start_us), _sample(speech.end_us)
    # a/b/native/target 都是 PCM 帧数，而不是微秒或双声道数组元素数。
    native = b - a
    if target <= 0 or not 0 <= a < b <= _wav_length(raw):
        raise ValueError("synthesized speech boundary is outside the source samples")
    ratio = native / target  # >1 需要加速；过短时只靠变速可能无法补满窗口。
    if ratio > max_tempo or target - native / MIN_TEMPO > _sample(2 * P95_LIMIT_US):
        raise _TempoError(ratio, max_tempo)
    if abs(native - target) <= 1:
        slice_pcm(raw, speech, dest)
        tempo = 1.0
    else:
        # atempo's actual endpoint is measured; no tail is cut to force a fit.
        # 480帧约10ms，留出编码/滤镜尾部的实测余量，最后仍以输出帧数判断。
        tempo = min(max_tempo, max(MIN_TEMPO, native / max(1, target - 480)))
        _ffmpeg("-i", raw, "-af", f"atrim=start_sample={a}:end_sample={b},asetpts=PTS-STARTPTS,atempo={tempo:.9f}",
                "-c:a", "pcm_s16le", dest)
    frames = _wav_length(dest)
    if not frames or frames > capacity or not _signals(dest):
        raise ValueError("fitted speech cannot fit without truncation")
    return tempo, round(frames * 1_000_000 / SAMPLE_RATE), ratio < MIN_TEMPO


def _fallback_fit(raw: Path, speech: Span, width_us: int, dest: Path, ratio: float) -> tuple[float, int]:
    """Fit the closest candidate even though it misses the tempo window."""
    total = _wav_length(raw)
    a, b = _sample(speech.start_us), min(_sample(speech.end_us), total)
    native, target = b - a, _sample(width_us)
    if target <= 0 or not 0 <= a < b <= total:
        raise ValueError("synthesized speech boundary is outside the source samples")
    # Short speech keeps the gate's slowest rate and simply ends early; long speech
    # is sped up as far as needed so that no words are cut. atempo flushes a partial
    # window at the end of a short cue, so measure that tail and leave room for it.
    tempo = MIN_TEMPO if ratio < MIN_TEMPO else native / max(1, target - 480)
    overhead = 0
    for _ in range(5):
        dest.unlink(missing_ok=True)  # ffmpeg refuses to overwrite and keeps the stale file
        _ffmpeg("-i", raw, "-af", f"atrim=start_sample={a}:end_sample={b},asetpts=PTS-STARTPTS,atempo={tempo:.9f}",
                "-c:a", "pcm_s16le", dest)
        frames = _wav_length(dest)
        if ratio < MIN_TEMPO or frames <= target:
            break
        overhead = max(overhead, frames - native / tempo)
        tempo = native / max(1, target - overhead - 960)
    return tempo, _wav_length(dest)


def _unspoken(char: str) -> bool:
    return char.isspace() or unicodedata.category(char).startswith("P")


def _pause_points(text: str) -> list[int]:
    """Spoken character counts after which a clause boundary allows an added pause."""
    points, count = [], 0
    for i, char in enumerate(text):
        if char in PAUSE_MARKS:
            if count and any(not _unspoken(following) for following in text[i + 1:]):
                points.append(count)
        elif not _unspoken(char):
            count += 1
    return points


def _pause_cuts(text: str, words: Sequence) -> list[tuple[int, int]]:
    """Aligner time (µs) either side of each clause boundary that already has a gap."""
    spoken = "".join(c for c in text if not _unspoken(c))
    aligned = "".join(c for word in words for c in word.text if not _unspoken(c))
    if aligned != spoken:
        return []
    owner = []
    for index, word in enumerate(words):
        owner.extend([index] * sum(not _unspoken(c) for c in word.text))
    cuts = []
    for point in _pause_points(text):
        before, after = owner[point - 1], owner[point]
        if before != after and words[after].start_us - words[before].end_us >= ALIGNER_FRAME_US:
            cuts.append((words[before].end_us, words[after].start_us))
    return cuts


def _quietest_frame(audio: Path, center: int, radius: int) -> int:
    """The lowest-energy 10 ms frame near the requested position."""
    with wave.open(str(audio), "rb") as sound:
        low, high = max(0, center - radius), min(sound.getnframes(), center + radius)
        sound.setpos(low)
        values = _read_pcm(sound, high - low)
    width, step = _sample(10_000) * CHANNELS, _sample(2_500) * CHANNELS
    best, best_energy = center, None
    for start in range(0, max(1, len(values) - width), step):
        energy = sum(value * value for value in values[start:start + width])
        if best_energy is None or energy < best_energy:
            best, best_energy = low + start // CHANNELS, energy
    return best


def _fit_with_pauses(raw: Path, speech: Span, width_us: int, cuts: list[tuple[int, int]], dest: Path,
                     *, max_added_us: int | None = None) -> dict | None:
    """在已有且可对齐的分句停顿中补时间。

    先在允许范围内放慢，再分配静音；超出停顿预算或找不到合法位置返回 None。
    """
    if not cuts:
        return None
    a, b = _sample(speech.start_us), _sample(speech.end_us)
    native, target = b - a, _sample(width_us)
    if native >= target:
        return None
    tempo = min(1.0, max(MIN_TEMPO, native / max(1, target - len(cuts) * _sample(COMFORTABLE_PAUSE_US))))
    added_cap = _sample(max_added_us) if max_added_us is not None else None
    if added_cap is not None:
        required = native / max(1, target - added_cap)
        if required < MIN_TEMPO:
            return None
        # Prefer a permitted slowdown over inserting excess silence. A small
        # sample margin avoids atempo rounding just above the declared cap.
        tempo = min(tempo, max(MIN_TEMPO, native / max(1, target - added_cap + _sample(10_000))))
    slowed = dest.with_name(dest.stem + "-slowed.wav")
    _ffmpeg("-i", raw, "-af", f"atrim=start_sample={a}:end_sample={b},asetpts=PTS-STARTPTS,atempo={tempo:.9f}",
            "-c:a", "pcm_s16le", slowed)
    frames = _wav_length(slowed)
    gap = target - frames
    if gap <= 0 or (added_cap is not None and gap > added_cap):
        return None
    positions = []
    # 在已有气口附近找低能量位置插静音，避免按字数在有声帧中任意切开。
    for end_before, start_after in cuts:
        middle = (_sample(end_before) + _sample(start_after)) / 2
        positions.append(_quietest_frame(slowed, round((middle - a) / tempo), _sample(40_000)))
    positions = sorted(set(positions))
    if not 0 < positions[0] or positions[-1] >= frames or gap > len(positions) * _sample(MAX_PAUSE_US):
        return None
    share, extra = divmod(gap, len(positions))
    pauses = [share] * len(positions)
    pauses[-1] += extra
    with wave.open(str(slowed), "rb") as source, wave.open(str(dest), "wb") as out:
        channels, width, rate = source.getnchannels(), source.getsampwidth(), source.getframerate()
        out.setparams((channels, width, rate, frames + gap, "NONE", "not compressed"))
        cursor = 0
        for position, pause in zip(positions, pauses):
            source.setpos(cursor)
            out.writeframesraw(source.readframes(position - cursor))
            out.writeframesraw(bytes(pause * channels * width))
            cursor = position
        source.setpos(cursor)
        out.writeframesraw(source.readframes(source.getnframes() - cursor))
    return {"tempo": tempo, "count": len(positions), "total_us": round(gap * 1_000_000 / SAMPLE_RATE),
            "pause_us": [round(pause * 1_000_000 / SAMPLE_RATE) for pause in pauses]}


def _center_speech(span: Span, pcm_duration: int, window: int) -> int:
    end = min(span.end_us, pcm_duration)
    # Quantize the start to an actual PCM sample, not just a decimal timestamp.
    desired = round((window - span.start_us - end) / 2)
    maximum = _sample(window) - _sample(pcm_duration)
    samples = min(maximum, max(0, _sample(desired)))
    lead = round(samples * 1_000_000 / SAMPLE_RATE)
    if span.start_us >= end or max(lead + span.start_us, window - lead - end) > P95_LIMIT_US:
        raise ValueError("fitted speech still falls outside the boundary budget at minimum tempo")
    return lead


def _chinese(text: str) -> bool:
    return any("\u3400" <= c <= "\u9fff" for c in text)


def _protected_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[a-z][a-z0-9_-]*|[+−-]?\d+(?:[.,]\d+)*(?:%|‰)?", normalized)


def _spoken_units(text: str) -> int:
    return sum(char.isalnum() for char in text)


def _rewrite_budget(measured: Sequence[tuple[str, float]], attempt: int) -> tuple[str, int, str]:
    short = max(((text, ratio) for text, ratio in measured if ratio < 1.0),
                key=lambda item: item[1], default=None)
    long = min(((text, ratio) for text, ratio in measured if ratio >= 1.0),
               key=lambda item: item[1], default=None)
    if short and long and _spoken_units(short[0]) < _spoken_units(long[0]):
        low, high = _spoken_units(short[0]), _spoken_units(long[0])
        desired = (1.0, 1.0, 1.04, 0.97)[attempt]
        target = round(low + (desired - short[1]) * (high - low) / (long[1] - short[1]))
        if high - low > 1:
            target = min(high - 1, max(low + 1, target))
        if low < target < high and high - target < target - low:
            # Shrinking a nearby overshoot needs less text change than repeatedly
            # expanding a much shorter draft. Keep both sides of the bracket.
            return long[0], target, 'shorten'
        return short[0], max(low + 1, target), "expand"

    text, ratio = min(measured, key=lambda item: abs(log2(item[1])))
    shorter = ratio >= 1.0
    margin = (1.0, 0.92, 0.84, 0.78) if shorter else (1.0, 1.06, 1.14, 1.22)
    units = _spoken_units(text)
    estimate = round(units / ratio * margin[attempt])
    target = min(max(2, units - 1), max(2, estimate)) if shorter else max(units + 1, min(units * 3, estimate))
    return text, target, "shorten" if shorter else "expand"


def _calibrate_candidate(line: Line, spoken: str, pcm: Path, lead: int, edges: tuple[int, int],
                         pitch: PitchProfile | None, source: PitchProfile | None, source_audio: Path,
                         background: Path, models: DubbingModels, window: Span) -> tuple[Path, PitchProfile | None, tuple[int, int], dict | None]:
    steps = proposal_steps(source, pitch)
    if not steps or source is None or pitch is None:
        return pcm, pitch, edges, None
    identity = models.voice_similarity(source_audio, pcm)
    if identity is None:
        return pcm, pitch, edges, None
    best = None
    for i, amount in enumerate(steps):
        adjusted = pcm.parent / f"pitch-{i}.wav"
        try:
            shift_pitch(pcm, adjusted, amount)
            profile = models.pitch_profile(adjusted)
            if profile is None or _wav_length(adjusted) != _wav_length(pcm):
                continue
            similarity = models.voice_similarity(source_audio, adjusted)
            placement = _placement(line, spoken, adjusted, lead, window)
            mixed = mixed_boundaries(placement, line.source_span, background, models.align, pcm.parent)
            if not calibration_safe(source, pitch, profile, identity, similarity, edges, mixed):
                continue
        except ValueError:
            continue
        error = median_error(source, profile)
        if best is None or error < best[0]:
            best = error, adjusted, profile, mixed, amount, similarity
    if best is None:
        return pcm, pitch, edges, None
    _, adjusted, profile, mixed, amount, similarity = best
    return adjusted, profile, mixed, {
        "shift_st": amount, "source_median_hz": source.quantiles_hz[1],
        "before_median_hz": pitch.quantiles_hz[1], "after_median_hz": profile.quantiles_hz[1],
        "before_pcm_sha256": digest(pcm), "contour_change_st": contour_distance(pitch, profile),
        "voice_to_utterance_before": identity, "voice_to_utterance_after": similarity,
        "before_preview_deltas_us": edges, "after_preview_deltas_us": mixed,
    }


def _check_slower_reference(models: DubbingModels, baseline: Path, speech: Span, candidate: Path, reference: Path,
                            source_pitch: PitchProfile | None, pitch: PitchProfile | None,
                            similarity: float | None, text: str, spoken: str | None = None) -> None:
    if source_pitch is None or pitch is None or similarity is None:
        raise ValueError("slower reference has insufficient voice or pitch evidence")
    trimmed = baseline.with_name(baseline.stem + "-baseline.wav")
    slice_pcm(baseline, speech, trimmed)
    identity = models.voice_similarity(reference, trimmed)
    old_pitch = models.pitch_profile(trimmed)
    before, after = contour_distance(source_pitch, old_pitch), contour_distance(source_pitch, pitch)
    if (identity is None or not isfinite(identity) or similarity < identity - MAX_IDENTITY_REGRESSION
            or old_pitch is None or before is None or after is None
            or median_error(source_pitch, pitch) > median_error(source_pitch, old_pitch) + MAX_REFERENCE_PITCH_REGRESSION_ST
            or after > before + MAX_SOURCE_CONTOUR_REGRESSION_ST):
        raise ValueError("slower reference degraded the speaker match or pitch")
    transcript = models.transcribe(candidate, "Chinese")
    if compare_readback_variants(spoken or text, transcript, text, quantity_reference=spoken or text).error_rate > .18:
        raise ValueError("slower reference failed text readback")


def _render_line(line: Line, manifest: dict, job: Path, models: DubbingModels, key: str, limit: Span,
                 lexicon: PronunciationLexicon, *, source_retranslation: bool = False,
                 source_audio_retranslation: bool = False, required_terms: tuple[str, ...] = (),
                 strict: bool = False, allow_alignment_outlier: bool = False,
                 keep_best_effort: bool = True, full_text: bool = False,
                 max_tempo: float = PREFERRED_MAX_TEMPO,
                 cache_recovery_cap: float | None = None) -> DubbingResult:
    """为一个句段或配音组生成、核验并发布候选。

    先保护数字和术语，再比较参考音、合成时长、AAC 边界和声学评分。
    普通模式尝试原稿、长度变体、断句和节奏参考；full_text 仅跑原稿候选。
    成功发布不可变音频/结果目录；失败信息交给 dub 决定下一步恢复。
    """
    # ① 检查稿件：独立字母/数字与普通中文分别处理，保护原文明确声明的值。
    letter = letter_sequence(line.en)
    literal = letter or decimal_utterance(line.en) or number_utterance(line.en)
    list_reading = numeric_list_reading(line.zh) if numeric_list_reading(line.en) else ''
    if (not _chinese(line.zh_spoken) and numeric_list_reading(line.en)
            and (reading := numeric_list_reading(line.zh_spoken))):
        line = replace(line, zh_spoken=reading)
    if list_reading:
        if numeric_list_values(line.zh_spoken) != numeric_list_values(line.zh):
            raise ValueError('numeric list pronunciation changes its values, signs or order')
        literal = DecimalReading('', line.zh, list_reading)
    if not line.zh.strip() or not line.zh_spoken.strip() or (letter is None and not _chinese(line.zh_spoken)):
        raise ValueError("translation and Mandarin pronunciation are required")
    if letter is not None and not all(preserves_letters(text, letter) for text in (line.zh, line.zh_spoken)):
        raise ValueError("translation changes the source symbol sequence")
    if (number := number_utterance(line.en)) is not None and not all(
            preserves_number(text, number) for text in (line.zh, line.zh_spoken)):
        raise ValueError("translation changes the source number reading")
    decimals = explicit_source_decimals(line.en)
    if not all(preserves_decimals(text, decimals) for text in (line.zh, line.zh_spoken)):
        raise ValueError(f"translation changes an explicit source decimal: {', '.join(decimals)}")
    if list_reading:
        decimals = explicit_source_decimals(line.zh)
    # ② 准备参考音与固定候选种子；后续所有尝试仍围绕这一句/组的原声。
    ref, ref_text, ref_hash = _reference(line, manifest, job)
    seed = int(_line_key(line, manifest, job, models.voice_identity, version=SYNTHESIS_SEED_VERSION)[:8], 16)
    duration = line.source_span.end_us - line.source_span.start_us
    with TemporaryDirectory(prefix=".candidate-", dir=job / "dubs") as folder:
        root = Path(folder)
        orig = root / "original.wav"
        slice_pcm(job / "prepared" / "vocals.wav", line.source_span, orig)
        with activity("提取原句音高特征"):
            source_pitch = models.pitch_profile(orig)
        references = [("speaker", ref, ref_text, ref_hash)]
        if source_pitch is not None and _allows_local_reference(line, manifest):
            local_hash = digest(orig)
            if local_hash != ref_hash:
                references.append(("utterance", orig, line.en, local_hash))
        attempts, measured = [], []
        attempt_number = 0
        initial_budget_rejections = 0
        initial_count = 4 if len(references) > 1 else 2
        original_ratio = None
        seen = {line.zh_spoken.strip()}
        best = None
        best_slack = None
        best_outlier = None
        # 三类候选分别保存：原窗内、借用安全空白、允许的对齐异常。
        outlier_trials = {}
        slack_trials = {}
        baseline = {}
        baseline_drafts = {}
        baseline_ratios = {}
        fallback = None
        reference_tempo = None

        def keep_fallback(kind: str, fitted: Path, tempo: float, actual: int, ratio: float,
                          lead: int = 0, edges: tuple[int, int] = (0, 0), gap_us: int = 0) -> None:
            # Remember the closest rejected candidate so the line can still be placed.
            # Scores are in units of the alignment budget (100 ms) so that an early
            # ending, an over-fast delivery and a shifted onset can be compared.
            nonlocal fallback
            score = (gap_us / P95_LIMIT_US if kind == "short"
                     else 4 * abs(log2(ratio / max_tempo)) if kind == "long"
                     else max(map(abs, edges)) / P95_LIMIT_US)
            if strict or not keep_best_effort or (fallback is not None and fallback["score"] <= score):
                return
            saved = root / "fallback.wav"
            fitted.replace(saved)
            fallback = {"score": score, "kind": kind, "fitted": saved, "tempo": tempo, "actual": actual,
                        "ratio": ratio, "lead": lead, "edges": edges, "gap_us": gap_us, "spoken": spoken,
                        "text": text, "candidate": candidate, "mode": mode, "ref_hash": chosen_ref_hash,
                        "target_units": target_units}

        # ③ 按模式安排有限尝试，先决定本轮文本、参考音和种子，再生成音频。
        ordinary_stages = 3 if source_retranslation else 5
        # stage=0 是原稿；中间阶段尝试长度变体；其后是断句和节奏参考。
        # full_text 的这次调用只试原稿，避免把另一轮恢复展开成无限递归。
        punctuate = getattr(models, 'punctuate_for_speech', None)
        has_punctuation = callable(punctuate) and literal is None
        punctuation_stage = ordinary_stages if has_punctuation else None
        paced_stage = ordinary_stages + int(has_punctuation)
        punctuation_drafts = set()
        # This is one bounded alternate generation round, with the same draft
        # and reference. Rewriting and reference-tempo recovery already ran in
        # the ordinary attempt; all fitting and voice guards below still apply.
        for stage in range(1 if full_text else paced_stage + 1):
            slower = stage == paced_stage
            punctuation = stage == punctuation_stage
            timing_reference = None
            reference_trials = {}
            target_units = None
            if slower:
                if (best_slack is not None or not baseline or not measured or source_pitch is None
                        or not callable(getattr(models, "synthesize_with_timing_reference", None))):
                    break
                closest = min(baseline, key=lambda value: abs(log2(baseline_ratios[value])))
                text, spoken, target_units = baseline_drafts[closest]
                paired_seeds = [value for value in baseline if baseline_drafts[value][1] == spoken]
                paired_seeds.sort(key=lambda value: abs(log2(baseline_ratios[value])))
                paired_seeds = paired_seeds[:2]
                ratio = median(baseline_ratios[value] for value in paired_seeds)
                if MIN_TEMPO <= ratio <= max_tempo:
                    break
                reference_tempo = max(.65, min(1.35, ratio))
                timing_reference = root / "paced-reference.wav"
                _ffmpeg("-i", ref, "-af", f"atempo={reference_tempo}", "-c:a", "pcm_s16le", timing_reference)
            if stage == 0:
                text, spoken = line.zh, line.zh_spoken
            elif punctuation:
                # A new pause-conditioned generation can be longer than the old
                # draft. Only its actual audio decides the strict added-silence
                # budget; do not reject it using an earlier candidate's gap.
                eligible = [(draft, ratio) for draft, ratio in measured
                            if 0 < ratio < MIN_TEMPO and _spoken_units(draft) >= 8]
                if best_slack is not None or not eligible:
                    continue
                base, _ = max(eligible, key=lambda item: item[1])
                try:
                    with activity(f'{line.id} 整理朗读断句，适配自然停顿'):
                        spoken = punctuate(base).strip()
                except ValueError as exc:
                    attempts.append(f'punctuation recovery: {exc}')
                    continue
                if (spoken in seen or not punctuation_only(base, spoken)
                        or not punctuation_only(lexicon.apply(base).text, lexicon.apply(spoken).text)
                        or _protected_tokens(spoken) != _protected_tokens(base)
                        or any(term not in spoken for term in required_terms)
                        or not (set(_pause_points(spoken)) - set(_pause_points(base)))):
                    attempts.append('punctuation recovery: no valid new clause boundary')
                    continue
                seen.add(spoken)
                punctuation_drafts.add(spoken)
                text = spoken
            elif not slower:
                if measured:
                    if stage == 1:
                        original_ratio = min((ratio for _, ratio in measured), key=lambda value: abs(log2(value)))
                    base, target_units, direction = _rewrite_budget(measured, stage - 1)
                elif initial_budget_rejections == initial_count:
                    # Capped audio has no aligned duration; request a modest text reduction instead.
                    base, direction = line.zh_spoken, "shorten"
                    units = _spoken_units(base)
                    if units <= 2:
                        break
                    target_units = max(2, min(units - 1, round(units * CAPPED_SHORTEN_FRACTIONS[stage - 1])))
                else:
                    break
                with activity(f"{line.id} 调整译句长度"):
                    if literal is not None:
                        # Keep the exact value or labels; a neutral prefix can fill
                        # a short reading without a language model inventing digits.
                        if letter is not None:
                            prefixes = ("", "是 ", "字母 ", "也就是 ", "也就是字母 ", "这里对应的字母是 ")
                            readings = (literal.spoken, literal.spoken.replace('然后是', '然后'))
                        else:
                            prefixes = ('', '是', '数值是', '这个数值是', '对应的数字是', '这里对应的数字是')
                            readings = ((literal.spoken, literal.spoken.replace('零点', '点')) if list_reading else
                                        (literal.spoken.removeprefix('是'),))
                        choices = (prefix + reading for reading in readings for prefix in prefixes)
                        base_units = _spoken_units(base)
                        eligible = (variant for variant in choices if variant not in seen and
                                    (_spoken_units(variant) > base_units if direction == "expand" else
                                     _spoken_units(variant) < base_units))
                        text = line.zh
                        spoken = min(eligible, key=lambda variant: abs(_spoken_units(variant) - target_units), default="")
                    else:
                        draft = replace(line, zh_spoken=base)
                        text = spoken = models.rewrite_for_window(draft, target_units, direction=direction, attempt=stage - 1).strip()
                if (literal is None and not _chinese(spoken)) or not spoken or spoken in seen:
                    attempts.append(f"rewrite {stage}: no new Mandarin variant")
                    continue
                seen.add(spoken)
                if (_protected_tokens(spoken) != _protected_tokens(line.zh_spoken)
                        or _protected_tokens(text) != _protected_tokens(line.zh)
                        or (number is not None and not all(preserves_number(value, number) for value in (text, spoken)))
                        or any(term not in spoken for term in required_terms)
                        or (list_reading and numeric_list_values(spoken) != numeric_list_values(line.zh))
                        or not preserves_decimals(spoken, decimals)):
                    attempts.append(f"rewrite {stage}: changed numeric values or technical terms")
                    continue
                # A small rewriter often ignores the requested direction; never spend
                # synthesis on a draft that moved the wrong way.
                moved = _spoken_units(spoken) - _spoken_units(base)
                if (moved >= 0 if direction == "shorten" else moved <= 0):
                    attempts.append(f"rewrite {stage}: no {'shorter' if direction == 'shorten' else 'longer'} Mandarin variant")
                    continue
                if (literal is None and direction == "expand"
                        and _spoken_units(spoken) > max(target_units * 1.35, _spoken_units(base) + 4)):
                    # A small model pads far past the budget with invented content.
                    attempts.append(f"rewrite {stage}: expansion far beyond the measured budget")
                    continue
            tts_input = lexicon.apply(spoken).text
            count = 4 if stage else initial_count
            seeds = paired_seeds if slower else [seed + stage * 4 + i for i in range(count)]
            if slower:
                count = len(seeds)
            round_refs = [("paced-speaker", ref, ref_text, ref_hash)] if slower else references
            # Bound each candidate by the safe window so a runaway generation is discarded early
            # instead of running to the 2048-frame cap. Normal speech ends well inside this budget.
            budget = frame_budget(limit.end_us - limit.start_us)
            # ④ 候选路径：合成 → 对齐 → 时长适配 → AAC试混音 → 声学排序。
            requests = [(tts_input, round_refs[i % len(round_refs)][1], round_refs[i % len(round_refs)][2],
                         root / f"raw-{stage * 4 + i}.wav", paired_seed, budget) for i, paired_seed in enumerate(seeds)]
            with _prefetched_candidates(models, requests, timing_reference=timing_reference, full_text=full_text) as wait:
                for i, paired_seed in enumerate(seeds):
                    mode, chosen_ref, chosen_ref_text, chosen_ref_hash = round_refs[i % len(round_refs)]
                    candidate = stage * 4 + i
                    raw, fitted = root / f"raw-{candidate}.wav", root / f"fit-{candidate}.wav"
                    attempt_number += 1
                    ready, lead, edges = False, 0, (0, 0)
                    try:
                        with activity(f"合成候选 {attempt_number}（本组 {i + 1}/{count}）"):
                            wait(i)
                        with activity(f"核验候选 {attempt_number}：时长、对齐与音色"):
                            if not _signals(raw):
                                raise ValueError("synthesized silence")
                            span = models.align(raw, tts_input, "Chinese")
                            timing_index = len(measured)
                            if span.end_us <= round(_wav_length(raw) * 1_000_000 / SAMPLE_RATE):
                                measured.append((spoken, (span.end_us - span.start_us) / duration))
                                if mode == "speaker":
                                    baseline[paired_seed] = raw, span
                                    baseline_drafts[paired_seed] = text, spoken, target_units
                                    baseline_ratios[paired_seed] = (span.end_us - span.start_us) / duration
                            window = fitting_window(line.source_span, limit, span.end_us - span.start_us, max_tempo)
                            width = window.end_us - window.start_us
                            capacity = limit.end_us - limit.start_us
                            pauses = None
                            try:
                                tempo, actual, near = _fit(raw, span, width, fitted, capacity_us=capacity, max_tempo=max_tempo)
                            except _TempoError as exc:
                                if exc.ratio >= MIN_TEMPO:
                                    raise
                                # Speech that is too short can keep its natural rate when the
                                # speaker's own pauses can absorb the remaining time.
                                try:
                                    pauses = (_fit_with_pauses(raw, span, width, _pause_cuts(
                                        tts_input, models.align_words(raw, tts_input, "Chinese")), fitted,
                                        max_added_us=min(MAX_PAUSE_US, round(duration * .2))
                                        if spoken in punctuation_drafts else None)
                                        if callable(getattr(models, "align_words", None)) else None)
                                except (ValueError, OSError, CalledProcessError):
                                    pauses = None
                                if pauses is None:
                                    raise exc
                                # The filled clip is exactly one window long, so it needs no slack.
                                tempo, actual, near = pauses["tempo"], width, False
                            ready = True
                            if _sample(actual) > _sample(width):
                                # atempo's output can be longer than its nominal duration for a short cue.
                                # Use the measured samples in the remaining permitted gap, not a trim.
                                window = fitting_window(line.source_span, limit, actual, 1.0)
                                width = window.end_us - window.start_us
                            extended = window != line.source_span
                            if extended:
                                lead = centered_lead(line.source_span, window, actual)
                            else:
                                lead = _center_speech(models.align(fitted, tts_input, "Chinese"), actual, duration) if near else 0
                            background = job / "prepared" / "background.wav"
                            placement = _placement(line, tts_input, fitted, lead, window)
                            edges = mixed_boundaries(placement, line.source_span, background, models.align, root)
                            if max(map(abs, edges)) > P95_LIMIT_US:
                                shift = _preferred_shift(*edges, lead, max(0, width - actual))
                                if shift is None and window != limit:
                                    # The PCM can fill its original window while the neighboring
                                    # silence still permits a small shift. Use only the precomputed
                                    # non-overlapping safe gap and keep the speech samples intact.
                                    absolute_start = window.start_us + lead
                                    limit_lead = absolute_start - limit.start_us
                                    shift = _preferred_shift(*edges, limit_lead,
                                                             max(0, limit.end_us - limit.start_us - actual))
                                    if shift:
                                        absolute_start += shift
                                        window = Span(min(line.source_span.start_us, absolute_start),
                                                      max(line.source_span.end_us, absolute_start + actual))
                                        width = window.end_us - window.start_us
                                        lead = absolute_start - window.start_us
                                        shift = 0
                                        placement = _placement(line, tts_input, fitted, lead, window)
                                        edges = mixed_boundaries(placement, line.source_span, background, models.align, root)
                                if shift:
                                    lead += shift
                                    placement = _placement(line, tts_input, fitted, lead, window)
                                    edges = mixed_boundaries(placement, line.source_span, background, models.align, root)
                            extended = window != line.source_span
                            observed_ratio = tempo * (duration + edges[1] - edges[0]) / duration
                            measured[timing_index:] = [(spoken, observed_ratio)]
                            if mode == 'speaker' and paired_seed in baseline:
                                baseline_ratios[paired_seed] = observed_ratio
                            outlier = max(map(abs, edges)) > P95_LIMIT_US
                            if outlier and (strict or not allow_alignment_outlier or max(map(abs, edges)) > MAX_LIMIT_US):
                                keep_fallback("placement", fitted, tempo, actual, tempo, lead, edges)
                                raise ValueError(f"mixed AAC read-back boundary errors {edges[0]} / {edges[1]} µs")
                            if full_text or spoken in punctuation_drafts:
                                observed = models.transcribe(fitted, 'Chinese')
                                if compare_readback_variants(spoken, observed, tts_input, quantity_reference=text).error_rate > .18:
                                    raise _ContentMismatch('recovery candidate does not preserve the spoken content')
                            pitch = models.pitch_profile(fitted)
                            shape = contour_distance(source_pitch, pitch)
                            similarity = models.voice_similarity(ref, fitted)
                            if similarity is not None and not isfinite(similarity):
                                raise ValueError("invalid voice similarity")
                            if slower:
                                original_path, original_span = baseline[paired_seed]
                                _check_slower_reference(models, original_path, original_span, fitted, ref,
                                                        source_pitch, pitch, similarity, tts_input, spoken)
                            score = (4 * abs(log2(tempo)) + _pitch_penalty(source_pitch, pitch, shape)
                                     + 3 * (1 - (similarity if similarity is not None else 0)))
                            score += 4 * max(0.0, tempo - PREFERRED_MAX_TEMPO)
                            score += max(map(abs, edges)) / P95_LIMIT_US
                            if pauses is not None:
                                score += pauses["total_us"] / width
                            trial = reference_trials.get(mode)
                            if trial is None or score < trial["score"]:
                                reference_trials[mode] = {"reference": mode, "candidate": candidate, "score": score,
                                                          "median_hz": pitch.quantiles_hz[1] if pitch else None,
                                                          "contour_distance_st": shape, "voice_similarity": similarity}
                            choice = (score, candidate, fitted, text, spoken, tempo, actual, pitch,
                                      similarity, target_units, lead, edges, mode, chosen_ref_hash, shape, window, pauses)
                            if outlier:
                                if best_outlier is None or score < best_outlier[0]:
                                    best_outlier = choice
                                    outlier_trials = dict(reference_trials)
                            elif extended:
                                if best_slack is None or (best_slack[1] // 4 == stage and score < best_slack[0]):
                                    best_slack, slack_trials = choice, reference_trials
                            elif best is None or score < best[0]:
                                best = choice
                    except ValueError as exc:
                        if stage == 0 and isinstance(exc, VoiceFrameBudgetError):
                            initial_budget_rejections += 1
                        attempts.append(f"candidate {candidate} ({mode}): {exc} · {spoken[:160]}")
                        if isinstance(exc, _ContentMismatch):
                            continue
                        # Keep the candidate closest to the window for a best-effort placement.
                        try:
                            if isinstance(exc, _TempoError) or str(exc).startswith(
                                    ("fitted audio does not fit", "fitted speech still falls outside",
                                     "fitted speech cannot fit without truncation")):
                                # atempo overran a window without slack, or a near fit could not be centred.
                                ratio = (exc.ratio if isinstance(exc, _TempoError)
                                         else (span.end_us - span.start_us) / width)
                                spare = root / f"spare-{candidate}.wav"
                                tempo, frames = _fallback_fit(raw, span, width, spare, ratio)
                                keep_fallback("short" if ratio < MIN_TEMPO else "long", spare, tempo,
                                              round(frames * 1_000_000 / SAMPLE_RATE), ratio,
                                              gap_us=width - round((span.end_us - span.start_us) / MIN_TEMPO))
                            elif ready and not slower and fitted.is_file():
                                # In range, but the mixed read-back could not confirm its position.
                                keep_fallback("placement", fitted, tempo, actual, tempo, lead, edges)
                        except (ValueError, OSError, CalledProcessError):
                            pass
            if best is not None:
                break
        # ⑤ 决定可发布结果；没有合格候选时，携带实测原因交给外层恢复。
        if best is None:
            best, reference_trials = best_slack, slack_trials
        if best is None:
            best, reference_trials = best_outlier, outlier_trials
        if best is None:
            if fallback is not None:
                # The candidate folder is removed on exit, so keep the audio for the caller.
                keep = job / "dubs" / ".fallback"
                keep.mkdir(exist_ok=True)
                saved = keep / f"{key}-{'repaired' if source_retranslation else 'original'}.wav"
                fallback["fitted"].replace(saved)
                fallback["fitted"] = saved
            raise _CandidateFitError("; ".join(dict.fromkeys(attempts)) or "no usable synthesized candidate",
                                     measured, fallback)
        (_, candidate, fitted, text, spoken, tempo, actual, pitch, similarity, target_units,
         lead, edges, mode, style_hash, shape, window, pauses) = best
        used_slack = window != line.source_span
        if used_slack:
            key = _slack_key(key, limit)
        pronunciation = lexicon.apply(spoken)
        adjustment = None
        if mode != "paced-speaker" and _allows_local_reference(line, manifest):
            with activity("校准选中语音的音高与对齐"):
                fitted, pitch, edges, adjustment = _calibrate_candidate(
                    line, pronunciation.text, fitted, lead, edges, pitch, source_pitch, orig,
                    job / "prepared" / "background.wav", models, window,
                )
            if adjustment is not None:
                similarity = models.voice_similarity(ref, fitted)
                shape = contour_distance(source_pitch, pitch)
        stage_dir = root / "chosen"
        stage_dir.mkdir()
        fitted.rename(stage_dir / "voice.wav")
        notes = ("source_retranslation",) if source_retranslation else ()
        if full_text:
            notes += ('full_text_recovery',)
        if spoken in punctuation_drafts:
            notes += ('punctuation_recovery',)
        if source_audio_retranslation:
            notes += ('source_audio_retranslation',)
        if max(map(abs, edges)) > P95_LIMIT_US:
            notes += ('alignment_outlier',)
        if mode == "paced-speaker":
            notes += ("reference_tempo",)
        if target_units is not None:
            notes += ("duration_rewrite",)
        if adjustment is not None:
            notes += ("pitch_calibration",)
        if used_slack:
            notes += ("timing_slack",)
        if pauses is not None:
            notes += ("pause_filled",)
        result = DubbingResult(line.id, key, f"dubs/{key}/voice.wav", digest(stage_dir / "voice.wav"), text, spoken,
                               line.ref_id, tempo, candidate, actual,
                               source_pitch.quantiles_hz if source_pitch else None, pitch.quantiles_hz if pitch else None,
                               similarity, notes, target_units, original_ratio, lead, *edges,
                               style_reference=mode, style_reference_sha256=style_hash,
                               source_contour_st=source_pitch.contour_st if source_pitch else None,
                               dubbed_contour_st=pitch.contour_st if pitch else None,
                               contour_distance_st=shape, reference_trials=tuple(reference_trials.values()),
                               pitch_calibration=adjustment, placement_window=window if used_slack else None,
                               tts_input=pronunciation.text if pronunciation.hits else None,
                               pronunciation_hits=tuple(asdict(hit) for hit in pronunciation.hits),
                               pauses=pauses, reference_tempo=reference_tempo if mode == 'paced-speaker' else None,
                               tempo_recovery_cap=cache_recovery_cap)
        write_json(stage_dir / "result.json", asdict(result))
        target = job / 'dubs' / key
        if (full_text or cache_recovery_cap is not None) and target.exists():
            try:
                existing = _read_result(job, key)
            except (ValueError, OSError):
                existing = None
            if existing != result:
                active = read_json(job / 'dubs.json').get('results', {})
                if key in active.values():
                    raise ValueError('full-text candidate conflicts with an active voice cache')
                # Preserve an inactive prior attempt. Only the newly checked
                # complete candidate is published, then activated by dub.
                prefix = '.tempo-prior-' if cache_recovery_cap is not None else '.full-text-prior-'
                target.rename(job / 'dubs' / f'{prefix}{uuid4().hex}')
                stage_dir.rename(target)
        else:
            stage_dir.rename(target)
    return result


def _fallback_result(line: Line, manifest: dict, job: Path, models: DubbingModels, key: str,
                     lexicon: PronunciationLexicon, info: dict) -> DubbingResult:
    """Place the closest rejected candidate and record how far it misses the window."""
    fitted = info["fitted"]
    pronunciation = lexicon.apply(info["spoken"])
    tts_input = pronunciation.text
    lead = info.get("lead", 0)
    placement = _placement(line, tts_input, fitted, lead, line.source_span)
    try:
        edges = mixed_boundaries(placement, line.source_span, job / "prepared" / "background.wav", models.align,
                                 fitted.parent)
    except ValueError:
        edges = info.get("edges", (0, 0))
    ref, _, ref_hash = _reference(line, manifest, job)
    with TemporaryDirectory(prefix=".fallback-", dir=job / "dubs") as folder:
        orig = Path(folder) / "original.wav"
        slice_pcm(job / "prepared" / "vocals.wav", line.source_span, orig)
        source_pitch = models.pitch_profile(orig)
        pitch = models.pitch_profile(fitted)
        similarity = models.voice_similarity(ref, fitted)
        notes = ("best_effort",)
        if info.get("source_retranslation"):
            notes += ("source_retranslation",)
        if info["target_units"] is not None:
            notes += ("duration_rewrite",)
        deviation = {"kind": info["kind"], "source_tempo": info["ratio"], "tempo": info["tempo"],
                     "preview_start_delta_us": edges[0], "preview_end_delta_us": edges[1]}
        stage_dir = Path(folder) / "chosen"
        stage_dir.mkdir()
        fitted.replace(stage_dir / "voice.wav")
        result = DubbingResult(line.id, key, f"dubs/{key}/voice.wav", digest(stage_dir / "voice.wav"), info["text"],
                               info["spoken"], line.ref_id, info["tempo"], info["candidate"], info["actual"],
                               source_pitch.quantiles_hz if source_pitch else None, pitch.quantiles_hz if pitch else None,
                               similarity, notes, info["target_units"], None, lead, *edges,
                               style_reference=info["mode"], style_reference_sha256=info["ref_hash"],
                               tts_input=tts_input if pronunciation.hits else None, deviation=deviation)
        write_json(stage_dir / "result.json", asdict(result))
        rmtree(job / "dubs" / key, ignore_errors=True)  # only an unreadable leftover can exist here
        stage_dir.rename(job / "dubs" / key)
    try:
        fitted.parent.rmdir()
    except OSError:
        pass
    return result


def dub(lines: list[Line], job: Path, models: DubbingModels, *, only: set[str] | None = None,
        batch_size: int | None = None, retry_failed: bool = False, strict: bool = False,
        max_tempo: float = PREFERRED_MAX_TEMPO) -> list[DubbingResult]:
    """按当前分组生成音频，并逐句保存 dubs.json 检查点。

    先核对缓存，再选择本轮任务；普通候选失败后尝试完整文本和原文重译。
    strict 禁止最佳候选落位；非严格模式保留偏差，整片合段由 grouping 处理。
    """
    if type(max_tempo) not in (int, float) or not isfinite(max_tempo) or not MIN_TEMPO <= max_tempo <= MAX_TEMPO:
        raise ValueError('maximum tempo must be finite and between 0.90 and 1.50')
    # ① 读取并核对源片身份，计算每组可使用的安全时间范围。
    manifest = load_source(job)
    limits = safe_windows(lines, manifest["duration_us"])
    ids = [line.id for line in lines]
    if only is not None and only - set(ids):
        raise ValueError("--only contains unknown utterance IDs")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1 or only is not None):
        raise ValueError("batch size must be positive and cannot be combined with --only")
    (job / "dubs").mkdir(exist_ok=True)
    checkpoint = job / "dubs.json"
    identity = models.voice_identity
    previous = read_json(checkpoint) if checkpoint.is_file() else {}
    # checkpoint 只索引当前活跃结果；磁盘上保留的旧目录不代表可以继续复用。
    if previous.get("backend") != identity:
        previous = {}
    previous_issues = previous.get("issues", {})
    previous_keys = previous.get("issue_keys", {})
    retranslate = getattr(models, "retranslate_for_window", None)
    glossary_path = job / "glossary.json"
    glossary = read_json(glossary_path) if callable(retranslate) and glossary_path.is_file() else {}
    previous_repairs = previous.get("repair_keys", {})
    previous_units = previous.get("repair_units", {})
    if not isinstance(previous_units, dict):
        previous_units = {}
    repair_keys = {}
    repairs_done = {}
    repair_units = {}
    context = {line.id: (lines[i - 1].en if i else "", lines[i + 1].en if i + 1 < len(lines) else "")
               for i, line in enumerate(lines)}
    lexicon = PronunciationLexicon.load(job)
    results, keys, issues = {}, {}, {}
    failure_keys = {}
    cached_failures = set()
    retrying_cache = {}
    previous_quality_keys = previous.get('quality_recovery_keys', {})
    if not isinstance(previous_quality_keys, dict):
        previous_quality_keys = {}
    quality_keys, quality_done, tempo_caps = {}, {}, {}
    # ② 为每组建立内容键，区分可复用结果、待重试结果和条件未变的失败。
    for line in lines:
        try:
            # 先验证缓存，再决定是否重试；失败还额外绑定时间窗、读音和恢复策略。
            base_key = _line_key(line, manifest, job, identity)
            key, cached = _pronunciation_cache(job, line, base_key, limits[line.id], lexicon)
            quality_keys[line.id] = _key([QUALITY_RECOVERY_VERSION, RETRANSLATION_VERSION, key,
                                          asdict(limits[line.id]), lexicon.fingerprint, context[line.id], glossary, max_tempo])
            if previous_quality_keys.get(line.id) == quality_keys[line.id]:
                quality_done[line.id] = quality_keys[line.id]
            if (cached is not None and (only is None or line.id in only)
                    and (cached.tempo > max_tempo or ('best_effort' in cached.notes
                         and (strict or retry_failed or line.id not in quality_done)))):
                # Keep the prior draft intact while trying the strict path again.
                retrying_cache[line.id] = cached
                if cached.tempo > max_tempo:
                    key = _tempo_recovery_key(key, max_tempo)
                    tempo_caps[line.id] = max_tempo
                else:
                    key = _strict_recovery_key(key)
            keys[line.id] = key
            failure_inputs = [FAILURE_KEY_VERSION, key, asdict(limits[line.id]), lexicon.fingerprint, max_tempo]
            if letter_sequence(line.en) is not None:
                failure_inputs.append("literal-duration-v1")
            if decimal_utterance(line.en) is not None or number_utterance(line.en) is not None:
                failure_inputs.append('numeric-duration-v1')
            if decimals := explicit_source_decimals(line.en):
                failure_inputs.extend(['source-decimals-v2', decimals])
            if callable(getattr(models, "synthesize_with_timing_reference", None)):
                failure_inputs.append("reference-tempo-v2")
            if callable(getattr(models, 'synthesize_with_full_text', None)):
                failure_inputs.append('full-text-timing-v1')
            if strict:
                failure_inputs.append("strict")
            failure_keys[line.id] = _key(failure_inputs)
            if callable(retranslate) or decimal_utterance(line.en) is not None or number_utterance(line.en) is not None:
                repair_keys[line.id] = _key([RETRANSLATION_VERSION, failure_keys[line.id], context[line.id], glossary])
        except ValueError as exc:
            issues[line.id] = str(exc)
            keys.pop(line.id, None)
            continue
        if cached is not None:
            results[line.id] = cached
        elif (previous_keys.get(line.id) == failure_keys[line.id] and line.id in previous_issues
              and not retryable_runtime_issue(previous_issues[line.id])):
            issues[line.id] = previous_issues[line.id]
            cached_failures.add(line.id)
            units = previous_units.get(line.id)
            if type(units) is int and units > 0:
                repair_units[line.id] = units
            if line.id in repair_keys and previous_repairs.get(line.id) == repair_keys[line.id]:
                repairs_done[line.id] = repair_keys[line.id]

    def save_checkpoint() -> None:
        """保存当前活跃结果、失败和未完成 ID；旧音频文件不等于当前活跃结果。"""
        # 未处理 ID 单独列在 pending，Ctrl+C 不应把它们写成内容失败。
        data = {"backend": identity, "results": {id_: results[id_].key for id_ in ids if id_ in results},
                "issues": issues, "issue_keys": {id_: failure_keys[id_] for id_ in issues if id_ in failure_keys},
                "pending": [id_ for id_ in ids if id_ not in results and id_ not in issues]}
        if failed_repairs := {id_: repairs_done[id_] for id_ in issues if id_ in repairs_done}:
            data["repair_keys"] = failed_repairs
        if failed_units := {id_: repair_units[id_] for id_ in issues if id_ in repair_units}:
            data["repair_units"] = failed_units
        if recovered := {id_: quality_done[id_] for id_ in results if id_ in quality_done
                         and 'best_effort' in results[id_].notes}:
            data['quality_recovery_keys'] = recovered
        write_json(checkpoint, data)

    def render(line: Line) -> DubbingResult:
        """单组恢复调度：普通候选 → 完整文本 → 按原文重译 → 可选最佳候选。"""
        # ③ 单组恢复在这里闭环；其他已就绪组不随本组的候选失败重新生成。
        id_ = line.id
        key, limit = keys[id_], limits[id_]
        new_repair = id_ in repair_keys and id_ not in repairs_done
        fallback = None

        def attempt(draft: Line, **options) -> DubbingResult:
            nonlocal fallback
            settings = {}
            try:
                # The existing global P95 policy permits a bounded number of
                # <=200 ms outliers. Keep these only when that budget remains;
                # the final decoded full-track check still decides acceptance.
                budget = len(ids) - (95 * len(ids) + 99) // 100
                used = sum('best_effort' not in result.notes and max(
                    abs(result.preview_start_delta_us or 0), abs(result.preview_end_delta_us or 0)) > P95_LIMIT_US
                           for other_id, result in results.items() if other_id != id_)
                settings = dict(strict=strict, allow_alignment_outlier=not strict and used < budget,
                                keep_best_effort=id_ not in retrying_cache, max_tempo=max_tempo,
                                cache_recovery_cap=tempo_caps.get(id_))
                return _render_line(draft, manifest, job, models, key, limit, lexicon, **settings, **options)
            except _CandidateFitError as exc:
                if exc.fallback is not None and (fallback is None or exc.fallback["score"] < fallback["score"]):
                    fallback = dict(exc.fallback, source_retranslation=options.get("source_retranslation", False))
                if callable(getattr(models, 'synthesize_with_full_text', None)):
                    with activity(f'{id_} 自动完整文本配音恢复'):
                        try:
                            return _render_line(draft, manifest, job, models, _full_text_key(key), limit, lexicon,
                                                **dict(settings, full_text=True, keep_best_effort=False), **options)
                        except _CandidateFitError as recovered:
                            raise _CandidateFitError(f'{exc}; full-text recovery: {recovered}',
                                                     [*exc.measured, *recovered.measured]) from recovered
                raise

        def best_effort(original: ValueError) -> DubbingResult:
            # Every strict attempt failed. Placing the closest candidate keeps the
            # video exportable; the result records how far it misses the window.
            if fallback is None:
                if not strict and id_ in retrying_cache and retrying_cache[id_].tempo <= max_tempo:
                    import logging

                    logging.getLogger(__name__).warning('%s retained prior best-effort audio after retry: %s', id_, original)
                    return retrying_cache[id_]
                raise original
            return _fallback_result(line, manifest, job, models, key, lexicon, fallback)

        try:
            if id_ in cached_failures and not retry_failed and (only is None or new_repair):
                original = ValueError(issues[id_])
            else:
                try:
                    result = attempt(line)
                except ValueError as exc:
                    original = exc
                    if isinstance(original, _CandidateFitError) and original.measured:
                        # dubs.json keeps only the failure text, so save the measured budget
                        # for a later run that can retranslate this line.
                        repair_units[id_] = _rewrite_budget(original.measured, 0)[1]
                else:
                    repair_units.pop(id_, None)
                    return result
            if id_ not in repair_keys:
                return best_effort(original)
            literal = letter_sequence(line.en) or decimal_utterance(line.en) or number_utterance(line.en)
            width = line.source_span.end_us - line.source_span.start_us
            target_units = repair_units.get(id_) or max(1, round(width * 4.5 / 1_000_000))
            before, after = context[id_]
            try:
                audio_retranslation = False
                with activity(f"{id_} 按原文重译失败句（目标 {target_units} 字）"):
                    try:
                        translated = (literal.spoken if literal is not None else
                                      retranslate(line, target_units, before=before, after=after, glossary=glossary).strip())
                    except ValueError as exc:
                        recover_audio = getattr(models, 'retranslate_audio_for_window', None)
                        if 'decimal' not in str(exc) or not callable(recover_audio):
                            raise
                        with activity(f'{id_} 从原音频核对小数并重译'), TemporaryDirectory(
                                prefix='.source-recovery-', dir=job / 'dubs') as tmp:
                            audio = Path(tmp) / 'source.wav'
                            slice_pcm(job / 'prepared/vocals.wav', line.source_span, audio)
                            translated = recover_audio(line, audio, target_units, glossary=glossary).strip()
                        audio_retranslation = True
                text = literal.display if literal is not None else translated
                if not translated or (text, translated) == (line.zh, line.zh_spoken):
                    raise ValueError("no new translation from source")
                required = ()
                if literal is None:
                    source_tokens = set(_protected_tokens(line.zh_spoken)) & set(_protected_tokens(line.en))
                    required = tuple(zh for en, zh in glossary.items() if en.casefold() in line.en.casefold())
                    if source_tokens - set(_protected_tokens(translated)) or any(term not in text for term in required):
                        raise ValueError("source retranslation changes numbers or technical terms")
                repaired = replace(line, zh=text, zh_spoken=translated)
                result = attempt(repaired, source_retranslation=True, required_terms=required,
                                 source_audio_retranslation=audio_retranslation)
            except ValueError as exc:
                repairs_done[id_] = repair_keys[id_]
                return best_effort(ValueError(f"{original}; source retranslation: {exc}"))
            repair_units.pop(id_, None)
            return result
        finally:
            for leftover in (job / "dubs" / ".fallback").glob(f"{key}-*.wav"):
                leftover.unlink(missing_ok=True)

    def lenient() -> int:
        return sum("best_effort" in result.notes for result in results.values())

    # ④ 汇总本轮选择后逐组执行，每次完成立即保存，下一次运行先复用这些结果。
    selected = [line for line in lines if (line.id not in results or line.id in retrying_cache)
                and (only is None or line.id in only)
                and (only is not None or retry_failed or line.id not in cached_failures
                     or (line.id in repair_keys and line.id not in repairs_done))]
    if batch_size is not None:
        selected = [line for line in selected if retry_failed or line.id not in issues][:batch_size]
    for line in selected:
        if line.id in retrying_cache:
            results.pop(line.id, None)
    # 先落盘 pending，再逐句生成并保存，长任务中断后可从最后完成的句段继续。
    errors = {}
    save_checkpoint()
    workers = getattr(models, "voice_workers", 1)
    progress(0, len(selected), unit="句", detail=f"复用 {len(results)} 句；配音进程 {workers}；保留未变失败 {len(cached_failures)} 句",
             ready=len(results), project_total=len(ids), failed=len(issues), lenient=lenient())
    for i, line in enumerate(selected, 1):
        id_ = line.id
        progress(i - 1, len(selected), unit="句", detail=f"正在处理 {id_}",
                 ready=len(results), project_total=len(ids), failed=len(issues), lenient=lenient(), task=id_)
        try:
            if id_ not in keys:
                raise ValueError(issues[id_])
            results[id_] = render(line)
            issues.pop(id_, None)
            if 'best_effort' in results[id_].notes:
                quality_done[id_] = quality_keys[id_]
        except ValueError as exc:
            issues[id_] = errors[id_] = str(exc)
        save_checkpoint()
        if id_ in results:
            detail = f"{id_} 已就绪"
            if "best_effort" in results[id_].notes:
                detail += "（按最佳候选放置，" + _deviation_note(results[id_]) + "）"
        else:
            detail = f"{id_} 需返工：{issue_reason(issues[id_])}"
        progress(i, len(selected), unit="句", detail=detail, ready=len(results), project_total=len(ids),
                 failed=len(issues), warning="best_effort" in results[id_].notes if id_ in results else True,
                 lenient=lenient(), task_done=True)
    if errors:
        raise DubbingError(errors)
    return [results[id_] for id_ in ids if id_ in results]


def _deviation_note(result: DubbingResult) -> str:
    deviation = result.deviation or {}
    if deviation.get("kind") == "short":
        return f"语速 {result.tempo:.2f}，提前约 {abs(deviation['preview_end_delta_us']) // 1000} ms 结束"
    if deviation.get("kind") == "long":
        return f"语速 {result.tempo:.2f}"
    return "语音位置有偏差"


def _current_dubs(job: Path, lines: list[Line], manifest: dict, identity: str,
                  index: dict) -> list[DubbingResult]:
    if index.get("backend") != identity or index.get("issues"):
        raise ValueError("dubbing has unresolved issues or changed backend; run dub again")
    result = []
    limits = safe_windows(lines, manifest["duration_us"])
    lexicon = PronunciationLexicon.load(job)
    for line in lines:
        key = _line_key(line, manifest, job, identity)
        _, cached = _pronunciation_cache(job, line, key, limits[line.id], lexicon)
        if cached is None or cached.key != index["results"].get(line.id):
            raise ValueError(f"dubbing is missing or out of date for {line.id}")
        result.append(cached)
    return result


def _readable(text: str) -> str:
    return "".join(c for c in canonical_numbers(text).casefold() if c.isalnum() or c == '-')


def _error_rate(expected: str, observed: str) -> float:
    return compare_readback(expected, observed).error_rate


def _model_lead(clip: Path, text: str, width: int, models: DubbingModels) -> tuple[Span | None, int]:
    # Shift the aligner's time grid without discarding samples from the real clip.
    with wave.open(str(clip), "rb") as source:
        params = source.getparams()
        pcm = source.readframes(source.getnframes())
    for lead in (20_000, 10_000, 30_000):
        padded = clip.with_name(f"{clip.stem}-model-lead-{lead}.wav")
        with wave.open(str(padded), "wb") as target:
            target.setparams(params)
            target.writeframes(bytes(_sample(lead) * params.nchannels * params.sampwidth) + pcm)
        result = models.align(padded, text, "Chinese")
        begin, end = result.start_us - lead, result.end_us - lead
        if 0 <= begin < end <= width:
            return Span(begin, end), lead
    return None, 0


def _reconcile_readback_gaps(cues: list[Cue], placements: list[AudioPlacement]) -> tuple[list[Cue], list[dict]]:
    """Resolve a one-frame timestamp overlap at a real, non-overlapping PCM transition."""
    index = {placement.cue.id: (i, placement.cue.span) for i, placement in enumerate(placements)}
    result, issues = list(cues), []
    for i in range(1, len(result)):
        previous, current = result[i - 1], result[i]
        overlap = previous.span.end_us - current.span.start_us
        if previous.speaker != current.speaker or not 0 < overlap <= ALIGNER_FRAME_US:
            continue
        previous_index, previous_pcm = index[previous.id]
        current_index, current_pcm = index[current.id]
        left, right = previous_pcm.end_us, current_pcm.start_us
        if current_index != previous_index + 1 or left > right:
            continue
        def distance(value):
            return max(left - value, value - right, 0)
        if max(distance(previous.span.end_us), distance(current.span.start_us)) > ALIGNER_FRAME_US:
            continue
        boundary = max(left, min(right, (previous.span.end_us + current.span.start_us) // 2))
        rounded = round(boundary / 1000) * 1000
        if left <= rounded <= right:
            boundary = rounded  # touching SRT cues also touch after millisecond formatting
        if not previous.span.start_us < boundary < current.span.end_us:
            continue
        issues.append({'kind': 'readback_silence_boundary_reconciled', 'ids': [previous.id, current.id],
                       'span': {'start_us': left, 'end_us': right},
                       'raw_previous_end_us': previous.span.end_us, 'raw_next_start_us': current.span.start_us,
                       'boundary_us': boundary})
        result[i - 1] = replace(previous, span=Span(previous.span.start_us, boundary))
        result[i] = replace(current, span=Span(boundary, current.span.end_us))
    return result, issues


def _observe(track: Path, placements: list[AudioPlacement], results: list[DubbingResult], duration: int,
             models: DubbingModels, scratch: Path, *, checkpoint: Path | None = None) -> tuple[list[Cue], list[dict]]:
    """从最终解码音轨测量每组中文发声位置和读回文字，生成字幕及审核疑点。"""
    cues, issues = [], []
    if checkpoint is not None:
        checkpoint.mkdir(parents=True, exist_ok=True)
    pending = sum(checkpoint is None or not (checkpoint / f"{i:04}.json").is_file() for i in range(len(results)))
    progress(0, len(results), unit="句", detail="从成片核对中文发声位置", work_total=pending)
    for i, (placement, result) in enumerate(zip(placements, results, strict=True)):
        progress(i, len(results), unit="句", detail="核对成片时码", task=result.id)
        entry = checkpoint / f"{i:04}.json" if checkpoint is not None else None
        if entry is not None and entry.is_file():
            saved = read_json(entry)
            cue = saved["cue"]
            if (cue["id"], cue["text"], cue["speaker"]) != (result.id, result.text, placement.cue.speaker):
                raise ValueError(f"readback checkpoint does not match cue {result.id}")
            cues.append(Cue(cue["id"], Span(**cue["span"]), cue["text"], cue["speaker"]))
            issues.extend(saved["issues"])
            progress(i + 1, len(results), unit="句", detail=f"{result.id} 复用已核验时码", task_done=True, reused=True)
            continue
        cue_issues = []
        tts_input = result.tts_input or result.spoken
        planned = placement.cue.span
        left, right = 0, duration
        full_left, full_right = left, right
        if i and placements[i - 1].cue.span.end_us <= planned.start_us:
            previous = placements[i - 1].cue
            left = previous.span.end_us
            full_left = left
            if previous.speaker == placement.cue.speaker:
                left = (left + planned.start_us) // 2
        if i + 1 < len(placements) and placements[i + 1].cue.span.start_us >= planned.end_us:
            following = placements[i + 1].cue
            right = following.span.start_us
            full_right = right
            if following.speaker == placement.cue.speaker:
                right = (right + planned.end_us) // 2
        measured = None
        probed = set()
        rejected = []
        windows = [(max(left, planned.start_us - pad), min(right, planned.end_us + pad), pad)
                   for pad in (OBSERVATION_PAD_US, 100_000, 160_000)]
        # A quantized word endpoint can fall a few milliseconds past the
        # midpoint of a real inter-cue gap. Observe the entire available silence
        # before the neighboring PCM starts; no generated audio is changed.
        if (full_left, full_right) != (left, right):
            windows.append((max(full_left, planned.start_us - 160_000),
                            min(full_right, planned.end_us + 160_000), 160_000))
        # Move only the clock origin in unused leading samples to re-check a quantized endpoint.
        phases = [(start + offset, end, pad) for start, end, pad in windows for offset in (10_000, 20_000, 30_000)
                  if start + offset <= planned.start_us]
        for number, (start, end, pad) in enumerate(windows + phases):
            if (start, end) in probed:
                continue
            probed.add((start, end))
            clip = scratch / f"observation-{i}-{number}-{pad}.wav"
            slice_pcm(track, Span(start, end), clip)
            attempt = models.align(clip, tts_input, "Chinese")
            if attempt.end_us <= end - start:
                measured = attempt
                break
            rejected.append({"start_us": start, "end_us": end, "overrun_us": attempt.end_us - (end - start)})
        model_lead_us = 0
        if measured is None:
            start, end, pad = max(windows, key=lambda w: w[1] - w[0])
            clip = scratch / f"observation-{i}-real.wav"
            slice_pcm(track, Span(start, end), clip)
            measured, model_lead_us = _model_lead(clip, tts_input, end - start, models)
        if measured is None:
            issues.append({"kind": "readback_window_unresolved", "id": result.id, "span": asdict(planned),
                           "rejected_windows": rejected})
            progress(i + 1, len(results), unit="句", detail=f"{result.id} 时码待修复", warning=True, task_done=True)
            continue
        actual = Span(start + measured.start_us, start + measured.end_us)
        if rejected:
            cue_issues.append({"kind": "readback_window_reprobed", "id": result.id, "span": asdict(actual),
                               "accepted_padding_us": pad, "model_lead_us": model_lead_us, "rejected_windows": rejected})
        transcript = models.transcribe(clip, "Chinese")
        comparison = compare_readback_variants(result.spoken, transcript, result.tts_input, quantity_reference=result.text)
        rate = comparison.error_rate
        if not transcript.strip() or rate > 0.18:
            cue_issues.append({"kind": "dubbed_transcript_mismatch", "id": result.id,
                               "suggested": result.spoken, "observed": transcript, "error_rate": rate,
                               'raw_error_rate': comparison.raw_error_rate, 'normalization_evidence': comparison.evidence})
        cue = Cue(result.id, actual, result.text, placement.cue.speaker)
        cues.append(cue)
        issues.extend(cue_issues)
        if entry is not None:
            write_json(entry, {"cue": asdict(cue), "issues": cue_issues,
                               'readback': {'observed': transcript, 'error_rate': rate,
                                            'raw_error_rate': comparison.raw_error_rate,
                                            'normalization_evidence': comparison.evidence}})
        progress(i + 1, len(results), unit="句", detail=f"{result.id} 成片时码已核对", task_done=True)
    cues, reconciled = _reconcile_readback_gaps(cues, placements)
    return cues, issues + reconciled


def _placement(line: Line, spoken: str, pcm: Path, leading_us: int, window: Span | None = None) -> AudioPlacement:
    frames = _wav_length(pcm)
    span = line.source_span if window is None else window
    first, last = _sample(span.start_us), _sample(span.end_us)
    if not 0 < frames <= last - first:
        raise ValueError(f"fitted audio does not fit the source window for {line.id}")
    start = min(last - frames, first + _sample(leading_us))
    begin = round(start * 1_000_000 / SAMPLE_RATE)
    end = min(span.end_us, round((start + frames) * 1_000_000 / SAMPLE_RATE))
    return AudioPlacement(Cue(line.id, Span(begin, end), spoken, line.speaker), pcm)


@dataclass(frozen=True)
class ExportInputs:
    """导出开始时封存的输入字节，而不是仅保存文件路径。

    segments/dubs/groups 在整个导出中保持同一版本；groups 可不存在。
    读回和发布前重新检查，拒绝在输入变化后把旧音频套到新稿件上。
    """
    # 保存字节内容才能防止“路径没变，稿件已变”的导出竞态。
    segments: bytes
    dubs: bytes
    groups: bytes | None = None

    @classmethod
    def read(cls, job: Path) -> "ExportInputs":
        segments = (job / "segments.json").read_bytes()
        try:
            dubs = (job / "dubs.json").read_bytes()
        except FileNotFoundError as exc:
            raise ValueError("dubbing has not been run") from exc
        groups = (job / GROUPS_FILE).read_bytes() if (job / GROUPS_FILE).is_file() else None
        return cls(segments, dubs, groups)

    def files(self) -> tuple[tuple[str, bytes], ...]:
        files = (("segments.json", self.segments), ("dubs.json", self.dubs))
        return (
            files + ((GROUPS_FILE, self.groups),)
            if self.groups is not None
            else files
        )

    def fingerprints(self) -> dict[str, str]:
        return {name: sha256(data).hexdigest() for name, data in self.files()}

    def check_current(self, job: Path) -> None:
        """同时检查文件内容及分组文件的新增/删除，防止导出输入悄悄变化。"""
        if self.groups is None and (job / GROUPS_FILE).exists():
            raise ValueError('dubbing group plan changed during export')
        for name, data in self.files():
            path = job / name
            if not path.is_file() or path.read_bytes() != data:
                raise ValueError(f"{name} changed during export; rerun with the current inputs")


def validate_resume(job: Path, previous: Path, *, fingerprints: dict[str, str] | None = None) -> tuple[Path, str]:
    """只校验同一任务的封存草稿及指纹；通过后才允许复用视频，校验不改交付文件。"""
    try:
        record = read_json(previous / "attempt.json")
    except (OSError, ValueError) as exc:
        raise ValueError(f"resume requires a readable sealed attempt: {previous}") from exc
    if (record.get("job") != str(job.resolve()) or record.get("command") not in ("run", "export")
            or record.get("status") not in ("failed", "draft", "passed")):
        raise ValueError("resume requires a sealed video archive from this exact job")
    artifacts = record.get("artifacts", {})
    if not isinstance(artifacts, dict):
        raise ValueError("resume archive has an invalid artifact index")
    group_bound = GROUPS_FILE in artifacts or (fingerprints is not None and GROUPS_FILE in fingerprints) or (job / GROUPS_FILE).exists()
    for filename in ("dubbed.mp4", "segments.json", "dubs.json") + ((GROUPS_FILE,) if group_bound else ()):
        fingerprint = artifacts.get(filename)
        if not isinstance(fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None:
            raise ValueError(f"resume archive has no valid fingerprint for {filename}")
        path = _checked_path(previous, filename)
        if not path.is_file() or digest(path) != fingerprint:
            raise ValueError(f"resume archive artifact changed or missing: {filename}")
        if filename != "dubbed.mp4":
            current = job / filename
            expected = fingerprints.get(filename) if fingerprints is not None else (digest(current) if current.is_file() else None)
            if expected != fingerprint:
                raise ValueError(f"resume job differs from archived {filename}; render again")
    return _checked_path(previous, "dubbed.mp4"), artifacts["dubbed.mp4"]


def export(job: Path, models: DubbingModels, *, save_video: Callable[[Path], None] | None = None,
           resume_from: Path | None = None, save_readback: Callable[[Path], None] | None = None,
           inputs: ExportInputs | None = None) -> Path:
    """生成或复用草稿，读回成片音轨并输出双语字幕。

    英文字幕使用原始句段，中文使用实际配音组；全程绑定 ExportInputs。
    返回产物目录，save_video/save_readback 回调用于记录阶段性产物。
    """
    manifest = load_source(job)
    inputs = inputs if inputs is not None else ExportInputs.read(job)
    fingerprints = inputs.fingerprints()
    original_lines = load_lines(job, snapshot=inputs.segments)
    # 配音可按组合行处理，但英文字幕仍需要全部原始行与原时间窗。
    groups = read_group_data(job, snapshot=inputs.groups) if inputs.groups is not None else None
    lines = group_lines(original_lines, groups['groups'] if groups is not None else None)
    index = read_json(job / "dubs.json", snapshot=inputs.dubs)
    results = _current_dubs(job, lines, manifest, models.voice_identity, index)
    duration = manifest["duration_us"]
    placements = [_placement(line, result.spoken, _checked_path(job, result.pcm), result.leading_hold_us,
                             result.placement_window) for line, result in zip(lines, results, strict=True)]
    prior = validate_resume(job, resume_from, fingerprints=fingerprints) if resume_from is not None else None
    token = _key(["export-v3", manifest["source_sha256"], fingerprints, manifest["assets"]["background.wav"],
                  [(r.key, r.pcm_sha256, r.leading_hold_us) for r in results]])
    inputs.check_current(job)
    if prior is not None:
        token = _key([token, "resume-v1", prior[1]])
    root = job / "exports"
    root.mkdir(exist_ok=True)
    output = root / token
    if not output.is_dir():
        with TemporaryDirectory(prefix=".export-", dir=root) as folder:
            scratch = Path(folder)
            stage = scratch / "draft"
            stage.mkdir()
            mixed, observed = scratch / "mixed.wav", scratch / "decoded.wav"
            if prior is not None:
                copyfile(prior[0], stage / "dubbed.mp4")
                if digest(stage / "dubbed.mp4") != prior[1]:
                    raise ValueError("resumed video changed while being copied")
            else:
                with activity("混合中文配音与背景音"):
                    render_audio(placements, duration_us=duration, background=job / "prepared" / "background.wav", dest=mixed)
                with activity("封装视频，保留原画面"):
                    mux(Path(manifest["source_path"]), mixed, stage / "dubbed.mp4")
            if save_video is not None:
                save_video(stage / "dubbed.mp4")
            extract_audio(stage / "dubbed.mp4", observed)
            readback_key = _key([token, digest(stage / "dubbed.mp4"), "readback-v4"])
            dubbed, issues = _observe(observed, placements, results, duration, models, scratch,
                                     checkpoint=job / "readback" / readback_key)
            inputs.check_current(job)
            source = [line.source_cue() for line in lines]
            original_source = [line.source_cue() for line in original_lines]
            write_json(stage / "alignment.json", {"source": [asdict(cue) for cue in source],
                                                  "dubbed": [asdict(cue) for cue in dubbed],
                                                  "metrics": asdict(check_alignment(source, dubbed)),
                                                  "issues": issues,
                                                  **({'original_source': [asdict(cue) for cue in original_source]} if groups is not None else {})})
            if save_readback is not None:
                save_readback(stage / "alignment.json")
            if len(dubbed) != len(results):
                missing = set(r.id for r in results) - set(c.id for c in dubbed)
                raise ValueError(f"unresolved readback windows for {', '.join(sorted(missing))}")
            (stage / "en.srt").write_text(write_srt(original_source, duration), encoding="utf-8")
            (stage / "zh.srt").write_text(write_srt(dubbed, duration), encoding="utf-8")
            write_json(stage / "render.json", {"key": token, "source_sha256": manifest["source_sha256"],
                                                "segments_sha256": fingerprints["segments.json"],
                                                "dubs_sha256": fingerprints["dubs.json"],
                                                "groups_sha256": fingerprints.get(GROUPS_FILE),
                                                "dubs": [asdict(result) for result in results],
                                                "artifacts": {name: digest(stage / name) for name in (
                                                    "dubbed.mp4", "en.srt", "zh.srt", "alignment.json")}})
            stage.rename(output)
    render = read_json(output / "render.json")
    if (render["segments_sha256"], render["dubs_sha256"]) != (fingerprints["segments.json"], fingerprints["dubs.json"]):
        raise ValueError("cached export does not match the rendering inputs")
    if render.get('groups_sha256') != fingerprints.get(GROUPS_FILE):
        raise ValueError('cached export has a different dubbing group plan')
    for name in ("dubbed.mp4", "en.srt", "zh.srt", "alignment.json"):
        if digest(output / name) != render["artifacts"][name]:
            raise ValueError(f"exported artifact has changed: {name}")
    inputs.check_current(job)
    if save_video is None:
        # A publisher owns its visible delivery and commits the pointer only after
        # capturing all files. A cache hit must not repoint a failed publication.
        write_json(job / "export.json", {"path": output.relative_to(job).as_posix(), "render_sha256": digest(output / "render.json")})
    return output
