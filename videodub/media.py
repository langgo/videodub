"""媒体底层：探测、PCM 混音、视频封装和逐帧验证。

内部 WAV 统一为 48 kHz、双声道、PCM16；一帧包含两个声道的采样值。
视频时间使用 Fraction 保留精确时基，业务时间在边界处转成整数微秒。
"""

from array import array
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from hashlib import sha256
from math import lcm
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Iterable, Iterator
import json
import sys
import wave

from .timeline import Cue

SAMPLE_RATE = 48_000
# CHANNELS 是每个 PCM 帧的采样值数；SAMPLE_WIDTH 是每个采样值的字节数。
CHANNELS = 2
SAMPLE_WIDTH = 2
AAC_AUDIO_ARGS = ("-c:a", "aac", "-b:a", "256k")
BLOCK = 8_192
MP4_ROUNDING = Fraction(1, 1_000)


@dataclass(frozen=True)
class MediaInfo:
    """容器与视频/音频流的探测信息；时间保留为精确 Fraction 秒数。"""
    video_stream: int
    video_time_base: Fraction
    video_start: Fraction
    video_duration: Fraction
    frame_count: int | None
    audio_stream: int | None
    audio_start: Fraction | None
    audio_duration: Fraction | None
    audio_tracks: int
    container_start: Fraction
    container_duration: Fraction

    @property
    def timeline_duration(self) -> Fraction:
        return max(self.video_duration, self.container_start + self.container_duration - self.video_start)

    @property
    def duration_us(self) -> int:
        return round(self.timeline_duration * 1_000_000)


@dataclass(frozen=True)
class AudioPlacement:
    """一份 PCM 在最终时间轴上的位置；cue 使用微秒，pcm 指向已适配音频。"""
    cue: Cue
    pcm: Path


@dataclass(frozen=True)
class VideoTiming:
    source_video_seconds: str
    output_video_seconds: str
    source_container_seconds: str
    output_container_seconds: str
    container_delta_us: int
    audio_start_delta_us: int | None
    audio_end_delta_us: int | None


@dataclass(frozen=True)
class VideoReport:
    passed: bool
    same_pixels: bool
    same_timing: bool
    same_track_duration: bool
    same_container_duration: bool
    audio_complete: bool
    source_frames: int
    output_frames: int
    timing: VideoTiming


def _command(exe: str, *args: object) -> str:
    command = [exe, "-v", "error", *(str(x) for x in args)]
    try:
        result = run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError(f"{exe} not found; install FFmpeg and FFprobe") from exc
    if result.returncode:
        raise ValueError(f"{exe}: {result.stderr.strip() or 'media command failed'}")
    if exe == "ffmpeg" and "already exists" in result.stderr:
        # Without -y, ffmpeg refuses to overwrite an existing file but still exits 0.
        raise ValueError(f"ffmpeg: {result.stderr.strip()}")
    return result.stdout


def _ffmpeg(*args: object) -> None:
    _command("ffmpeg", "-nostdin", *args)


def _fraction(value: str | int | None) -> Fraction | None:
    return Fraction(value) if value not in (None, "N/A") else None


def _timestamp(stream: dict, ticks: str, value: str) -> Fraction | None:
    count = _fraction(stream.get(ticks))
    if count is not None:
        return count * Fraction(stream["time_base"])
    return _fraction(stream.get(value))


def _frames(path: Path, stream: int) -> list[dict]:
    data = _command("ffprobe", "-select_streams", stream, "-show_frames", "-show_entries",
                    "frame=pts,best_effort_timestamp,duration", "-of", "json", path)
    return json.loads(data).get("frames", [])


def _frame_pts(frame: dict) -> int:
    pts = frame.get("pts", frame.get("best_effort_timestamp"))
    if pts is None:
        raise ValueError("a decoded video frame has no presentation timestamp")
    return int(pts)


def probe(path: Path) -> MediaInfo:
    data = json.loads(_command("ffprobe", "-show_streams", "-show_format", "-of", "json", path))
    streams = data["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise ValueError(f"no playable video stream in {path}")
    audios = [s for s in streams if s["codec_type"] == "audio"]
    audio = audios[0] if audios else None
    base = Fraction(video["time_base"])
    start = _timestamp(video, "start_pts", "start_time")
    duration = _timestamp(video, "duration_ts", "duration")
    count = video.get("nb_frames")
    if start is None or duration is None:
        frames = _frames(path, video["index"])
        if not frames:
            raise ValueError(f"no decodable video frames in {path}")
        if start is None:
            start = _frame_pts(frames[0]) * base
        if duration is None:
            last = frames[-1]
            if int(last.get("duration", 0)) <= 0:
                raise ValueError(f"cannot determine last video frame duration in {path}")
            duration = (_frame_pts(last) + int(last["duration"])) * base - start
        count = len(frames)
    container_start = _fraction(data["format"].get("start_time"))
    container_duration = _fraction(data["format"].get("duration"))
    if duration <= 0 or container_duration is None or container_duration <= 0:
        raise ValueError(f"cannot determine source video or container duration in {path}")
    return MediaInfo(
        video["index"], base, start, duration, None if count in (None, "N/A") else int(count),
        audio["index"] if audio else None,
        _timestamp(audio, "start_pts", "start_time") if audio else None,
        _timestamp(audio, "duration_ts", "duration") if audio else None,
        len(audios), start if container_start is None else container_start, container_duration,
    )


def _sample(us: int) -> int:
    """把微秒转成每声道的 PCM 帧序号；不能把它误当作交错双声道数组下标。"""
    return round(Fraction(us * SAMPLE_RATE, 1_000_000))


@contextmanager
def _output(dest: Path) -> Iterator[Path]:
    """在同目录临时路径完成写入，再用硬链接发布；失败或目标已存在时不覆盖。"""
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with TemporaryDirectory(prefix=".videodub-", dir=dest.parent) as scratch:
        path = Path(scratch) / dest.name
        yield path
        dest.hardlink_to(path)


def extract_audio(source: Path, dest: Path) -> None:
    """以首个视频帧为零点提取统一 PCM，补齐时间线并复核精确采样帧数。"""
    info = probe(source)
    if info.audio_stream is None:
        raise ValueError(f"no audio stream in {source}")
    frames = _sample(info.duration_us)
    offset = info.video_start
    filters = (f"asetpts=PTS-({offset.numerator}/{offset.denominator})/TB,"
               f"aresample={SAMPLE_RATE}:async=1:first_pts=0,"
               f"apad=whole_len={frames},atrim=end_sample={frames}")
    with _output(dest) as temp:
        _ffmpeg("-copyts", "-i", source, "-map", f"0:{info.audio_stream}", "-af", filters,
                "-ar", SAMPLE_RATE, "-ac", CHANNELS, "-c:a", "pcm_s16le", temp)
        if _wav_length(temp) != frames:
            raise ValueError("extracted audio has the wrong number of samples")


def _check_wav(sound: wave.Wave_read, path: Path) -> None:
    if (sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) != (
        SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH
    ):
        raise ValueError(f"{path} must be a 48 kHz stereo PCM16 WAV")


def _wav_length(path: Path) -> int:
    """验证内部 WAV 格式并返回 PCM 帧数，每帧同时包含左右声道。"""
    with wave.open(str(path), "rb") as sound:
        _check_wav(sound, path)
        return sound.getnframes()


def _read_pcm(sound: wave.Wave_read, frames: int) -> array:
    data = array("h")
    data.frombytes(sound.readframes(frames))
    if len(data) != frames * CHANNELS:
        raise ValueError("truncated PCM audio")
    if sys.byteorder != "little":
        data.byteswap()
    return data


@cache
def _mix_numpy():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _little_pcm(samples: array) -> bytes:
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _blend_block(background: array, overlays: Iterable[tuple[int, array]], position: int, numpy) -> bytes:
    if numpy is not None:
        accum = numpy.asarray(background, dtype=numpy.int64)
        # 先用宽整数叠加，再检查范围；直接用 int16 相加会先溢出而失去证据。
        for offset, samples in overlays:
            accum[offset:offset + len(samples)] += numpy.asarray(samples)
    else:
        accum = list(background)
        for offset, samples in overlays:
            for index, sample in enumerate(samples, offset):
                accum[index] += sample
    low, high = (accum.min(), accum.max()) if numpy is not None else (min(accum), max(accum))
    if low < -32_768 or high > 32_767:
        raise ValueError(f"the audio mix would clip near sample {position}")
    if numpy is not None:
        return accum.astype("<i2").tobytes()
    return _little_pcm(array("h", accum))


def _overlays(active, position, stop):
    for start, end, path in active:
        lo, hi = max(start, position), min(end, stop)
        with wave.open(str(path), "rb") as voice:
            voice.setpos(lo - start)
            samples = _read_pcm(voice, hi - lo)
        yield (lo - position) * CHANNELS, samples


def render_audio(segments: Iterable[AudioPlacement], *, duration_us: int,
                 background: Path | None, dest: Path) -> None:
    """按采样帧分块叠加配音与背景，输出完整时间线；发现 PCM16 溢出时拒绝混音。"""
    if type(duration_us) is not int or _sample(duration_us) <= 0:
        raise ValueError("audio duration must be positive integer microseconds")
    frames = _sample(duration_us)
    if background is not None and _wav_length(background) != frames:
        raise ValueError("background must cover the entire target audio timeline")
    placements = []
    seen = set()
    for placement in segments:
        cue = placement.cue
        if cue.id in seen:
            raise ValueError(f"duplicate audio placement {cue.id!r}")
        seen.add(cue.id)
        start = _sample(cue.span.start_us)
        end = start + _wav_length(placement.pcm)
        if not start < end <= _sample(cue.span.end_us) or cue.span.end_us > duration_us:
            raise ValueError(f"audio placement {cue.id!r} does not fit its cue or the timeline")
        placements.append((start, end, placement.pcm))
    numpy = _mix_numpy() if placements else None
    pending = iter(sorted(placements))
    next_item = next(pending, None)
    active = []
    with _output(dest) as temp, wave.open(str(temp), "wb") as output:
        output.setparams((CHANNELS, SAMPLE_WIDTH, SAMPLE_RATE, frames, "NONE", "not compressed"))
        bg = wave.open(str(background), "rb") if background is not None else None
        try:
            for position in range(0, frames, BLOCK):
                stop = min(position + BLOCK, frames)
                active = [item for item in active if item[1] > position]
                while next_item is not None and next_item[0] < stop:
                    active.append(next_item)
                    next_item = next(pending, None)
                mixed = (_read_pcm(bg, stop - position) if bg is not None else
                         array("h", [0]) * ((stop - position) * CHANNELS))
                data = (_blend_block(mixed, _overlays(active, position, stop), position, numpy)
                        if active else _little_pcm(mixed))
                output.writeframesraw(data)
        finally:
            if bg is not None:
                bg.close()


def _frame_times(path: Path, info: MediaInfo) -> list[tuple[Fraction, Fraction | None]]:
    return [(_frame_pts(f) * info.video_time_base - info.video_start,
             int(f["duration"]) * info.video_time_base if "duration" in f else None)
            for f in _frames(path, info.video_stream)]


def _frame_hashes(path: Path, stream: int) -> list[tuple[str, str]]:
    text = _command("ffmpeg", "-nostdin", "-i", path, "-map", f"0:{stream}", "-fps_mode", "passthrough",
                    "-f", "framemd5", "-")
    return [tuple(row.replace(" ", "").split(",")[-2:])
            for row in text.splitlines() if row and not row.startswith("#")]


_video_checks = OrderedDict()
_video_checks_lock = RLock()


def _video_bytes(path: Path) -> str:
    fingerprint = sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            fingerprint.update(block)
    return fingerprint.hexdigest()


def verify_video(source: Path, target: Path) -> VideoReport:
    # The muxer and final audit inspect the same bytes at different paths.
    # Reuse only in-process evidence tied to both file contents, not a saved report.
    """按原片和成片的字节指纹复用本进程检查，再确认检查期间文件没有变化。"""
    key = (_video_bytes(source), _video_bytes(target), MP4_ROUNDING)
    with _video_checks_lock:
        report = _video_checks.get(key)
        if report is not None:
            _video_checks.move_to_end(key)
    if report is None:
        report = _verify_video(source, target)
    if (_video_bytes(source), _video_bytes(target), MP4_ROUNDING) != key:
        raise ValueError('video changed during verification')
    with _video_checks_lock:
        _video_checks[key] = report
        if len(_video_checks) > 4:
            _video_checks.popitem(last=False)
    return report


def _verify_video(source: Path, target: Path) -> VideoReport:
    orig, out = probe(source), probe(target)
    src_times, out_times = _frame_times(source, orig), _frame_times(target, out)
    src_hashes = _frame_hashes(source, orig.video_stream)
    out_hashes = _frame_hashes(target, out.video_stream)
    pixels = bool(src_hashes) and src_hashes == out_hashes
    timing = (bool(src_times) and src_times == out_times and
              len(src_times) == len(src_hashes) and len(out_times) == len(out_hashes) and
              orig.video_start - orig.container_start == out.video_start - out.container_start)
    track = orig.video_duration == out.video_duration
    container_delta = out.container_duration - orig.container_duration
    container = abs(container_delta) <= MP4_ROUNDING
    audio_start = out.audio_start - out.video_start if out.audio_start is not None else None
    audio_end = (audio_start + out.audio_duration - orig.timeline_duration
                 if audio_start is not None and out.audio_duration is not None else None)
    complete = (out.audio_tracks == 1 and audio_start is not None and audio_end is not None
                and abs(audio_start) <= MP4_ROUNDING and abs(audio_end) <= MP4_ROUNDING)
    measurements = VideoTiming(str(orig.video_duration), str(out.video_duration),
                               str(orig.container_duration), str(out.container_duration),
                               round(container_delta * 1_000_000),
                               round(audio_start * 1_000_000) if audio_start is not None else None,
                               round(audio_end * 1_000_000) if audio_end is not None else None)
    return VideoReport(pixels and timing and track and container and complete,
                       pixels, timing, track, container, complete, len(src_times), len(out_times), measurements)


def mux(source: Path, sound: Path, target: Path) -> None:
    """复制原视频轨并替换音轨，处理时基/尾帧边界后再验证画面和时长。"""
    info = probe(source)
    if target.suffix.lower() != ".mp4":
        raise ValueError("mux output must use the .mp4 extension")
    if _wav_length(sound) != _sample(info.duration_us):
        raise ValueError("dubbed audio must cover the entire media duration")
    if info.video_start - info.container_start > MP4_ROUNDING:
        raise ValueError("source contains a pre-picture interval not supported by this muxer")
    video_scale = info.video_time_base.denominator
    movie_scale = lcm(video_scale, SAMPLE_RATE, 1_000)
    if movie_scale > 2_147_483_647:
        raise ValueError("source time base is not supported by the MP4 muxer")
    # The PCM timeline starts at the first picture. Normalize the copied video
    # to that same origin so MP4 can discard AAC priming through its edit list;
    # placing AAC at a positive PTS instead exposes priming as an earlier start.
    args = ["-copyts", "-itsoffset", f"{float(-info.video_start):.6f}", "-i", source, "-i", sound,
            "-map", f"0:{info.video_stream}", "-map", "1:a:0", "-c:v", "copy",
            "-video_track_timescale", video_scale, "-movie_timescale", movie_scale,
            *AAC_AUDIO_ARGS, "-metadata:s:a:0", "language=zho",
            "-avoid_negative_ts", "disabled", "-movflags", "+faststart"]
    with _output(target) as temp:
        _ffmpeg(*args, temp)
        report = verify_video(source, temp)
        if not report.passed and report.same_pixels and report.same_timing:
            output_info = probe(temp)
            if output_info.video_duration > info.video_duration:
                end_ticks = (output_info.video_start + info.video_duration) / info.video_time_base
                if end_ticks.denominator == 1:
                    # The MOV muxer may use a B-frame packet's decode duration as its presentation extent.
                    bound = f"setts=pts=PTS:dts=DTS:duration=min(DURATION\\,{end_ticks.numerator}-PTS)"
                    _ffmpeg("-y", *args, "-bsf:v", bound, temp)
                    report = verify_video(source, temp)
        if not report.passed:
            raise ValueError(f"mux did not preserve the media timeline: {report}")
