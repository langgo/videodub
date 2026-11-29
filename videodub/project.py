"""任务数据与前处理：源片身份、英文时间轴、参考音和中文译稿。

Line 是贯穿流水线的句段；source.json 记录源片及音轨指纹。
prepare 生成英文句段，translate 补充译文，JSON 检查点支持续跑。
"""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from subprocess import run
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from typing import Protocol
from urllib.parse import SplitResult, parse_qs, urlsplit
import json
import logging
import re
import sys
import wave

from .media import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH, _read_pcm, _sample, _wav_length, extract_audio, probe
from .timeline import Cue, Span
from .progress import activity, progress
from .symbols import (decimal_utterance, letter_sequence, number_utterance,
                      TranslationQualityError, target_text as _target_text)

SCHEMA_VERSION = 1
TURN_PAD_US = 150_000
STEM_CACHE_VERSION = 1
STEM_NAMES = ("source.wav", "vocals.wav", "background.wav")
BROWSER_NAMES = ("brave", "chrome", "chromium", "edge", "firefox", "opera", "safari", "vivaldi", "whale")
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


@dataclass(frozen=True)
class Line:
    """不可变的原始句段。

    source_span 是相对于视频零点的时间窗；en 是原文，zh 是字幕稿，
    zh_spoken 是朗读稿。ref_id 关联 source.json 中的说话人参考音。
    """
    id: str
    speaker: str
    # 原声时间窗使用统一视频零点；剪出的参考 WAV 则从自身零点开始。
    source_span: Span
    en: str
    # 字幕稿与朗读稿分开保存，读音提示还会在 TTS 输入层单独应用。
    zh: str = ""
    zh_spoken: str = ""
    ref_id: str | None = None  # 引用 source.json.references 中的 ID，不是文件路径。

    def __post_init__(self) -> None:
        Cue(self.id, self.source_span, self.en, self.speaker)
        if not self.speaker.strip() or any(not isinstance(v, str) for v in (self.zh, self.zh_spoken)):
            raise ValueError(f"line {self.id!r} has invalid speaker or translation")
        if self.ref_id is not None and not isinstance(self.ref_id, str):
            raise ValueError(f"line {self.id!r} has invalid ref_id")

    def source_cue(self) -> Cue:
        return Cue(self.id, self.source_span, self.en, self.speaker)


@dataclass(frozen=True)
class Turn:
    """说话人检测得到的时间区间；它不等同于识别后的完整句段。"""
    speaker: str
    span: Span


class PrepModels(Protocol):
    """前处理依赖的模型接口，方便用轻量实现测试任务逻辑。"""
    identity: str

    def separate(self, audio: Path, vocals: Path, background: Path) -> None: ...
    def diarize(self, audio: Path) -> list[Turn]: ...
    def transcribe(self, audio: Path) -> str: ...
    def align(self, audio: Path, text: str, language: str) -> Span: ...


class Translator(Protocol):
    def translate(self, text: str, *, before: str, after: str, glossary: dict[str, str]) -> str: ...


def digest(path: Path) -> str:
    """分块计算文件 SHA-256，按内容识别媒体和缓存，不把大文件一次读入内存。"""
    with path.open("rb") as file:
        result = sha256()
        for chunk in iter(lambda: file.read(1 << 20), b""):
            result.update(chunk)
        return result.hexdigest()


def read_json(path: Path, *, snapshot: bytes | None = None) -> dict:
    """读取 JSON 对象，支持 UTF-8 BOM；snapshot 用于读取已封存的输入字节。"""
    text = path.read_text(encoding="utf-8-sig") if snapshot is None else snapshot.decode("utf-8-sig")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return data


def write_json(path: Path, data: object) -> None:
    """先写同目录临时文件，再替换目标，避免中断留下半份 JSON。"""
    # 临时文件与目标同目录，替换时不会暴露只写了一半的检查点。
    with NamedTemporaryFile("w", dir=path.parent, prefix=".videodub-", encoding="utf-8", delete=False) as output:
        temp = Path(output.name)
        try:
            json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _validated_lines(lines: list[Line]) -> list[Line]:
    if not lines:
        raise ValueError("the transcript has no lines")
    if len({line.id for line in lines}) != len(lines):
        raise ValueError("duplicate line ID in segments.json")
    return sorted(lines, key=lambda line: (line.source_span.start_us, line.source_span.end_us, line.id))


def load_lines(job: Path, *, snapshot: bytes | None = None) -> list[Line]:
    """从 segments.json 或输入快照恢复 Line，并校验 ID、结构和时间顺序。"""
    data = read_json(job / "segments.json", snapshot=snapshot)
    if data.get("schema") != SCHEMA_VERSION or not isinstance(data.get("lines"), list):
        raise ValueError("invalid segments.json schema")
    try:
        lines = [Line(**{**item, "source_span": Span(**item["source_span"])}) for item in data["lines"]]
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid line in segments.json") from exc
    return _validated_lines(lines)


def save_lines(job: Path, lines: list[Line]) -> None:
    write_json(job / "segments.json", {"schema": SCHEMA_VERSION,
                                       "lines": [asdict(line) for line in _validated_lines(lines)]})


def _checked_path(parent: Path, relative: str) -> Path:
    path = (parent / relative).resolve()
    if not path.is_relative_to(parent.resolve()):
        raise ValueError(f"asset path is outside its project: {relative}")
    return path


def _legacy_source_timeline(job: Path, manifest: dict) -> bool:
    from .source_words import SOURCE_TIMELINE_VERSION

    timeline = manifest.get("source_timeline")
    if timeline is not None:
        if not isinstance(timeline, dict) or timeline.get("method") not in ("contextual", "turns"):
            raise ValueError("invalid source timeline metadata")
        return timeline["method"] == "contextual" and timeline.get("version") != SOURCE_TIMELINE_VERSION
    # Older contextual projects did not record the grouping algorithm version.
    return ("Qwen3-ASR" in manifest.get("models", "")
            or next((job / ".prepare-cache").glob("*/context-v1-*"), None) is not None)


def load_source(job: Path, *, verify: bool = True, allow_legacy_timeline: bool = False) -> dict:
    """读取源片清单，默认检查原片和准备音轨是否仍匹配保存的指纹。"""
    manifest = read_json(job / "source.json")
    if manifest.get("schema") != SCHEMA_VERSION:
        raise ValueError("invalid source.json schema")
    if not allow_legacy_timeline and _legacy_source_timeline(job, manifest):
        raise ValueError("English timeline needs revalidation; run prepare for this job before translate/dub/export")
    if verify:
        source = Path(manifest["source_path"])
        if not source.is_file() or digest(source) != manifest["source_sha256"]:
            raise ValueError("source video differs from its prepared identity")
        for name, fingerprint in manifest["assets"].items():
            path = _checked_path(job / "prepared", name)
            if not path.is_file() or digest(path) != fingerprint:
                raise ValueError(f"prepared asset missing or changed: {name}")
    return manifest


def _youtube_id(parts: SplitResult) -> str | None:
    if parts.hostname not in YOUTUBE_HOSTS or parts.port not in (None, 443):
        return None
    path = parts.path.strip("/")
    if parts.hostname == "youtu.be":
        candidate = path
    elif path == "watch":
        ids = parse_qs(parts.query).get("v", [])
        candidate = ids[0] if len(ids) == 1 else ""
    else:
        head, _, candidate = path.partition("/")
        if head not in ("shorts", "live"):
            return None
    return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else None


def check_source(job: Path, source: str | Path, *, source_sha256: str | None = None) -> None:
    """Reject a different input before changing any existing task state."""
    manifest_path, download_path = job / "source.json", job / "download.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else None
    download = read_json(download_path) if download_path.is_file() else None
    if manifest is None and download is None:
        return
    if isinstance(source, str) and "://" in source:
        if download is not None and download.get("url") != source:
            raise ValueError("download has a different source; specify a new --job directory")
        if manifest is not None and (download is None or
                not isinstance(manifest.get("source_sha256"), str) or
                download.get("sha256") != manifest.get("source_sha256")):
            raise ValueError("this job was prepared from a different source; specify a new --job directory")
    else:
        expected = manifest.get("source_sha256") if manifest is not None else download.get("sha256")
        if not isinstance(expected, str) or expected != (source_sha256 or digest(Path(source))):
            raise ValueError("this job already has a different source; specify a new --job directory")


def validate_download_options(url: str, cookies_from_browser: str | None) -> tuple[list[str], str | None]:
    """Validate URL/browser combinations without creating or changing a task."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ValueError("provide an HTTPS video URL without credentials")
    expected_id = _youtube_id(parts)
    browser_args = []
    if cookies_from_browser is not None:
        if cookies_from_browser not in BROWSER_NAMES:
            raise ValueError("provide a supported browser name without a profile path")
        if expected_id is None:
            raise ValueError("browser sign-in is only supported for a single direct YouTube video URL")
        browser_args = ["--cookies-from-browser", cookies_from_browser]
    return browser_args, expected_id


def _download_context(url: str, cookies_from_browser: str | None) -> tuple[str, list[str], str | None]:
    browser_args, expected_id = validate_download_options(url, cookies_from_browser)
    bundled = Path(sys.executable).parent / "yt-dlp"
    yt_dlp = str(bundled) if bundled.is_file() else "yt-dlp"
    return yt_dlp, browser_args, expected_id


def video_title(url: str, *, cookies_from_browser: str | None = None) -> str:
    yt_dlp, browser_args, expected_id = _download_context(url, cookies_from_browser)
    result = run([
        yt_dlp, "--ignore-config", "--no-playlist", "--skip-download", "--js-runtimes", "deno", *browser_args,
        "--socket-timeout", "15", "--retries", "2", "--extractor-retries", "1",
        "--print", '{"id":%(id)j,"title":%(title)j}', "--", url,
    ], capture_output=True, text=True, check=False)
    if result.returncode:
        if browser_args:
            raise ValueError(f"yt-dlp browser title lookup failed (exit {result.returncode}); browser diagnostics were not saved")
        raise ValueError(f"yt-dlp title lookup failed: {result.stderr.strip() or result.returncode}")
    try:
        rows = result.stdout.strip().splitlines()
        if len(rows) != 1:
            raise ValueError
        data = json.loads(rows[0])
        reported_id, title = data["id"], data["title"]
    except (ValueError, KeyError, TypeError):
        raise ValueError("yt-dlp returned invalid video title metadata") from None
    if not isinstance(reported_id, str) or (expected_id is not None and reported_id != expected_id):
        raise ValueError("yt-dlp returned a different video ID than the requested source")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("yt-dlp did not report a video title; specify --job")
    return title


def fetch(url: str, job: Path, *, cookies_from_browser: str | None = None) -> Path:
    yt_dlp, browser_args, expected_id = _download_context(url, cookies_from_browser)
    job = job.resolve()
    check_source(job, url)
    job.mkdir(parents=True, exist_ok=True)
    metadata = job / "download.json"
    if metadata.is_file():
        data = read_json(metadata)
        saved = _checked_path(job, data["path"])
        if (data["url"] == url and saved.is_file() and digest(saved) == data["sha256"]
                and (expected_id is None or data.get("video_id") == expected_id)):
            return saved
        raise ValueError("download has a different source; use a new job directory")
    with TemporaryDirectory(prefix=".download-", dir=job) as tmp:
        scratch = Path(tmp)
        result = run([
            yt_dlp, "--ignore-config", "--no-playlist", "--no-overwrites", "--js-runtimes", "deno", *browser_args,
            "--socket-timeout", "15", "--retries", "2", "--extractor-retries", "1", "--no-simulate",
            "-f", "bv*[ext=mp4][vcodec^=avc1]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
            "--merge-output-format", "mp4", "-o", str(scratch / "source.%(ext)s"),
            "--print", 'after_move:{"id":%(id)j,"path":%(filepath)j}', "--", url,
        ], capture_output=True, text=True, check=False)
        if result.returncode:
            detail = result.stderr.strip()
            if "sign in to confirm" in detail.casefold():
                if browser_args:
                    raise ValueError("YouTube still requires login; verify the selected browser can play this video")
                raise ValueError("YouTube requires login; use an authorized browser session or a local copy of this video")
            if browser_args:
                raise ValueError(f"yt-dlp browser download failed (exit {result.returncode}); browser diagnostics were not saved")
            raise ValueError(f"yt-dlp failed: {detail or result.returncode}")
        rows = result.stdout.strip().splitlines()
        if len(rows) != 1:
            raise ValueError("yt-dlp did not report exactly one completed video")
        try:
            video = json.loads(rows[0])
            reported_id = video["id"]
            candidate = Path(video["path"]).resolve()
        except (ValueError, TypeError, KeyError, OSError):
            raise ValueError("yt-dlp returned invalid download metadata") from None
        if not isinstance(reported_id, str) or (expected_id is not None and reported_id != expected_id):
            raise ValueError("yt-dlp returned a different video ID than the requested source")
        if candidate.parent != scratch or not candidate.is_file():
            raise ValueError("yt-dlp did not produce a video inside the project")
        if probe(candidate).audio_stream is None:
            raise ValueError("the downloaded video has no audio stream")
        target = job / candidate.name
        target.hardlink_to(candidate)
        write_json(metadata, {"url": url, "video_id": video["id"], "path": target.name,
                              "sha256": digest(target)})
        return target


def slice_pcm(source: Path, window: Span, dest: Path) -> None:
    """按视频时间轴上的微秒区间切取内部 PCM；只转换到采样帧，不改变语速。"""
    start, end = _sample(window.start_us), _sample(window.end_us)
    with wave.open(str(source), "rb") as audio, wave.open(str(dest), "wb") as piece:
        if not 0 <= start < end <= audio.getnframes():
            raise ValueError(f"invalid audio slice {window}")
        audio.setpos(start)
        piece.setparams((CHANNELS, SAMPLE_WIDTH, SAMPLE_RATE, end - start, "NONE", "not compressed"))
        for pos in range(start, end, 8192):
            amount = min(8192, end - pos)
            piece.writeframesraw(audio.readframes(amount))


def _intersection(first: Span, second: Span) -> Span | None:
    start, stop = max(first.start_us, second.start_us), min(first.end_us, second.end_us)
    return Span(start, stop) if start < stop else None


def _try_source_window(models: PrepModels, clip: Path, window: Span, turn: Span) -> tuple[str, Span | None, str | None]:
    text = models.transcribe(clip).strip()
    if not text:
        return "", None, "empty transcript"
    try:
        aligned = models.align(clip, text, "English")
    except ValueError as exc:
        return text, None, str(exc)
    absolute = Span(window.start_us + aligned.start_us, window.start_us + aligned.end_us)
    if absolute.end_us > window.end_us:
        return text, absolute, "alignment exceeds its audio window"
    if _intersection(absolute, turn) is None:
        return text, absolute, "alignment misses the detected speaker turn"
    return text, absolute, None


def _read_turn(stems: Path, models: PrepModels, turn: Turn, id_: str, duration_us: int,
               scratch: Path, job: Path) -> Line:
    padded = Span(max(0, turn.span.start_us - TURN_PAD_US), min(duration_us, turn.span.end_us + TURN_PAD_US))
    candidates = [("padded", padded)]
    if padded != turn.span:
        candidates.append(("strict", turn.span))
    details, clips = [], []
    for label, window in candidates:
        clip = scratch / f"{id_}-{label}.wav"
        slice_pcm(stems / "vocals.wav", window, clip)
        text, absolute, problem = _try_source_window(models, clip, window, turn.span)
        if problem is None and absolute is not None:
            return Line(id_, turn.speaker, absolute, text)
        detail = {"mode": label, "window": asdict(window), "text": text,
                  "detected": asdict(absolute) if absolute else None, "problem": problem}
        details.append(detail)
        clips.append(clip)
    diagnostics = job / "prepare-diagnostics"
    diagnostics.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix=f"{id_}-", dir=diagnostics))
    for clip, detail in zip(clips, details, strict=True):
        kept = folder / clip.name
        copyfile(clip, kept)
        detail["clip"] = str(kept.relative_to(job))
    failure = {"id": id_, "speaker": turn.speaker, "turn": asdict(turn.span), "attempts": details}
    write_json(folder / "failure.json", failure)
    write_json(job / "prepare-failure.json", failure)
    reason = "; ".join(f"{detail['mode']}: {detail['problem']}" for detail in details)
    raise ValueError(f"could not verify English transcript for {id_} at {turn.span.start_us}–{turn.span.end_us} µs ({reason})")


def _speech_lines(stems: Path, models: PrepModels, duration_us: int, job: Path,
                  checkpoint: Path) -> tuple[list[Line], list[dict], set[str]]:
    turns_path = checkpoint / "turns.json"
    if turns_path.is_file():
        turns = [Turn(item["speaker"], Span(**item["span"])) for item in read_json(turns_path)["turns"]]
    else:
        with activity("检测说话人与原声片段"):
            turns = sorted(models.diarize(stems / "vocals.wav"),
                           key=lambda turn: (turn.span.start_us, turn.span.end_us, turn.speaker))
        write_json(turns_path, {"turns": [asdict(turn) for turn in turns]})
    if not turns:
        raise ValueError("no speech was detected in the source audio")
    lines, issues = [], []
    overlapped = set()
    progress(0, len(turns), unit="段", detail="识别并对齐英文")
    with TemporaryDirectory(prefix=".turn-", dir=stems.parent) as scratch:
        for i, turn in enumerate(turns):
            id_ = f"u{i + 1:05}"
            progress(i, len(turns), unit="段", detail="识别并对齐英文", task=id_)
            if turn.span.end_us > duration_us:
                raise ValueError(f"speaker turn {id_} is outside the source timeline")
            for j in range(i):
                overlap = _intersection(turns[j].span, turn.span)
                if overlap is not None:
                    other_id = f"u{j + 1:05}"
                    issues.append({"kind": "overlapping_speech", "span": asdict(overlap), "lines": [other_id, id_]})
                    overlapped.update((other_id, id_))
            lines.append(_read_turn(stems, models, turn, id_, duration_us, Path(scratch), job))
            progress(i + 1, len(turns), unit="段", detail=f"已对齐 {id_}", task_done=True)
    return lines, issues, overlapped


def _references(stems: Path, lines: list[Line], overlapped: set[str]) -> tuple[list[Line], dict, list[dict]]:
    """为说话人选择干净参考音；不确定或重叠的句段不作为普通干净参考。"""
    refs, speakers, issues = {}, {}, []
    root = stems / "refs"
    root.mkdir()
    labels = sorted({line.speaker for line in lines})
    for speaker in labels:
        candidates = [line for line in lines if line.speaker == speaker and line.id not in overlapped]
        if not candidates:
            continue
        line = max(candidates, key=lambda item: item.source_span.end_us - item.source_span.start_us)
        ref_id = f"ref-{len(refs) + 1:04}"
        path = root / f"{ref_id}.wav"
        slice_pcm(stems / "vocals.wav", line.source_span, path)
        refs[ref_id] = {"line_id": line.id, "speaker": speaker, "text": line.en,
                        "path": str(path.relative_to(stems))}
        speakers[speaker] = ref_id
    for speaker in labels:
        if speaker in speakers:
            continue
        # A label whose every line overlaps another speaker's turn is usually a
        # diarization artifact. Lend it the voice it overlaps most, or failing that
        # the voice of the nearest labelled line, so the line is still dubbed
        # instead of stopping the whole video.
        own = [line for line in lines if line.speaker == speaker]
        others = [line for line in lines if line.speaker in speakers]
        borrowed = Counter()
        for line in own:
            gaps = [(max(line.source_span.start_us - other.source_span.end_us,
                         other.source_span.start_us - line.source_span.end_us, 0), other.speaker)
                    for other in others]
            if gaps:
                borrowed[min(gaps)[1]] += 1
        if not borrowed:
            issues.append({"kind": "missing_clean_reference", "speaker": speaker})
            continue
        donor = borrowed.most_common(1)[0][0]
        source = refs[speakers[donor]]
        ref_id = f"ref-{len(refs) + 1:04}"
        refs[ref_id] = {**source, "speaker": speaker, "borrowed_from": donor}
        speakers[speaker] = ref_id
        issues.append({"kind": "borrowed_reference", "speaker": speaker, "from": donor,
                       "lines": [line.id for line in lines if line.speaker == speaker]})
    return [replace(line, ref_id=speakers.get(line.speaker)) for line in lines], refs, issues


def _checked_stems(path: Path, duration_us: int) -> dict[str, str]:
    frames = _sample(duration_us)
    assets = {}
    for name in STEM_NAMES:
        asset = path / name
        if not asset.is_file() or _wav_length(asset) != frames:
            raise ValueError(f"{name} does not cover the prepared timeline")
        assets[name] = digest(asset)
    return assets


def _prepare_checkpoint(source: Path, job: Path, source_hash: str, duration_us: int, models: PrepModels) -> Path:
    key_data = {"version": STEM_CACHE_VERSION, "source_sha256": source_hash,
                "models": models.identity, "duration_us": duration_us}
    key = sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
    parent = job / ".prepare-cache"
    parent.mkdir(exist_ok=True)
    checkpoint = parent / key
    if checkpoint.is_dir():
        index = read_json(checkpoint / "stems.json")
        if index != {**key_data, "assets": _checked_stems(checkpoint, duration_us)}:
            raise ValueError("preparation cache has changed; use a new job directory")
        return checkpoint
    with TemporaryDirectory(prefix=".build-stems-", dir=parent) as folder:
        stage = Path(folder) / "stems"
        stage.mkdir()
        audio = stage / "source.wav"
        with activity("提取原始音轨"):
            extract_audio(source, audio)
        with activity("分离人声与背景音"):
            models.separate(audio, stage / "vocals.wav", stage / "background.wav")
        write_json(stage / "stems.json", {**key_data, "assets": _checked_stems(stage, duration_us)})
        stage.rename(checkpoint)
    return checkpoint


def _upgrade_source_timeline(job: Path, manifest: dict, lines: list[Line], models: PrepModels) -> None:
    """Certify unchanged legacy timelines from their raw observations, preserving edits."""
    from .source_words import CORE_US, PAD_US, SOURCE_TIMELINE_VERSION, scan_source_words

    rebuild = "source timeline changed or lacks complete evidence; use a new --job to rebuild; existing edits were preserved"
    checkpoints = []
    for path in (job / ".prepare-cache").glob("*/stems.json"):
        saved = read_json(path)
        if all(saved.get(key) == manifest[key] for key in ("source_sha256", "models", "duration_us")) \
                and saved.get("assets", {}).get("source.wav") == manifest["assets"]["source.wav"]:
            checkpoints.append(path.parent)
    if len(checkpoints) != 1:
        raise ValueError(rebuild)
    checkpoint, = checkpoints
    turns_path = checkpoint / "original-turns.json"
    context = checkpoint / f"context-v1-{CORE_US}-{PAD_US}"
    total = (manifest["duration_us"] + CORE_US - 1) // CORE_US
    if not turns_path.is_file() or any(not (context / f"context-{i:04}.json").is_file() for i in range(total)):
        raise ValueError(rebuild)
    turns = [Turn(item["speaker"], Span(**item["span"])) for item in read_json(turns_path)["turns"]]
    measured, issues, excluded = scan_source_words(job / "prepared" / "source.wav", turns, models,
                                                 manifest["duration_us"], checkpoint)
    if [line.source_cue() for line in measured] != [line.source_cue() for line in lines]:
        raise ValueError(rebuild)
    by_id = {line.id: line for line in measured}
    for ref in manifest["references"].values():
        line = by_id.get(ref["line_id"])
        if (line is None or line.id in excluded or line.en != ref["text"]
                or line.speaker not in (ref["speaker"], ref.get("borrowed_from"))):
            raise ValueError(rebuild)
    upgraded = {**manifest, "source_timeline": {"method": "contextual", "version": SOURCE_TIMELINE_VERSION},
                "issues": manifest["issues"] + [issue for issue in issues if issue not in manifest["issues"]]}
    write_json(job / "source.json", upgraded)


def prepare(source: Path, job: Path, models: PrepModels) -> list[Line]:
    """准备任务的原声数据与英文时间轴。

    复用内容指纹匹配的前处理检查点；新任务生成音轨、句段和参考音。
    返回 Line 列表，同时保存 segments.json、source.json 与 prepared/ 资产。
    """
    source = source.resolve(strict=True)
    job = job.resolve()
    source_hash = digest(source)
    check_source(job, source, source_sha256=source_hash)
    job.mkdir(parents=True, exist_ok=True)
    if (job / "source.json").exists():
        manifest = load_source(job, allow_legacy_timeline=True)
        if manifest["source_sha256"] != source_hash:
            raise ValueError("this job already has a different source")
        lines = load_lines(job)
        if _legacy_source_timeline(job, manifest):
            _upgrade_source_timeline(job, manifest, lines, models)
        progress(len(lines), len(lines), unit="句", detail="复用已校验的音轨和英文时间轴", reused=True, work_total=0)
        return lines
    prepared = job / "prepared"
    if prepared.exists() or (job / "segments.json").exists():
        raise ValueError("incomplete or existing project; use a new job directory")
    info = probe(source)
    checkpoint = _prepare_checkpoint(source, job, source_hash, info.duration_us, models)
    with TemporaryDirectory(prefix=".prepare-", dir=job) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        for name in STEM_NAMES:
            (stage / name).hardlink_to(checkpoint / name)
        if callable(getattr(models, "align_words", None)):
            from .source_words import SOURCE_TIMELINE_VERSION, scan_source_words

            source_timeline = {"method": "contextual", "version": SOURCE_TIMELINE_VERSION}
            original_audio = stage / "source.wav"
            turns_path = checkpoint / "original-turns.json"
            if turns_path.is_file():
                turns = [Turn(item["speaker"], Span(**item["span"])) for item in read_json(turns_path)["turns"]]
            else:
                with activity("检测说话人"):
                    turns = sorted(models.diarize(original_audio), key=lambda item: item.span.start_us)
                write_json(turns_path, {"turns": [asdict(turn) for turn in turns]})
            lines, issues, overlapped = scan_source_words(original_audio, turns, models, info.duration_us, checkpoint)
        else:
            source_timeline = {"method": "turns", "version": 1}
            lines, issues, overlapped = _speech_lines(stage, models, info.duration_us, job, checkpoint)
        lines, refs, reference_issues = _references(stage, lines, overlapped)
        assets = {str(path.relative_to(stage)): digest(path) for path in stage.rglob("*.wav")}
        stage.rename(prepared)
        save_lines(job, lines)
        write_json(job / "source.json", {"schema": SCHEMA_VERSION, "source_path": str(source),
                                         "source_sha256": source_hash, "duration_us": info.duration_us,
                                         "models": models.identity, "assets": assets, "references": refs,
                                         "source_timeline": source_timeline,
                                         "issues": issues + reference_issues})
    return _validated_lines(lines)


def translate(lines: list[Line], model: Translator, *, glossary: dict[str, str] | None = None) -> list[Line]:
    """补充空白译文，保持原 ID、说话人和时间窗。

    已填内容直接复用，独立数字/字母按字面处理，其余句段尝试批量翻译。
    返回新 Line 列表；调用方决定何时保存到 segments.json。
    """
    lines = _validated_lines(lines)
    done: list[Line | None] = [None] * len(lines)
    literals = [letter_sequence(line.en) or decimal_utterance(line.en) or number_utterance(line.en) for line in lines]
    pending = sum(not line.zh.strip() and literal is None for line, literal in zip(lines, literals, strict=True))
    progress(0, len(lines), unit="句", detail="翻译英文脚本", work_total=pending)

    def request(index: int, *, contextual: bool = True) -> dict:
        return {"text": lines[index].en, "before": lines[index - 1].en if contextual and index else "",
                "after": lines[index + 1].en if contextual and index + 1 < len(lines) else "", "glossary": glossary or {}}

    def overlong_fragment(index: int, text: str) -> bool:
        line = lines[index]
        seconds = line.source_span.end_us - line.source_span.start_us
        words = len(re.findall(r"[A-Za-z]+|\d+", line.en))
        # Conservative guard for the observed failure where a brief English fragment
        # leaks a paragraph of context into its Mandarin translation.
        visible = sum("\u3400" <= char <= "\u9fff" for char in text)
        return seconds <= 2_000_000 and 0 < words <= 8 and visible > max(14, 5 * words)

    def accept(index: int, text: str) -> None:
        text = text.strip()
        if not text or "\x00" in text:
            raise ValueError(f"invalid Mandarin translation for {lines[index].id}")
        done[index] = replace(lines[index], zh=text, zh_spoken=text)
        progress(index + 1, len(lines), unit="句", detail=f"{lines[index].id} 翻译完成", task_done=True)

    def translate_cue(index: int, result: str | None) -> str:
        if result is None:
            result = model.translate(**request(index))
        if not result.strip():
            raise ValueError(f'invalid Mandarin translation for {lines[index].id}')
        if overlong_fragment(index, result):
            short = getattr(model, 'retranslate_for_window', None)
            if callable(short):
                line = lines[index]
                width = line.source_span.end_us - line.source_span.start_us
                options = request(index)
                result = short(line, max(1, round(width * 4.5 / 1_000_000)), before=options['before'],
                               after=options['after'], glossary=options['glossary'])
            else:
                result = model.translate(**request(index, contextual=False))
            if not result.strip() or overlong_fragment(index, result):
                return ''
        return result

    for i, line in enumerate(lines):
        # 人工已填的稿件是输入，不重新翻译；独立符号句走确定性的字面读法。
        if line.zh.strip():
            done[i] = line
            progress(i + 1, len(lines), unit="句", detail=f"{line.id} 复用已有译稿", task_done=True, reused=True)
        elif (literal := literals[i]) is not None:
            done[i] = replace(line, zh=literal.display, zh_spoken=literal.spoken)
            progress(i + 1, len(lines), unit="句", detail=f"{line.id} 已按字面处理数字或字母", task_done=True, reused=True)

    todo = [i for i, line in enumerate(lines) if done[i] is None]
    # 模型的批量能力是可选的；异常时转回逐句，最终仍按原索引填回结果。
    translate_many = getattr(model, "translate_many", None)
    batch_size = getattr(model, "translation_batch_size", 1) if callable(translate_many) else 1
    batched = batch_size > 1
    for first in range(0, len(todo), batch_size if batched else 1):
        # The iterator's stride is fixed even after batch inference is disabled.
        group = todo[first:first + batch_size]
        for i in group:
            progress(i, len(lines), unit="句", detail="翻译英文脚本", task=lines[i].id)
        outputs: list[str | None] = [None] * len(group)
        if batched and len(group) > 1:
            try:
                values = list(translate_many([request(i) for i in group]))
                if len(values) != len(group) or not all(isinstance(value, str) for value in values):
                    raise ValueError("invalid translation batch result")
                outputs = [_target_text(value) or None for value in values]
            except (RuntimeError, ValueError) as exc:
                logging.getLogger(__name__).warning("Batch translation failed; retrying cues individually: %s", exc)
                batched = False
        for offset, i in enumerate(group):
            try:
                result = translate_cue(i, outputs[offset])
            except TranslationQualityError as exc:
                logging.getLogger(__name__).warning('%s translation needs source audio recovery: %s', lines[i].id, exc)
                result = ''
            if not result:
                done[i] = lines[i]
                progress(i + 1, len(lines), unit='句', detail=f'{lines[i].id} 译稿将在配音阶段自动修复',
                         task_done=True, warning=True)
                continue
            accept(i, result)
    if any(line is None for line in done):
        raise ValueError("translation did not produce every source line; script was not saved")
    return [line for line in done if line is not None]
