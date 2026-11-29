"""生成独立的背景音候选作业，保留原任务。

先验证语音估计与原始 PCM 时钟一致，再按源词时间窗处理背景和参考音；
新候选仍需重新配音、导出和听审。
"""

from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from subprocess import run
from tempfile import TemporaryDirectory
import wave

from .dialogue_bed import build_dialogue_bed
from .media import SAMPLE_RATE, _check_wav, _sample, _wav_length
from .project import _checked_path, digest, load_lines, load_source, read_json, save_lines, slice_pcm, write_json
from .source_words import CORE_US, PAD_US, AlignedWord, reconcile_source_words
from .timeline import Span

RNNOISE_DELAY_SAMPLES = 480


def _owned_words(job: Path, source: dict) -> list[Span]:
    matching = []
    for stems in (job / ".prepare-cache").glob("*/stems.json"):
        data = read_json(stems)
        if (data.get("source_sha256") == source["source_sha256"] and data.get("duration_us") == source["duration_us"]
                and data.get("models") == source["models"]
                and data.get("assets", {}).get("source.wav") == source["assets"]["source.wav"]):
            path = stems.parent / f"context-v1-{CORE_US}-{PAD_US}"
            if path.is_dir():
                matching.append(path)
    if len(matching) != 1:
        raise ValueError("a single original word-timing checkpoint from prepare is required")
    contexts = []
    total = source["duration_us"]
    for i, first in enumerate(range(0, total, CORE_US)):
        last = min(total, first + CORE_US)
        window = Span(max(0, first - PAD_US), min(total, last + PAD_US))
        file = matching[0] / f"context-{i:04}.json"
        if not file.is_file():
            raise ValueError(f"source word checkpoint is incomplete at {first} µs")
        data = read_json(file)
        if data.get("window") != asdict(window) or not isinstance(data.get("words"), list):
            raise ValueError(f"source word checkpoint is inconsistent at {first} µs")
        words = []
        for word in data["words"]:
            a, b = word["start_us"], word["end_us"]
            if not window.start_us <= a <= b <= window.end_us:
                raise ValueError(f"source word outside its verified window at {first} µs")
            words.append(AlignedWord(**word))
        contexts.append(words)
    words, _ = reconcile_source_words(contexts, total)
    spans = [Span(word.start_us, word.end_us) for word in words if word.end_us > word.start_us]
    if not spans:
        raise ValueError("word checkpoint has no positive speech intervals")
    return spans


def _estimate_speech(source: Path, model: Path, scratch: Path) -> Path:
    model_copy = scratch / "rnnoise.rnnn"
    copyfile(model, model_copy)
    frames = _wav_length(source)
    output = scratch / "estimated.wav"
    stop = frames + RNNOISE_DELAY_SAMPLES
    filters = (f"apad=pad_len={2 * RNNOISE_DELAY_SAMPLES},arnndn=m=rnnoise.rnnn:mix=1,"
               f"atrim=start_sample={RNNOISE_DELAY_SAMPLES}:end_sample={stop},asetpts=PTS-STARTPTS")
    result = run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-af", filters,
                  "-c:a", "pcm_s16le", str(output)], cwd=scratch, capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError(f"RNNoise separation failed: {result.stderr.strip()}")
    return output


def _speech_clock(original: Path, speech: Path, lines) -> list[dict]:
    import numpy as np
    from scipy.signal import correlate

    context = 960
    anchors = [line for line in lines if line.source_span.end_us - line.source_span.start_us >= 500_000]
    # Spread checks over the entire audio, not just the opening.
    selected = [anchors[i] for i in sorted({round(j * (len(anchors) - 1) / 5) for j in range(6)})] if anchors else []
    markers = []
    with wave.open(str(original), "rb") as raw, wave.open(str(speech), "rb") as voice:
        _check_wav(raw, original)
        _check_wav(voice, speech)
        count = raw.getnframes()
        if voice.getnframes() != count:
            raise ValueError("aligned speech estimate does not have the exact source sample count")

        def mono(file, start, length):
            file.setpos(start)
            return np.frombuffer(file.readframes(length), dtype="<i2").reshape(-1, 2).astype(float).mean(axis=1)

        for line in selected:
            mid = _sample((line.source_span.start_us + line.source_span.end_us) // 2)
            size = SAMPLE_RATE // 2
            start = max(context, min(mid - size // 2, count - size - context))
            if start + size + context > count:
                continue
            reference = mono(raw, start, size)
            reference -= reference.mean()
            if np.linalg.norm(reference) < 1e-6:
                continue
            local = mono(voice, start - context, size + 2 * context)
            local -= local.mean()
            corr = correlate(local, reference, mode="valid", method="fft")
            best = int(np.argmax(corr))
            if corr[context] >= corr[best] * (1 - 1e-6):
                best = context
            denom = np.linalg.norm(reference) * np.linalg.norm(local[best:best + size])
            similarity = float(corr[best] / denom) if denom else 0.0
            if similarity >= 0.6:
                markers.append({"id": line.id, "offset_samples": best - context, "correlation": round(similarity, 6)})
    if not markers or len(markers) < min(3, len(selected)) or any(abs(m["offset_samples"]) > 2 for m in markers):
        raise ValueError("could not verify that the speech estimate is aligned to the original sample clock")
    return markers


def fork_background(base: Path, dest: Path, *, speech: Path | None = None, rnnoise_model: Path | None = None) -> dict:
    """用已对齐的语音估计创建独立候选任务，不覆盖原任务的音轨或配音。"""
    if (speech is None) == (rnnoise_model is None):
        raise ValueError("select exactly one aligned speech estimate or RNNoise model")
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(dest)
    base, dest = base.resolve(), dest.resolve()
    if dest.is_relative_to(base):
        raise ValueError("candidate job must be separate from the original job")
    source = load_source(base)
    lines = load_lines(base)
    words = _owned_words(base, source)
    raw = base / "prepared" / "source.wav"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bed-candidate-", dir=dest.parent) as temp:
        scratch = Path(temp)
        estimate = (speech.resolve(strict=True) if speech is not None else
                    _estimate_speech(raw, rnnoise_model.resolve(strict=True), scratch))
        markers = _speech_clock(raw, estimate, lines)
        stage = scratch / "job"
        prepared = stage / "prepared"
        (prepared / "refs").mkdir(parents=True)
        copyfile(raw, prepared / "source.wav")
        copyfile(estimate, prepared / "vocals.wav")
        bed = build_dialogue_bed(prepared / "source.wav", prepared / "vocals.wav", words, prepared / "background.wav")
        by_id = {line.id: line for line in lines}
        for reference in source["references"].values():
            line = by_id[reference["line_id"]]
            if (line.speaker, line.en) != (reference["speaker"], reference["text"]):
                raise ValueError("prepared reference transcript differs from the current script")
            slice_pcm(prepared / "vocals.wav", line.source_span, _checked_path(prepared, reference["path"]))
        assets = {str(path.relative_to(prepared)): digest(path) for path in prepared.rglob("*.wav")}
        evidence = {"source_sha256": source["source_sha256"], "speech_estimate_sha256": assets["vocals.wav"],
                    "candidate_sha256": assets["background.wav"], "clock_checks": markers, "bed": asdict(bed),
                    "word_windows": len(words), "approval": "pending full listening review"}
        if rnnoise_model is not None:
            evidence["rnnoise_model_sha256"] = digest(scratch / "rnnoise.rnnn")
        source["assets"] = assets
        source["models"] += "; word-protected background candidate v1"
        source["issues"].append({"kind": "background_candidate_listening_required",
                                 "span": {"start_us": 0, "end_us": source["duration_us"]}})
        save_lines(stage, lines)
        write_json(stage / "source.json", source)
        write_json(stage / "background-evidence.json", evidence)
        stage.rename(dest)
    return evidence
