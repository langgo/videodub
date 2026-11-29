"""Run native speaker detection outside the interruptible CLI process."""
from dataclasses import asdict
from pathlib import Path
from subprocess import CalledProcessError, run
import sys

from .media import SAMPLE_RATE, _wav_length
from .project import Turn, write_json
from .timeline import Span


def detect(audio: Path, diar: Path, embed: Path, speakers: int) -> list[Turn]:
    import numpy as np
    import sherpa_onnx as sherpa

    config = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(diar), window_shift_ratio=0.1),
            num_threads=2,
        ),
        embedding=sherpa.SpeakerEmbeddingExtractorConfig(model=str(embed), num_threads=2),
        clustering=sherpa.FastClusteringConfig(num_clusters=speakers, threshold=0.5),
        min_duration_on=0.2,
        min_duration_off=0.28,
    )
    if not config.validate():
        raise ValueError("invalid Sherpa-ONNX diarization assets")
    config = sherpa.OfflineSpeakerDiarization(config)

    rate = config.sample_rate
    result = run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(audio), "-ac", "1", "-ar", str(rate),
                  "-f", "f32le", "-"], check=True, capture_output=True)
    waveform = np.frombuffer(result.stdout, dtype="<f4").copy()
    result = config.process(waveform).sort_by_start_time()
    limit_us = round(_wav_length(audio) * 1_000_000 / SAMPLE_RATE)
    turns = []
    for region in result:
        start, stop = max(0, round(region.start * 1_000_000)), min(limit_us, round(region.end * 1_000_000))
        speaker = f"speaker-{region.speaker:02d}"
        while stop - start > 12_000_000:
            # Choose the quietest .15 s midpoint between seven and eleven seconds into a long turn.
            points = range(start + 7_000_000, min(start + 11_000_000, stop - 1_000_000), 25_000)
            cut = min(points, key=lambda p: float(np.linalg.norm(waveform[
                (p - 75_000) * rate // 1_000_000:(p + 75_000) * rate // 1_000_000])))
            turns.append(Turn(speaker, Span(start, cut)))
            start = cut
        if stop > start:
            turns.append(Turn(speaker, Span(start, stop)))
    return turns

def main(audio: str, diar: str, embed: str, speakers: str, output: str) -> None:
    try:
        turns = detect(Path(audio), Path(diar), Path(embed), int(speakers))
    except CalledProcessError as exc:
        if exc.stderr:
            print(exc.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        raise
    write_json(Path(output), {"turns": [asdict(turn) for turn in turns]})


if __name__ == "__main__":
    main(*sys.argv[1:])
