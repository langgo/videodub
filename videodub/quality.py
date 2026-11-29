"""当前交付的技术复核与人工审核绑定。

技术通过但没有人工听审为 draft；两者通过才是 passed。
指纹检查防止旧报告被套用到新视频，声学和读回指标不替代语义听审。
"""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from subprocess import run
import re

from .media import VideoReport, verify_video
from .project import _checked_path, digest, load_lines, load_source, read_json, write_json
from .timeline import Cue, Span, check_alignment, write_srt
from .readback_text import compare_readback_variants
from .grouping import GROUPS_FILE, load_dubbing_lines

ARTIFACTS = ("dubbed.mp4", "en.srt", "zh.srt")
RATINGS = ("timbre", "prosody", "naturalness")
HUMAN_CHECKS = ("translation_faithful", "subtitles_match", "background_preserved", "no_english_bleed",
                "no_audio_artifacts", "each_speaker_listened")


@dataclass(frozen=True)
class QualityReport:
    """技术结果、审核疑点与交付状态；findings 需要听审，errors 会阻止通过。"""
    status: str
    technical: dict[str, bool]
    errors: tuple[str, ...]
    findings: tuple[dict, ...]
    artifacts: dict[str, str]
    alignment: dict | None
    output: str | None
    media: VideoReport | None = None
    readback_normalizations: tuple[dict, ...] = ()


def _normalize_readback_issues(issues: list[dict], dubs: list[dict] = ()) -> tuple[list[dict], tuple[dict, ...]]:
    inputs = {dub['id']: dub.get('tts_input') for dub in dubs}
    quantities = {dub['id']: dub.get('text') for dub in dubs}
    pending, normalized = [], []
    for issue in issues:
        if issue.get('kind') != 'dubbed_transcript_mismatch':
            pending.append(issue)
            continue
        comparison = compare_readback_variants(issue['suggested'], issue['observed'], inputs.get(issue['id']),
                                               quantity_reference=quantities.get(issue['id']))
        record = {**issue, 'previous_error_rate': issue.get('error_rate'),
                  'error_rate': comparison.error_rate, 'raw_error_rate': comparison.raw_error_rate,
                  'normalization_evidence': comparison.evidence}
        if comparison.error_rate > .18:
            pending.append(record)
        else:
            normalized.append(record)
    return pending, tuple(normalized)


def _export(job: Path) -> tuple[Path, dict]:
    pointer = read_json(job / "export.json")
    if pointer["path"] == ".":
        directory = job.resolve()
    else:
        directory = _checked_path(job / "exports", Path(pointer["path"]).name)
        if pointer["path"] != directory.relative_to(job.resolve()).as_posix():
            raise ValueError("invalid export path")
    render = directory / "render.json"
    if digest(render) != pointer["render_sha256"]:
        raise ValueError("export manifest has changed")
    details = read_json(render)
    if "dubs_sha256" not in details:
        raise ValueError("this export has no dubbing input fingerprint; re-export before verification")
    return directory, details


def _cues(rows: list[dict]) -> list[Cue]:
    return [Cue(**{**entry, "span": Span(**entry["span"])}) for entry in rows]


def _audio_ok(path: Path) -> bool:
    # Float decode catches AAC overshoot that would already be clipped in a PCM16 check.
    result = run(["ffmpeg", "-hide_banner", "-nostdin", "-v", "info", "-i", str(path), "-map", "0:a:0",
                  "-af", "aformat=sample_fmts=flt,astats=metadata=0:reset=0", "-f", "null", "-"],
                 text=True, capture_output=True, check=False)
    if result.returncode:
        return False
    overall = result.stderr.rsplit("Overall", 1)[-1]
    peak = re.search(r"Peak level dB:\s*([-\d.inf]+)", overall)
    return bool(peak and isfinite(float(peak.group(1))) and -65.0 < float(peak.group(1)) < 0.0)


def _review_errors(data: dict, artifacts: dict[str, str], findings: tuple[dict, ...]) -> list[str]:
    errors = []
    if data.get("schema") != 1:
        errors.append("invalid review schema")
    if data.get("artifacts") != artifacts:
        errors.append("human review is for different source, video or subtitle files")
    if not isinstance(data.get("reviewer"), str) or not data["reviewer"].strip():
        errors.append("reviewer name is required")
    if data.get("watched_full_video") is not True:
        errors.append("human review must cover the full video")
    scores, checks, decisions = (data.get(key) for key in ("ratings", "checks", "issue_resolutions"))
    if not isinstance(scores, dict):
        scores = {}
    if not isinstance(checks, dict):
        checks = {}
    if not isinstance(decisions, dict):
        decisions = {}
    for name in RATINGS:
        score = scores.get(name)
        if type(score) is not int or not 4 <= score <= 5:
            errors.append(f"human score {name} must be at least 4/5")
    for name in HUMAN_CHECKS:
        if checks.get(name) is not True:
            errors.append(f"human review check not passed: {name}")
    for finding in findings:
        reason = decisions.get(finding["key"], "")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"needs a timestamped human judgment: {finding['key']} ({finding['kind']})")
    return errors


def _findings(manifest: dict, observations: dict, render: dict) -> tuple[dict, ...]:
    items = []
    for group, values in (("source", manifest["issues"]), ("alignment", observations["issues"])):
        items.extend({**item, "key": f"{group}:{i + 1}"} for i, item in enumerate(values))
    original = {cue["id"]: cue for cue in observations["source"]}
    for dub in render["dubs"]:
        if 'alignment_outlier' in dub['notes']:
            cue = original[dub['id']]
            items.append({'key': f'alignment-outlier:{dub["id"]}', 'kind': 'alignment_outlier',
                          'id': dub['id'], 'span': cue['span'], 'chosen_text': dub['text'],
                          'preview_start_delta_us': dub.get('preview_start_delta_us'),
                          'preview_end_delta_us': dub.get('preview_end_delta_us')})
        if "reference_tempo" in dub["notes"]:
            cue = original[dub["id"]]
            items.append({"key": f"reference-tempo:{dub['id']}", "kind": "reference_tempo_recovery",
                          "id": dub["id"], "span": cue["span"], "chosen_text": dub["text"],
                          "reference_tempo": dub.get('reference_tempo')})
        if "source_retranslation" in dub["notes"]:
            cue = original[dub["id"]]
            items.append({"key": f"retranslate:{dub['id']}", "kind": "source_retranslation", "id": dub["id"],
                          "span": cue["span"], "source_text": cue["text"], "chosen_text": dub["text"]})
        if "duration_rewrite" in dub["notes"]:
            cue = original[dub["id"]]
            items.append({"key": f"rewrite:{dub['id']}", "kind": "duration_fitted_translation", "id": dub["id"],
                          "span": cue["span"], "source_text": cue["text"], "chosen_text": dub["text"],
                          "initial_tempo": dub.get("source_tempo_before_rewrite"), "final_tempo": dub["tempo"],
                          "target_units": dub.get("rewrite_target_units")})
        if dub.get("pitch_calibration") is not None:
            cue = original[dub["id"]]
            items.append({"key": f"pitch:{dub['id']}", "kind": "guarded_pitch_calibration", "id": dub["id"],
                          "span": cue["span"], "calibration": dub["pitch_calibration"]})
        if "pause_filled" in dub["notes"]:
            cue = original[dub["id"]]
            items.append({"key": f"pauses:{dub['id']}", "kind": "pause_filled_speech", "id": dub["id"],
                          "span": cue["span"], "chosen_text": dub["text"], "pauses": dub.get("pauses")})
        if "best_effort" in dub["notes"]:
            cue = original[dub["id"]]
            items.append({"key": f"best-effort:{dub['id']}", "kind": "best_effort_placement", "id": dub["id"],
                          "span": cue["span"], "source_text": cue["text"], "chosen_text": dub["text"],
                          "deviation": dub.get("deviation")})
    return tuple(items)


def _artifacts(manifest: dict, directory: Path) -> dict[str, str]:
    return {"source": manifest["source_sha256"], **{name: digest(directory / name) for name in ARTIFACTS}}


def review_template(job: Path) -> dict:
    manifest = load_source(job)
    directory, render = _export(job)
    alignment = read_json(directory / "alignment.json")
    findings = _findings(manifest, alignment, render)
    return {"schema": 1, "reviewer": "", "watched_full_video": False,
            "artifacts": _artifacts(manifest, directory),
            "ratings": {name: None for name in RATINGS}, "checks": dict.fromkeys(HUMAN_CHECKS, False),
            "issue_resolutions": {item["key"]: "" for item in findings},
            "listen": {"source": manifest["source_path"], "dubbed": str(directory / "dubbed.mp4"),
                       "findings": findings, "source_cues": alignment["source"]}}


def _audit(job: Path, manual: dict | None) -> QualityReport:
    technical, errors, artifacts = {}, [], {}
    findings = ()
    alignment = None
    directory = None
    video = None
    normalizations = ()

    def check(name: str, passed: bool, message: str) -> None:
        technical[name] = bool(passed)
        if not passed:
            errors.append(message)

    try:
        manifest = load_source(job)
        directory, render = _export(job)
        artifacts = _artifacts(manifest, directory)
        expected = render["artifacts"]
        check("artifact_identity", all(artifacts[name] == expected[name] for name in ARTIFACTS)
              and digest(directory / "alignment.json") == expected["alignment.json"],
              "an exported video, subtitle or alignment file changed")
        video = verify_video(Path(manifest["source_path"]), directory / "dubbed.mp4")
        check("frame_content", video.same_pixels, "decoded video frames changed")
        check("frame_timing", video.same_timing, "decoded video timestamps changed")
        check("track_and_container_duration", video.same_track_duration and video.same_container_duration,
              "video track or container duration changed")
        check("audio_coverage", video.audio_complete, "dubbed audio track does not cover the picture timeline")
        check("audio_levels", _audio_ok(directory / "dubbed.mp4"), "decoded audio is silent, too quiet or clips")
        observations = read_json(directory / "alignment.json")
        original, dubbed = _cues(observations["source"]), _cues(observations["dubbed"])
        scripted = [line.source_cue() for line in load_dubbing_lines(job)]
        english = _cues(observations.get('original_source', observations['source']))
        check("source_transcript", original == scripted and english == [line.source_cue() for line in load_lines(job)],
              "English audio timing does not match the current script")
        alignment_report = check_alignment(original, dubbed)
        alignment = asdict(alignment_report)
        check("speech_alignment", alignment_report.passed, "measured dubbed speech exceeds the alignment thresholds")
        from .synthesis import MIN_TEMPO, MAX_TEMPO

        if any(type(item.get('tempo')) not in (int, float) or not isfinite(item['tempo'])
               or not MIN_TEMPO <= item['tempo'] <= MAX_TEMPO for item in render['dubs']):
            technical['speech_alignment'] = False
            errors.append('dubbed voice tempo exceeds the synthesis thresholds')
        duration = manifest["duration_us"]
        spoken = {item["id"]: item["text"] for item in render["dubs"]}
        for language, cues in (("en", english), ("zh", dubbed)):
            correct = (directory / f"{language}.srt").read_text(encoding="utf-8") == write_srt(cues, duration)
            if language == "zh":
                correct = correct and {cue.id: cue.text for cue in cues} == spoken
            check(f"{language}_subtitles", correct, f"{language}.srt does not match measured speech and text")
        normalized_issues, normalizations = _normalize_readback_issues(observations['issues'], render['dubs'])
        findings = _findings(manifest, {**observations, 'issues': normalized_issues}, render)
        if manual is not None:
            errors.extend(_review_errors(manual, artifacts, findings))
        # Re-check the bound input versions after the expensive media verification.
        check("script_identity", (manifest["source_sha256"] == render["source_sha256"] and
                                  digest(job / "segments.json") == render["segments_sha256"] and
                                  digest(job / "dubs.json") == render["dubs_sha256"] and
                                  (digest(job / GROUPS_FILE) if (job / GROUPS_FILE).is_file() else None)
                                  == render.get('groups_sha256')),
              "the current script, dubbing checkpoint or source differs from the exported version")
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        errors.append(f"unable to verify export: {exc}")
    # 没有技术错误仍只是 draft；人工听审与当前产物绑定后才可能是 passed。
    status = "failed" if errors else ("draft" if manual is None else "passed")
    return QualityReport(status, technical, tuple(errors), findings, artifacts, alignment,
                         str(directory.relative_to(job.resolve())) if directory else None, video, normalizations)


def _persist(job: Path, result: QualityReport) -> QualityReport:
    write_json(job / "quality.json", asdict(result))
    if result.output is not None:
        write_json(_checked_path(job, result.output) / "quality.json", asdict(result))
    return result


def audit(job: Path) -> QualityReport:
    """复核当前产物并写入 quality.json；它会落盘，不是无副作用的查询。"""
    record = job / "review.json"
    if not job.is_dir():
        raise ValueError(f"job does not exist: {job}")
    try:
        manual = read_json(record) if record.is_file() else None
    except (OSError, ValueError) as exc:
        return _persist(job, QualityReport("failed", {}, (f"invalid review: {exc}",), (), {}, None, None))
    return _persist(job, _audit(job, manual))


def review(job: Path, review_path: Path) -> QualityReport:
    """先校验审核单与当前产物是否绑定，再保存人工审核及最终质量报告。"""
    manual = read_json(review_path)
    result = _audit(job, manual)
    write_json(job / "review.json", manual)
    return _persist(job, result)
