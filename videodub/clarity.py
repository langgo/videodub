"""对已完成的配音做有限的原稿完整文本恢复。

保持同一说话人和已校验稿件，比较读回、时长与声学指标；
有未完成句段时跳过此阶段，不能用它代替正常配音和最终验收。
"""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
from math import isfinite
from uuid import uuid4

from .project import read_json, write_json, load_source, load_lines, digest, slice_pcm, _checked_path
from .pronunciation import PronunciationLexicon
from .prosody import contour_distance
from .pitch_calibration import median_error, MAX_IDENTITY_REGRESSION, MAX_SOURCE_CONTOUR_REGRESSION_ST
from .readback_text import compare_readback_variants
from .timeline import Span, P95_LIMIT_US
from .timing_slack import safe_windows, fitting_window, centered_lead
from .tts_process import frame_budget, VoiceFrameBudgetError, VoiceRuntimeError
from .progress import activity, progress
from .grouping import load_dubbing_lines
from .mix_preview import mixed_boundaries, preferred_shift
from .synthesis import (_key, _line_key, _read_result, _reference, _pronunciation_cache, _full_text_key,
                        _slack_key, _fit, _placement, MIN_TEMPO, MAX_TEMPO, SYNTHESIS_SEED_VERSION)

POLICY = 'full-text-clarity-v2'


def recover_clarity(job: Path, models, *, only: set[str] | None = None) -> set[str]:
    """在配音完整后有限重试原稿完整文本候选，返回实际替换的组 ID。"""
    if not callable(getattr(models, 'synthesize_with_full_text', None)):
        return set()
    release = getattr(models, '_release_text_runtime', None)
    if callable(release):
        release('_translator')
        release('_rewriter')
    manifest, lines = load_source(job), load_dubbing_lines(job)
    checkpoint = read_json(job / 'dubs.json')
    if checkpoint.get('issues') or checkpoint.get('pending'):
        return set()
    limits = safe_windows(lines, manifest['duration_us'])
    lexicon = PronunciationLexicon.load(job)
    path = job / 'clarity.json'
    previous = read_json(path).get('attempts', {}) if path.is_file() else {}
    attempts = dict(previous)
    changed = set()
    selected = [line for line in lines if only is None or line.id in only]
    for i, line in enumerate(selected):
        result = _read_result(job, checkpoint['results'][line.id])
        if result is None or 'best_effort' in result.notes or 'full_text_recovery' in result.notes:
            continue
        token = _key([POLICY, models.voice_identity, result.pcm_sha256, result.spoken, result.tts_input,
                      lexicon.fingerprint, asdict(limits[line.id])])
        if (attempts.get(line.id, {}).get('key') == token and attempts[line.id].get('status') in
                ('retained', 'recovered')):
            continue
        pcm = _checked_path(job, result.pcm)
        try:
            with activity(f'{line.id} 核对干净配音内容'):
                transcript = models.transcribe(pcm, 'Chinese')
        except (ValueError, RuntimeError) as exc:
            attempts[line.id] = {'key': token, 'status': 'verification_unavailable', 'error': str(exc)}
            write_json(path, {'policy': POLICY, 'attempts': attempts})
            continue
        comparison = compare_readback_variants(result.spoken, transcript, result.tts_input, quantity_reference=result.text)
        record = {'key': token, 'observed': transcript, 'error_rate': comparison.error_rate,
                  'raw_error_rate': comparison.raw_error_rate, 'evidence': comparison.evidence, 'candidates': []}
        attempts[line.id] = record
        if comparison.error_rate <= .30 or result.style_reference not in ('speaker', 'utterance'):
            record['status'] = 'retained'
            write_json(path, {'policy': POLICY, 'attempts': attempts})
            continue
        base, _ = _pronunciation_cache(job, line, _line_key(line, manifest, job, models.voice_identity), limits[line.id], lexicon)
        recovery_key = _full_text_key(base)
        with TemporaryDirectory(prefix='.clarity-', dir=job / 'dubs') as temp:
            temp = Path(temp)
            original = temp / 'source.wav'
            slice_pcm(job / 'prepared/vocals.wav', line.source_span, original)
            reference, ref_text, ref_hash = _reference(line, manifest, job)
            if result.style_reference == 'utterance':
                reference, ref_text, ref_hash = original, line.en, digest(original)
            source_pitch, old_pitch = models.pitch_profile(original), models.pitch_profile(pcm)
            old_shape = contour_distance(source_pitch, old_pitch)
            old_similarity = models.voice_similarity(reference, pcm)
            seed = int(_line_key(line, manifest, job, models.voice_identity, version=SYNTHESIS_SEED_VERSION)[:8], 16) + result.candidate
            choice = None
            runtime_failed = False
            for number in range(2):
                info = {'seed': seed + number}
                record['candidates'].append(info)
                raw, fitted = temp / f'raw-{number}.wav', temp / f'candidate-{number}.wav'
                try:
                    with activity(f'{line.id} 完整文本恢复候选 {number + 1}/2'):
                        models.synthesize_with_full_text(result.tts_input or result.spoken, reference, ref_text, raw,
                                                        seed + number, frame_budget(limits[line.id].end_us - limits[line.id].start_us))
                    speech = models.align(raw, result.tts_input or result.spoken, 'Chinese')
                    window = fitting_window(line.source_span, limits[line.id], speech.end_us - speech.start_us, MAX_TEMPO)
                    tempo, length, near = _fit(raw, speech, window.end_us - window.start_us, fitted,
                                               capacity_us=limits[line.id].end_us - limits[line.id].start_us,
                                               max_tempo=MAX_TEMPO)
                    lead = centered_lead(line.source_span, window, length)
                    placement = _placement(line, result.spoken, fitted, lead, window)
                    edges = mixed_boundaries(placement, line.source_span, job / 'prepared/background.wav', models.align, temp)
                    if max(map(abs, edges)) > P95_LIMIT_US:
                        shift = preferred_shift(*edges, lead, window.end_us - window.start_us - length)
                        if shift:
                            lead += shift
                            edges = mixed_boundaries(_placement(line, result.spoken, fitted, lead, window),
                                                     line.source_span, job / 'prepared/background.wav', models.align, temp)
                    readback = models.transcribe(fitted, 'Chinese')
                    checked = compare_readback_variants(result.spoken, readback, result.tts_input, quantity_reference=result.text)
                    pitch = models.pitch_profile(fitted)
                    shape = contour_distance(source_pitch, pitch)
                    similarity = models.voice_similarity(reference, fitted)
                    profiles = [p for p in (source_pitch, old_pitch, pitch) if p is not None]
                    values = [checked.error_rate, tempo, old_similarity, similarity, old_shape, shape,
                              *(q for p in profiles for q in p.quantiles_hz),
                              *(q for p in profiles for q in p.contour_st if q is not None)]
                    if (any(v is not None and not isfinite(v) for v in values)
                            or any(q <= 0 for p in profiles for q in p.quantiles_hz)):
                        info['status'], info['error'] = 'verification_unavailable', 'invalid voice or pitch features'
                        runtime_failed = True
                        break
                    info.update(tempo=tempo, observed=readback, error_rate=checked.error_rate,
                                similarity=similarity, contour_error_st=shape, deltas_us=edges)
                    if (source_pitch is None or old_pitch is None or pitch is None or old_shape is None or shape is None
                            or old_similarity is None or similarity is None
                            or checked.error_rate > .18 or max(map(abs, edges)) > P95_LIMIT_US
                            or not MIN_TEMPO <= tempo <= MAX_TEMPO
                            or similarity < old_similarity - MAX_IDENTITY_REGRESSION
                            or median_error(source_pitch, pitch) > median_error(source_pitch, old_pitch) + 1.0
                            or shape > old_shape + MAX_SOURCE_CONTOUR_REGRESSION_ST):
                        info['status'] = 'rejected'
                        continue
                    score = checked.error_rate + 1 - similarity + shape / 12
                    info['status'] = 'eligible'
                    if choice is None or score < choice[0]:
                        choice = (score, fitted, tempo, length, lead, edges, window, pitch, shape, similarity, seed + number, checked)
                except VoiceRuntimeError as exc:
                    info['status'], info['error'] = 'runtime_unavailable', str(exc)
                    runtime_failed = True
                    break
                except ValueError as exc:
                    info['status'], info['error'] = 'rejected', str(exc)
            if choice is None:
                record['status'] = 'runtime_unavailable' if runtime_failed else 'retained'
            else:
                _, fitted, tempo, length, lead, edges, window, pitch, shape, similarity, used_seed, checked = choice
                key = _slack_key(recovery_key, limits[line.id]) if window != line.source_span else recovery_key
                target = job / 'dubs' / key
                staged = temp / 'chosen'
                staged.mkdir()
                copyfile(fitted, staged / 'voice.wav')
                updated = replace(result, key=key, pcm=f'dubs/{key}/voice.wav', pcm_sha256=digest(staged / 'voice.wav'),
                                  tempo=tempo, duration_us=length, leading_hold_us=lead,
                                  preview_start_delta_us=edges[0], preview_end_delta_us=edges[1],
                                  dubbed_pitch_hz=pitch.quantiles_hz, dubbed_contour_st=pitch.contour_st,
                                  voice_similarity=similarity, contour_distance_st=shape,
                                  placement_window=window if window != line.source_span else None,
                                  notes=tuple(note for note in result.notes if note not in
                                              ('pitch_calibration', 'pause_filled', 'reference_tempo', 'timing_slack'))
                                        + ('full_text_recovery',) + (('timing_slack',) if window != line.source_span else ()),
                                  pitch_calibration=None, reference_trials=(),
                                  reference_tempo=None, pauses=None)
                # Build the complete immutable artifact before exposing its cache key.
                write_json(staged / 'result.json', asdict(updated))
                existing = _read_result(job, key) if target.exists() else None
                if target.exists() and existing is None:
                    # An older interrupted writer may have left an incomplete,
                    # inactive directory. Preserve its bytes away from this key.
                    target.rename(job / 'dubs' / f'.clarity-incomplete-{uuid4().hex}')
                if target.exists():
                    if existing != updated:
                        # Do not overwrite or activate an unverified older artifact.
                        # Keep the attempt retryable rather than declaring content failure.
                        record['status'] = 'existing_attempt_unverified'
                        write_json(path, {'policy': POLICY, 'attempts': attempts})
                        if runtime_failed:
                            break
                        continue
                else:
                    staged.rename(target)
                checkpoint['results'][line.id] = key
                write_json(job / 'dubs.json', checkpoint)
                record.update(status='recovered', result_key=key, seed=used_seed)
                changed.add(line.id)
        write_json(path, {'policy': POLICY, 'attempts': attempts})
        progress(i + 1, len(selected), unit='句', detail=f'{line.id} 普通话内容复核完成', task_done=True)
        if runtime_failed:
            break
    return changed
