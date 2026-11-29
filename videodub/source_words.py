"""把有重叠的识别窗口整理成源词时间轴，再按语句和说话人分段。

对齐结果先是片段内的相对时间，本模块加上窗口偏移得到全片时间。
同一个词的重复观测与原文真正重复的词需要区别处理；疑点保留为审核项。
"""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol
import logging
import re
import unicodedata

from .project import Line, Turn, read_json, slice_pcm, write_json
from .timeline import Span
from .progress import activity, progress

CORE_US = 12_000_000
PAD_US = 1_000_000
ALIGNER_STEP_US = 40_000
# 原始窗口观测与派生句段/参考音分开版本化，重分段不必重复所有识别。
SOURCE_TIMELINE_VERSION = 6
PHRASE_PAUSE_US = 520_000
PHRASE_TARGET_US = 10_000_000
PHRASE_TAIL_US = 1_500_000
CLAUSE_PAUSE_US = 300_000
CLAUSE_PREFIX_US = 4_000_000
CLAUSE_SUFFIX_US = 2_000_000
CLAUSE_CONNECTORS = {"and", "but", "or", "so", "yet"}
SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")


@dataclass(frozen=True)
class AlignedWord:
    """一条带微秒边界的词观测；不同阶段需区分窗口内时间和全片时间。"""
    text: str
    start_us: int
    end_us: int

    def __post_init__(self) -> None:
        if not self.text.strip() or not 0 <= self.start_us <= self.end_us:
            raise ValueError("invalid aligned word")


class ContextModels(Protocol):
    def transcribe(self, clip: Path) -> str: ...
    def align_words(self, clip: Path, text: str, language: str) -> list[AlignedWord]: ...


def _word_key(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _display_tokens(text: str) -> list[str]:
    tokens = []
    for token in text.split():
        if _word_key(token):
            tokens.append(token)
        elif tokens:
            tokens[-1] += token
    return tokens


def restore_display(text: str, words: list[AlignedWord]) -> list[AlignedWord]:
    tokens = _display_tokens(text)
    if [_word_key(token) for token in tokens] != [_word_key(word.text) for word in words]:
        return words
    return [replace(word, text=token) for word, token in zip(words, tokens, strict=True)]


def _overlap(a: int, b: int, c: int, d: int) -> int:
    return max(0, min(b, d) - max(a, c))


def _speech_context(audio: Path, models: ContextModels, window: Span, path: Path, clip: Path,
                    *, transcript: str | None = None) -> dict:
    recorded_window = asdict(window)
    if path.is_file():
        saved = read_json(path)
        if saved["window"] != recorded_window:
            raise ValueError("context cache does not match its audio window")
        return saved
    if transcript is None:
        slice_pcm(audio, window, clip)
        transcript = models.transcribe(clip)
    text = transcript.strip()
    warnings = []
    measured = []
    if text:
        try:
            aligned = models.align_words(clip, text, "English")
        except ValueError as exc:
            warnings.append({"kind": "source_context_alignment_failed", "span": recorded_window,
                             "text": text, "reason": str(exc)})
        else:
            if _word_key(text) != _word_key(" ".join(word.text for word in aligned)):
                warnings.append({"kind": "source_context_text_mismatch", "span": recorded_window, "text": text})
            for word in restore_display(text, aligned):
                # align_words 返回局部 WAV 时间，加窗口起点后才是视频时间轴。
                start, end = window.start_us + word.start_us, window.start_us + word.end_us
                if start > window.end_us or end > window.end_us + ALIGNER_STEP_US:
                    warnings.append({"kind": "source_word_outside_audio", "span": recorded_window,
                                     "text": word.text, "detected": {"start_us": start, "end_us": end}})
                    continue
                measured.append(AlignedWord(word.text, start, min(window.end_us, end)))
    result = {"window": recorded_window, "raw_text": text, "words": [asdict(word) for word in measured],
              "warnings": warnings}
    write_json(path, result)
    return result


def _match_window_words(left: list[AlignedWord], right: list[AlignedWord]) -> list[tuple[int, int]]:
    # Match in transcript order, once per observation. Timing breaks ties between
    # repeated words, which must never be collapsed merely because text matches.
    scores = [[(0, 0)] * (len(right) + 1) for _ in range(len(left) + 1)]
    matches = {}
    for i in range(len(left) - 1, -1, -1):
        for j in range(len(right) - 1, -1, -1):
            a, b = left[i], right[j]
            overlap = _overlap(a.start_us, a.end_us, b.start_us, b.end_us)
            shorter = min(a.end_us - a.start_us, b.end_us - b.start_us)
            # A window can observe the same token at its exact start but not measure its end.
            supported = (overlap > 0 and overlap * 2 >= shorter) or (shorter == 0 and a.start_us == b.start_us)
            if _word_key(a.text) == _word_key(b.text) and supported:
                count, support = scores[i + 1][j + 1]
                matches[i, j] = count + 1, support + overlap
            scores[i][j] = max(scores[i + 1][j], scores[i][j + 1], matches.get((i, j), (0, 0)))
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if (i, j) in matches and scores[i][j] == matches[i, j]:
            result.append((i, j))
            i, j = i + 1, j + 1
        elif scores[i + 1][j] >= scores[i][j + 1]:
            i += 1
        else:
            j += 1
    return result


def reconcile_source_words(contexts: list[list[AlignedWord]], duration_us: int,
                           *, core_us: int = CORE_US) -> tuple[list[AlignedWord], list[dict]]:
    """按文本顺序与时间匹配重叠窗口的观测，返回源词和边界疑点。

    仅合并同一词的重复观测，保留原文真正重复的词。
    """
    groups: list[list[tuple[int, AlignedWord]]] = []
    previous: list[int] = []
    issues = []
    for index, words in enumerate(contexts):
        pairs = _match_window_words(contexts[index - 1], words) if index else []
        assigned = {j: previous[i] for i, j in pairs}
        current = []
        for j, word in enumerate(words):
            group = assigned.get(j)
            if group is None:
                group = len(groups)
                groups.append([])
            groups[group].append((index, word))
            current.append(group)
        if index:
            prior_words = contexts[index - 1]
            paired_left, paired_right = {i for i, _ in pairs}, {j for _, j in pairs}
            conflicting = []
            for i, a in enumerate(prior_words):
                for j, b in enumerate(words):
                    left_matched, right_matched = i in paired_left, j in paired_right
                    if left_matched and right_matched:
                        continue
                    overlap = _overlap(a.start_us, a.end_us, b.start_us, b.end_us)
                    shorter = min(a.end_us - a.start_us, b.end_us - b.start_us)
                    # Preserve the unmatched observation, but flag when a matched
                    # word already covers substantial audio from that other group.
                    # A slight alignment overlap is not enough for a matched pair.
                    if overlap and (not (left_matched or right_matched) or overlap * 2 >= shorter):
                        conflicting.append((a, b))
            if conflicting:
                evidence = [word for pair in conflicting for word in pair]
                issues.append({"kind": "source_context_boundary_mismatch",
                               "span": {"start_us": min(word.start_us for word in evidence),
                                        "end_us": max(word.end_us for word in evidence)},
                               "contexts": [index - 1, index],
                               "words": [asdict(word) for word in evidence]})
        previous = current

    result = []
    for group in groups:
        owned = [(index, word) for index, word in group
                 if index * core_us <= (word.start_us + word.end_us) // 2 < min((index + 1) * core_us, duration_us)
                 or (word.start_us + word.end_us) // 2 == min((index + 1) * core_us, duration_us) == duration_us]
        timed = [item for item in group if item[1].end_us > item[1].start_us]
        owned_timed = [item for item in owned if item[1].end_us > item[1].start_us]
        _, word = max(owned_timed or timed or owned or group,
                      key=lambda item: (item[1].end_us - item[1].start_us, -item[0]))
        result.append(word)
        if not owned and len(group) == 1:
            issues.append({"kind": "source_context_boundary_mismatch",
                           "span": {"start_us": word.start_us, "end_us": word.end_us},
                           "text": word.text, "contexts": [group[0][0]],
                           "reason": "word only observed outside its owning context"})
    return sorted(result, key=lambda word: (word.start_us, word.end_us)), issues


def _group_words(words: list[AlignedWord], turns: list[Turn]) -> list[list[AlignedWord]]:
    """按可靠说话人切换、停顿和句长组织词；尾句宽限避免留下无法翻译的短碎片。"""
    voices = [_speaker(Span(word.start_us, max(word.start_us + 1, word.end_us)), turns) for word in words]
    phrases = []
    current: list[AlignedWord] = []
    current_speaker = None

    def continuation(index: int):
        previous_end = words[index].start_us
        for j in range(index, len(words)):
            word = words[j]
            if word.start_us - previous_end >= PHRASE_PAUSE_US or voices[j] != (current_speaker, True):
                return
            yield word
            if SENTENCE_END.search(word.text):
                return
            previous_end = max(previous_end, word.end_us)

    def can_finish_tail(index: int, deadline: int) -> bool:
        # A length-based cut should not leave a few words from the same sentence
        # in their own untranslatable window. The grace ends at a fixed time.
        for word in continuation(index):
            if word.end_us > deadline:
                return False
            if SENTENCE_END.search(word.text):
                return True
        return False

    for i, word in enumerate(words):
        speaker, attributed = voices[i]
        if current:
            start = current[0].start_us
            previous_end = max(item.end_us for item in current)
            gap = word.start_us - previous_end
            elapsed = word.start_us - start
            ending = bool(SENTENCE_END.search(current[-1].text))
            speaker_change = attributed and current_speaker is not None and speaker != current_speaker
            length_cut = elapsed >= PHRASE_TARGET_US and (ending or not can_finish_tail(
                i, start + PHRASE_TARGET_US + PHRASE_TAIL_US))
            # 长度切分要让完整句尾有有限宽限，避免切出只有几个词的孤立短窗。
            clause_cut = (gap >= CLAUSE_PAUSE_US and elapsed >= CLAUSE_PREFIX_US
                          and current[-1].text.endswith((",", ";")) and word.text.casefold() in CLAUSE_CONNECTORS
                          and any(w.end_us - word.start_us >= CLAUSE_SUFFIX_US for w in continuation(i)))
            if speaker_change or (gap >= 0 and (gap >= PHRASE_PAUSE_US or length_cut or clause_cut
                                                or (ending and elapsed >= 650_000))):
                phrases.append(current)
                current = []
                current_speaker = None
        current.append(word)
        if attributed:
            current_speaker = speaker
    if current:
        phrases.append(current)
    return phrases


def _speaker(span: Span, turns: list[Turn]) -> tuple[str, bool]:
    evidence: dict[str, int] = defaultdict(int)
    for turn in turns:
        support = _overlap(span.start_us, span.end_us, turn.span.start_us, turn.span.end_us)
        if support:
            evidence[turn.speaker] += support
    if evidence:
        label, duration = max(evidence.items(), key=lambda item: item[1])
        return label, len(evidence) == 1 and duration >= (span.end_us - span.start_us) / 2
    if not turns:
        return "speaker-unknown", False
    closest = min(turns, key=lambda turn: max(span.start_us - turn.span.end_us, turn.span.start_us - span.end_us, 0))
    return closest.speaker, False


def scan_source_words(audio: Path, turns: list[Turn], models: ContextModels, duration_us: int,
                      checkpoint: Path, *, core_us: int = CORE_US, pad_us: int = PAD_US
                      ) -> tuple[list[Line], list[dict], set[str]]:
    """识别带上下文的窗口并生成全片英文句段。

    返回值依次为 Line 列表、审核问题、不能作为干净参考音的句段 ID 集合。
    """
    if core_us <= 0 or pad_us < 0 or duration_us <= 0:
        raise ValueError("invalid contextual source timeline")
    cache = checkpoint / f"context-v1-{core_us}-{pad_us}"
    cache.mkdir(exist_ok=True)
    contexts, issues = [], []
    total = (duration_us + core_us - 1) // core_us
    pending = sum(not (cache / f"context-{i:04}.json").is_file() for i in range(total))
    progress(0, total, unit="窗口", detail="识别并对齐英文时间轴", work_total=pending)
    transcribe_many = getattr(models, "transcribe_many", None)
    batch_size = getattr(models, "source_asr_batch_size", 1) if callable(transcribe_many) else 1
    batch_enabled = batch_size > 1
    with TemporaryDirectory(prefix=".context-", dir=checkpoint) as folder:
        for offset in range(0, total, batch_size):
            group = []
            for i in range(offset, min(offset + batch_size, total)):
                first, last = i * core_us, min((i + 1) * core_us, duration_us)
                window = Span(max(0, first - pad_us), min(duration_us, last + pad_us))
                stem = f"context-{i:04}"
                path, clip = cache / f"{stem}.json", Path(folder) / f"{stem}.wav"
                group.append((i, first, last, window, path, clip, path.is_file()))
            transcripts = {}
            new = [(window, clip) for _, _, _, window, _, clip, reused in group if not reused]
            if batch_enabled and len(new) > 1:
                for window, clip in new:
                    slice_pcm(audio, window, clip)
                try:
                    with activity(f"批量识别英文（{len(new)} 个窗口）"):
                        values = list(transcribe_many([clip for _, clip in new]))
                        if len(values) != len(new) or not all(isinstance(value, str) for value in values):
                            raise ValueError("invalid contextual ASR batch result")
                    transcripts = dict(zip((clip for _, clip in new), values, strict=True))
                except (RuntimeError, ValueError) as exc:
                    logging.getLogger(__name__).warning("Batch source ASR failed; retrying windows individually: %s", exc)
                    batch_enabled = False
            for i, first, last, window, path, clip, reused in group:
                progress(i, total, unit="窗口", detail="识别并对齐英文时间轴", task=clip.stem)
                observed = _speech_context(audio, models, window, path, clip, transcript=transcripts.get(clip))
                issues.extend(observed["warnings"])
                contexts.append([AlignedWord(**row) for row in observed["words"]])
                progress(i + 1, total, unit="窗口", detail="英文时间轴", task_done=True, reused=reused)
    words, boundary_issues = reconcile_source_words(contexts, duration_us, core_us=core_us)
    # 原始窗口允许重叠；统一源词之后才切句和选择参考音。
    issues.extend(boundary_issues)
    if not words:
        raise ValueError("no contextual English words were verified in the source")
    for turn in turns:
        a, b = turn.span.start_us, turn.span.end_us
        if b - a < 450_000:
            continue
        if not any(_overlap(a, b, word.start_us, word.end_us) or a <= word.start_us < b for word in words):
            issues.append({"kind": "source_speech_without_words", "span": asdict(turn.span), "speaker": turn.speaker})
    lines, overlapped = [], set()
    for i, phrase in enumerate(_group_words(words, turns), 1):
        start, stop = phrase[0].start_us, max(item.end_us for item in phrase)
        id_ = f"u{i:05}"
        if start == stop:
            issues.append({"kind": "source_phrase_missing_duration", "span": {"start_us": start, "end_us": stop},
                           "text": " ".join(word.text for word in phrase)})
            continue
        span = Span(start, stop)
        speaker, attributed = _speaker(span, turns)
        word_speakers = [_speaker(Span(word.start_us, max(word.start_us + 1, word.end_us)), turns)
                         for word in phrase]
        if not attributed or any(not certain or label != speaker for label, certain in word_speakers):
            issues.append({"kind": "source_speaker_uncertain", "span": asdict(span), "lines": [id_]})
            overlapped.add(id_)
        if any(_overlap(start, stop, issue["span"]["start_us"], issue["span"]["end_us"])
               for issue in boundary_issues):
            overlapped.add(id_)
        relevant = [item for item in turns if
                    _overlap(span.start_us, span.end_us, item.span.start_us, item.span.end_us) >= 500_000]
        speakers = {item.speaker for item in relevant}
        if len(speakers) > 1 and any(
            a.speaker != b.speaker and min(a.span.end_us, b.span.end_us, span.end_us)
            - max(a.span.start_us, b.span.start_us, span.start_us) >= 350_000 for a in relevant for b in relevant
        ):
            issues.append({"kind": "overlapping_speech", "span": asdict(span), "lines": [id_],
                           "speakers": sorted(speakers)})
            overlapped.add(id_)
        lines.append(Line(id_, speaker, span, " ".join(word.text for word in phrase)))
    if not lines:
        raise ValueError("contextual English words did not produce any positive speech ranges")
    return lines, issues, overlapped
