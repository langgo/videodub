"""以独立分组记录扩大配音时间窗，保留原始句段和英文字幕。

每组由连续、同说话人的原始 ID 构成，以首个 ID 标识；合并后重新合成，
不是拼接旧配音。run_automerge 是整片时长恢复的外层循环。
"""

from dataclasses import replace
from pathlib import Path
import re

from .project import load_lines, load_source, read_json, write_json
from .timeline import Span
from .progress import message

GROUPS_FILE = 'dubbing_groups.json'


def group_lines(lines, groups=None):
    """将完整分组表映射成用于配音的 Line 列表。

    组 ID 和参考音沿用首句；时间窗覆盖成员首尾，文字按原顺序连接。
    原 Line 不被修改，遗漏、重复、乱序或跨说话人分组都拒绝。
    """
    if groups is None:
        return list(lines)
    ids = [line.id for line in lines]
    # 展平后必须严格等于原 ID 序列：同时排除漏句、重复和重排。
    if (not isinstance(groups, list) or any(not isinstance(group, list) or not group for group in groups)
            or [item for group in groups for item in group] != ids):
        raise ValueError('dubbing groups must cover every original line once, in order')
    by_id = {line.id: line for line in lines}
    result = []
    for group in groups:
        members = [by_id[id_] for id_ in group]
        first, last = members[0], members[-1]
        if any(member.speaker != first.speaker for member in members):
            raise ValueError('dubbing groups cannot mix speakers')
        if any(a.source_span.start_us > b.source_span.start_us or a.source_span.end_us > b.source_span.end_us
               for a, b in zip(members, members[1:])):
            raise ValueError('dubbing group source times must remain ordered')
        # replace 创建用于配音的新 Line，原始 segments.json 不受影响。
        result.append(replace(
            first,
            source_span=Span(first.source_span.start_us, last.source_span.end_us),
            en=' '.join(member.en.strip() for member in members),
            zh=' '.join(member.zh.strip() for member in members),
            zh_spoken=' '.join(member.zh_spoken.strip() for member in members),
        ))
    return result


def read_group_data(job: Path, *, snapshot: bytes | None = None):
    path = job / GROUPS_FILE
    if snapshot is None and not path.is_file():
        return None
    data = read_json(path, snapshot=snapshot)
    if not isinstance(data, dict) or data.get('schema') != 1 or data.get('source_sha256') != load_source(job)['source_sha256']:
        raise ValueError('dubbing group plan belongs to a different source or schema')
    return data


def load_dubbing_lines(job: Path):
    """读取原句及可选分组；没有分组记录时，每个原句就是一个配音组。"""
    lines = load_lines(job)
    data = read_group_data(job)
    return group_lines(lines, data['groups'] if data is not None else None)


def resolve_only(job: Path, selected):
    """把原句 ID 映射到当前组的首 ID，避免编辑合组成员后重录错组。"""
    if selected is None:
        return None
    lines = load_lines(job)
    data = read_group_data(job)
    groups = data['groups'] if data is not None else [[line.id] for line in lines]
    group_lines(lines, groups)
    mapping = {member: group[0] for group in groups for member in group}
    return {mapping.get(id_, id_) for id_ in selected}


def merge_next(job: Path, id_: str):
    """优先合并同说话人的后邻组，不可用时尝试前邻；每次严格减少一个组。"""
    lines = load_lines(job)
    data = read_group_data(job)
    groups = data['groups'] if data is not None else [[line.id] for line in lines]
    current = group_lines(lines, groups)
    at = next((i for i, line in enumerate(current) if line.id == id_), None)
    if at is None:
        return None
    # 优先向后扩大；尾部没有可用后邻时才向前，仍不跨说话人。
    neighbour = (
        at + 1
        if at + 1 < len(current) and current[at + 1].speaker == current[at].speaker
        else at - 1
        if at and current[at - 1].speaker == current[at].speaker
        else None
    )
    if neighbour is None:
        return None
    left, right = sorted((at, neighbour))
    merged = groups[left] + groups[right]
    groups = groups[:left] + [merged] + groups[right + 1:]
    group_lines(lines, groups)
    history = list(data.get('merges', [])) if data is not None else []
    history.append({'members': merged})
    write_json(job / GROUPS_FILE, {'schema': 1, 'source_sha256': load_source(job)['source_sha256'],
                                 'groups': groups, 'merges': history})
    return merged


def run_automerge(job: Path, models, *, max_tempo=1.5, strict=False, retry_failed=False):
    """整片时长恢复循环，重新合成无法适配的相邻同说话人组。

    严格模式读取失败的精确倍率，普通模式识别带 short 偏差的最佳候选。
    只处理时长问题；运行环境异常和中断不会被当作合段理由吞掉。
    """
    from .synthesis import DubbingError, MIN_TEMPO, dub, _read_result
    original = load_lines(job)
    # 每次合并少一个组，最多合并原句数-1次，再用一次循环确认成功。
    for _ in range(max(1, len(original))):
        lines = load_dubbing_lines(job)
        failure = None
        try:
            result = dub(lines, job, models, max_tempo=max_tempo, strict=strict, retry_failed=retry_failed)
        except DubbingError as exc:
            failure, result = exc, []
        index = read_json(job / 'dubs.json')
        bad = None
        for line in lines:
            voice = _read_result(job, index['results'][line.id]) if line.id in index['results'] else None
            rates = re.findall(r'\btempo\s+([0-9]+(?:\.[0-9]+)?)\s+cannot fit at bounded speed',
                               index.get('issues', {}).get(line.id, ''))
            # 普通模式可能保存提前结束的最佳候选；它仍需时长恢复，不能直接交付。
            short_fallback = (voice is not None and 'best_effort' in voice.notes
                              and isinstance(voice.deviation, dict) and voice.deviation.get('kind') == 'short')
            if (voice is not None and voice.tempo > max_tempo) or short_fallback or any(
                    not MIN_TEMPO <= float(rate) <= max_tempo for rate in rates):
                bad = line.id
                break
        if bad is None:
            if failure is not None or index.get('issues') or index.get('pending'):
                raise failure or DubbingError(index.get('issues', {}), remaining=True)
            return result
        merged = merge_next(job, bad)
        if merged is None:
            raise failure or DubbingError({bad: 'no adjacent same-speaker line can fit the timing window'}, remaining=True)
        message('自动合并配音组：' + ' + '.join(merged) + '；重新合成整组语音。')
    raise ValueError('dubbing merge did not converge')
