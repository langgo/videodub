"""保守地比较朗读稿与 ASR 读回文本。

数值与部分字母读法可以凭证据等价；普通词语不做普遍同音归并。
原始误差和规范化证据都保留，避免掩盖真实错读。
"""

from dataclasses import dataclass, replace
from decimal import Decimal
from functools import lru_cache
import re
import unicodedata

from .symbols import canonical_numbers


def punctuation_only(original: str, edited: str) -> bool:
    """Allow only inserted clause commas/semicolons, never changed words or numbers."""
    original = ''.join(c for c in original if not c.isspace())
    edited = ''.join(c for c in edited if not c.isspace())
    if not original:
        return False
    numeric = set('零〇一二三四五六七八九两十百千万亿点.+-−负')
    position = 0
    for char in edited:
        if position < len(original) and char == original[position]:
            position += 1
            continue
        if char not in '，；,;' or not 0 < position < len(original):
            return False
        before, after = original[position - 1], original[position]
        if ((before.isdigit() or before in numeric) and (after.isdigit() or after in numeric)
                or before.isascii() and before.isalnum() and after.isascii() and after.isalnum()):
            return False
    if position != len(original):
        return False
    try:
        reference = canonical_numbers(original)
    except (KeyError, ValueError):
        reference = original
    return not compare_readback(reference, edited).numeric_mismatch


def clause_pause_positions(text: str) -> tuple[int, ...]:
    """Offer immutable positions at common clause and long-subject boundaries."""
    positions = {m.end() for m in re.finditer(
        r'(?:方法|办法|结果|原因|结论|目标|条件|意思|问题|关键|区别|情况|事实|答案|要求|目的)(?=是)', text)}
    positions.update(m.start() for m in re.finditer(
        r'但是|然而|不过|因此|所以|那么|同时|此外|而且|并且|也就是说|换句话说|'
        r'从而|以便|进行|用于|用来|作为|来获得|来得到|来获取|来计算|来实现|来处理', text))
    result = []
    for position in sorted(positions):
        if (sum(c.isalnum() for c in text[:position]) < 8
                or sum(c.isalnum() for c in text[position:]) < 4
                or text[position - 1] in '，。！？；：,.;:!?'):
            continue
        if punctuation_only(text, text[:position] + '，' + text[position:]):
            result.append(position)
    return tuple(result[:12])


@dataclass(frozen=True)
class ReadbackComparison:
    """同时保留规范化误差、原始误差和等价证据；numeric_mismatch 表示数值保护失败。"""
    error_rate: float
    raw_error_rate: float
    evidence: tuple[dict, ...]
    numeric_mismatch: bool = False


def compare_readback_variants(expected: str, observed: str, pronunciation_input: str | None = None,
                              *, quantity_reference: str | None = None) -> ReadbackComparison:
    """比较原稿和读音提示的读回结果，以已校验稿中的数量为准。

    发音提示不能覆盖数值变化；普通词语的听审仍由误差和证据提示。
    """
    primary = compare_readback(expected, observed)
    if quantity_reference and not primary.numeric_mismatch:
        # The written, validated script carries quantities even when the spoken
        # form uses Han decimal digits. This is explicit caller context; the
        # general prose comparator still does not infer numeric intent.
        try:
            reference = canonical_numbers(quantity_reference)
        except (KeyError, ValueError):
            reference = quantity_reference
        checked = compare_readback(reference, observed)
        if checked.numeric_mismatch:
            return replace(primary, error_rate=max(1.0, primary.error_rate), numeric_mismatch=True,
                           evidence=primary.evidence + checked.evidence + (
                               {'kind': 'quantity_reference_comparison', 'reference': quantity_reference},))
    strict = lambda item: item.numeric_mismatch or any(e.get('kind') == 'letter_sequence_mismatch' for e in item.evidence)
    if not pronunciation_input or pronunciation_input == expected or primary.error_rate == 0 or strict(primary):
        return primary
    secondary = compare_readback(pronunciation_input, observed)
    if strict(secondary) or secondary.error_rate < primary.error_rate:
        return replace(secondary, raw_error_rate=primary.raw_error_rate,
                       evidence=secondary.evidence + ({'kind': 'pronunciation_input_comparison',
                               'expected': expected, 'pronunciation_input': pronunciation_input,
                               'observed': observed},))
    return primary


def _readable(text: str) -> str:
    try:
        normalized = canonical_numbers(text)
    except (KeyError, ValueError):
        # Malformed mixed numeric notation remains text, never a guessed value.
        normalized = unicodedata.normalize('NFKC', text).replace('−', '-')
    return ''.join(c for c in normalized.casefold() if c.isalnum() or c == '-')


def _distance(a: str, b: str) -> float:
    if not a or not b:
        return 1.0
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1] / len(a)


def _quantity(text: str) -> str | None:
    """Exact decimal key, including negative zero; never round via normalize()."""
    text = text.strip().replace('−', '-')
    if re.match(r'^[-负]百分之', text):
        text = '百分之-' + text[text.index('之') + 1:]
    percent = text.startswith('百分之') or text.endswith('%')
    if text.startswith('百分之'):
        text = text[3:]
    elif text.endswith('%'):
        text = text[:-1]
    if percent and text.lstrip('+-负') == '百':
        text = text[:-1] + '一百'
    if not re.fullmatch(r'[+\-负]?[0-9零〇一二三四五六七八九两十百千点.]+', text):
        return None
    # Repeated or ascending integer units are not an unambiguous reading.
    units = [dict(十=10, 百=100, 千=1000)[c] for c in text if c in '十百千']
    if any(a <= b for a, b in zip(units, units[1:])):
        return None
    if units:
        whole = text.lstrip('+-负').split('点')[0]
        # 百一/千一 omit a place: 101 vs 110, or 1001 vs 1100.
        # An explicit 零 or lower unit makes the reading determinate.
        if re.search(r'[百千][一二三四五六七八九两]$', whole):
            return None
        digit = '[一二三四五六七八九两]'
        grammar = rf'(?:{digit}千)?(?:零)?(?:{digit}百)?(?:零)?(?:{digit}?十)?[零一二三四五六七八九两]?'
        if not re.fullmatch(grammar, whole):
            return None
    try:
        text = canonical_numbers(text)
    except (KeyError, ValueError):
        return None
    if not re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)', text):
        return None
    value = Decimal(text)
    sign, digits, exponent = value.as_tuple()
    coefficient = ''.join(map(str, digits)).lstrip('0') or '0'
    exponent -= 2 if percent else 0
    if coefficient == '0':
        exponent = 0
    else:
        trimmed = coefficient.rstrip('0')
        exponent += len(coefficient) - len(trimmed)
        coefficient = trimmed
    return ('-' if sign else '+' if text.startswith('+') else '') + coefficient + 'e' + str(exponent)


_PREFIXES = ('这里对应的数字是', '对应的数字是', '这个数值是', '数值是', '是')
_SEPARATOR = r'[,、;]'


def _numeric_phrase(text: str) -> tuple[str, str, tuple[str, ...]] | None:
    text = unicodedata.normalize('NFKC', text).strip().rstrip('。.!！?？').strip()
    prefix = next((p for p in _PREFIXES if text.startswith(p)), '')
    body = text[len(prefix):].strip()
    parts = re.split(_SEPARATOR, body)
    if len(parts) > 64:
        return None
    values = tuple(_quantity(part) for part in parts)
    if not values or any(v is None for v in values):
        return None
    return prefix, body, values


def _unpunctuated_quantities(text: str) -> tuple[str, ...] | None:
    """Accept a concatenated reading only when it has exactly one decomposition."""
    text = re.sub(r'\s+', '', text)
    if len(text) > 256:
        return None

    @lru_cache(maxsize=None)
    def paths(start: int):
        if start == len(text):
            return ((),)
        found = []
        for end in range(start + 1, len(text) + 1):
            value = _quantity(text[start:end])
            if value is None:
                continue
            for tail in paths(end):
                if len(tail) < 64:
                    found.append((value,) + tail)
                    if len(found) == 2:
                        return tuple(found)
        return tuple(found)

    candidates = paths(0)
    return candidates[0] if len(candidates) == 1 else None


def _numeric_observation(text: str, prefix: str) -> tuple[str, ...] | None:
    parsed = _numeric_phrase(text)
    if parsed is not None:
        return parsed[2] if parsed[0] == prefix else None
    normalized = unicodedata.normalize('NFKC', text).strip().rstrip('。.!！?？').strip()
    if prefix and not normalized.startswith(prefix):
        return None
    body = normalized[len(prefix):].strip()
    # Explicit separators must not be repaired by inventing new boundaries.
    if re.search(_SEPARATOR, body):
        return None
    return _unpunctuated_quantities(body)


_LETTER_ALIASES = {'A': ('哎', '诶', '欸'), 'E': ('一', '伊', '衣'), 'D': ('地', '迪')}
_LETTER_SEPARATOR = r'[\s,、;。.!！?？]*'


def _letters(expected: str, observed: str) -> dict | None:
    expected = unicodedata.normalize('NFKC', expected).strip().rstrip('。.!！?？')
    observed = unicodedata.normalize('NFKC', observed).strip()
    # The entire expected string must be labels, optional prefix/connectors only.
    prefix = re.match(r'^(?:这里对应的字母是|也就是字母|也就是|是字母|字母|是)?', expected)[0]
    body = expected[len(prefix):]
    if re.search(r'[A-Za-z]{2}', body):
        return None
    tokens = re.findall(r'[A-Za-z]|然后是|然后|和|[^\s,、;]', body)
    if not tokens or not re.fullmatch('[A-Za-z]', tokens[0]):
        return None
    if any(not re.fullmatch(r'[A-Za-z]|然后是|然后|和', t) for t in tokens):
        return None
    if any(a in ('然后是', '然后', '和') and b in ('然后是', '然后', '和')
           for a, b in zip(tokens, tokens[1:])):
        return None
    if len([t for t in tokens if len(t) == 1 and t.isascii()]) > 64:
        return None
    pattern = re.escape(prefix)
    for token in tokens:
        choices = (token.upper(),) + _LETTER_ALIASES.get(token.upper(), ()) if token.isascii() else (token,)
        pattern += _LETTER_SEPARATOR + '(?:' + '|'.join(map(re.escape, choices)) + ')'
    matched = re.fullmatch(pattern + _LETTER_SEPARATOR, observed, re.IGNORECASE) is not None
    return {'kind': 'expected_letter_names' if matched else 'letter_sequence_mismatch',
            'expected': expected, 'observed': observed, 'matched': matched,
            'letters': tuple(t.upper() for t in tokens if t.isascii())}


_PERCENT = re.compile(r'[-负]?百分之[负+\-]?[0-9零〇一二三四五六七八九两十百千万亿点.]+'
                      r'|(?<![0-9.])[+\-]?[0-9.]+%')


_ASCII_DECIMAL_TEXT = r'(?<![0-9A-Za-z_.+\-])[-+]?(?:[0-9]+)?\.[0-9]+(?![0-9]|\.[0-9]|%)'
_ASCII_DECIMAL = re.compile(_ASCII_DECIMAL_TEXT)
_OBSERVED_DECIMAL = re.compile(
    r'(?<![0-9A-Za-z_零〇一二三四五六七八九两十百千万亿点.+\-负])'
    r'(?:[-+负]\s*)?[0-9零〇一二三四五六七八九两十百千万亿]*(?:点|\.)[0-9零〇一二三四五六七八九]+'
    r'(?![0-9零〇一二三四五六七八九两十百千万亿点%]|\.[0-9])')


def _explicit_decimals(expected: str, observed: str, raw: float,
                       evidence: tuple[dict, ...]) -> ReadbackComparison | None:
    """Protect only decimals explicitly written in the expected narration."""
    a = list(_ASCII_DECIMAL.finditer(expected))
    if not a:
        return None
    b = list(_OBSERVED_DECIMAL.finditer(observed))
    left, right = tuple(_quantity(m[0]) for m in a), tuple(_quantity(m[0]) for m in b)
    if None in left or None in right or left != right:
        return ReadbackComparison(max(1.0, raw), raw, evidence + (
            {'kind': 'explicit_decimal_mismatch_or_unknown', 'expected_values': left, 'observed_values': right},), True)
    normalized_a = _ASCII_DECIMAL.sub(lambda m: '量' + _quantity(m[0]), expected)
    normalized_b = _OBSERVED_DECIMAL.sub(lambda m: '量' + _quantity(m[0]), observed)
    return ReadbackComparison(_distance(_readable(normalized_a), _readable(normalized_b)), raw, evidence + (
        {'kind': 'exact_explicit_decimal_values', 'expected': tuple(m[0] for m in a),
         'observed': tuple(m[0] for m in b), 'values': left},))


def compare_readback(expected: str, observed: str) -> ReadbackComparison:
    """Compare text and record only uniquely justified expected-content mappings.

    ``numeric_mismatch`` raises the rate to at least 1, so callers using the
    existing .18 cutoff cannot silently accept a small but real quantity change.
    Uncertain numeric segmentation is also kept for review.
    """
    raw = _distance(_readable(expected), _readable(observed))
    if not _readable(expected) or not _readable(observed):
        return ReadbackComparison(1.0, raw, ())
    numeric = _numeric_phrase(expected)
    if numeric is not None:
        prefix, _, values = numeric
        actual = _numeric_observation(observed, prefix)
        if actual != values:
            return ReadbackComparison(max(1.0, raw), raw, (
                {'kind': 'numeric_mismatch_or_ambiguous', 'expected_values': values, 'observed_values': actual},), True)
        evidence = () if expected == observed else (
            {'kind': 'exact_numeric_sequence', 'expected': expected, 'observed': observed, 'values': values},)
        return ReadbackComparison(0.0, raw, evidence)
    if (evidence := _letters(expected, observed)) is not None:
        return ReadbackComparison(0.0 if evidence['matched'] else max(1.0, raw), raw,
                                  () if expected == observed else (evidence,))
    has_explicit_decimal = _ASCII_DECIMAL.search(expected) is not None
    # In prose, only explicit percentage tokens have a unique quantitative role.
    a, b = list(_PERCENT.finditer(unicodedata.normalize('NFKC', expected))), list(
        _PERCENT.finditer(unicodedata.normalize('NFKC', observed)))
    if a:
        left, right = tuple(_quantity(m[0]) for m in a), tuple(_quantity(m[0]) for m in b)
        if None in left or None in right or left != right:
            return ReadbackComparison(max(1.0, raw), raw, (
                {'kind': 'percent_mismatch', 'expected_values': left, 'observed_values': right},), True)
        normalized_a = _PERCENT.sub(lambda m: '量' + _quantity(m[0]), unicodedata.normalize('NFKC', expected))
        normalized_b = _PERCENT.sub(lambda m: '量' + _quantity(m[0]), unicodedata.normalize('NFKC', observed))
        evidence = (
            {'kind': 'exact_percent_values', 'expected': tuple(m[0] for m in a),
             'observed': tuple(m[0] for m in b), 'values': left},)
        if has_explicit_decimal and (checked := _explicit_decimals(normalized_a, normalized_b, raw, evidence)) is not None:
            return checked
        return ReadbackComparison(_distance(_readable(normalized_a), _readable(normalized_b)), raw, evidence)
    if has_explicit_decimal:
        checked = _explicit_decimals(expected, unicodedata.normalize('NFKC', observed).replace('−', '-'), raw, ())
        if checked is not None:
            return checked
    return ReadbackComparison(raw, raw, ())
