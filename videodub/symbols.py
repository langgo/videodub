"""识别和保护口述字母、数值及数学表达式。

独立数字/字母句可直接产生中文读法；普通英文句仍由翻译模型处理。
规范化用于比较同一数值的不同写法，不用于猜测新的数学含义。
"""

from dataclasses import dataclass
from decimal import Decimal
from html import unescape
import re
import unicodedata


class TranslationQualityError(ValueError):
    """A model returned unusable content; source audio may still recover the cue."""


def target_text(result: str) -> str:
    """Accept only a well-formed <target>…</target> wrapper; anything else needs the fallback prompt."""
    text = result.strip()
    had_wrapper = False
    while text.startswith("<target>") and text.endswith("</target>"):
        text = text[len("<target>"):-len("</target>")].strip()
        had_wrapper = True
    return clean_translation(text) if had_wrapper else ""


def clean_translation(text: str) -> str:
    text = unescape(text).strip()
    if re.search(r"</?\s*(?:target|context|source|sn)\b[^<>]*>", text, re.IGNORECASE):
        return ""
    return text


@dataclass(frozen=True)
class LetterSequence:
    letters: tuple[str, ...]
    display: str
    spoken: str


def letter_sequence(source: str) -> LetterSequence | None:
    """Recognize standalone diagram labels, not sentences containing Latin text."""
    source = source.strip()
    tokens = re.findall(r"[A-Za-z]+|[^\s]", source.rstrip(",;.!?"))
    # ASR often lowercases diagram labels. Require punctuation for lowercase
    # labels and leave ambiguous single lowercase words such as "a" alone.
    alphabet = "[A-Za-z]" if re.search(r"[,;.!?]", source) else "[A-Z]"
    if not tokens or not re.fullmatch(alphabet, tokens[0]) or tokens == ["a"]:
        return None
    letters = [tokens[0].upper()]
    separators = []
    connector = []
    for token in tokens[1:]:
        if re.fullmatch(alphabet, token):
            if connector not in ([], ["and"], ["then"], ["and", "then"]):
                return None
            separators.append("then" in connector)
            letters.append(token.upper())
            connector = []
        elif token in ("and", "then"):
            connector.append(token)
        elif token not in (",", ";"):
            return None
    # A trailing "then" means the enumeration continues in the next line.
    trailing = connector in (["then"], ["and", "then"]) and len(letters) > 1
    if (connector and not trailing) or len(letters) > 64 or letters == ["I"]:
        return None
    display = spoken = letters[0]
    for is_next, letter in zip(separators, letters[1:], strict=True):
        display += ("，然后是 " if is_next else "、") + letter
        spoken += ("，然后是 " if is_next else "，") + letter
    if trailing:
        return LetterSequence(tuple(letters), display + "，然后", spoken + "，然后")
    punctuation = "？" if source.rstrip().endswith("?") else "。"
    return LetterSequence(tuple(letters), display + punctuation, spoken + punctuation)


def preserves_letters(text: str, sequence: LetterSequence) -> bool:
    return tuple(re.findall(r"(?<![A-Za-z])[A-Z](?![A-Za-z])", text)) == sequence.letters


DIGITS_EN = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789", strict=True))
DIGITS_ZH = str.maketrans("零一二三四五六七八九〇", "01234567890")


@dataclass(frozen=True)
class DecimalReading:
    value: str
    display: str
    spoken: str


def decimal_utterance(source: str) -> DecimalReading | None:
    """Recognize a standalone, digit-by-digit decimal without translating context."""
    text = unicodedata.normalize('NFKC', source).strip().casefold().replace("’", "'").replace('−', '-')
    numeric = re.fullmatch(r"(?:(it's|it is)\s+)?(?:(minus|negative)\s+)?([+-]?(?:\d+)?\.\d+)[.!?,;]?", text)
    if numeric is not None:
        predicate, negative, value = numeric.groups()
        negative = negative or value.startswith('-')
        integer, fractional = value.lstrip('+-').split('.')
        integer = integer or '0'
        value = ('-' if negative else '') + integer + '.' + fractional
        digits = str.maketrans('0123456789', '零一二三四五六七八九')
        return DecimalReading(value, ('是 ' if predicate else '') + value + '。',
                              ('是' if predicate else '') + ('负' if negative else '')
                              + integer.translate(digits) + '点' + fractional.translate(digits) + '。')
    match = re.fullmatch(r"(?:(it's|it is)\s+)?(?:(minus|negative)\s+)?(?:(\w+)\s+)?point\s+([a-z ]+)[.!?,;]?", text)
    if match is None:
        return None
    predicate, negative, whole, fraction = match.groups()
    words = fraction.split()
    if (not words or any(word not in DIGITS_EN for word in words)
            or (whole is not None and whole not in DIGITS_EN and not re.fullmatch(r"[0-9]", whole))
            or (not (predicate or negative or whole) and len(words) < 4)):
        return None
    integer = DIGITS_EN.get(whole, whole) if whole else "0"
    fractional = "".join(DIGITS_EN[word] for word in words)
    value = ("-" if negative else "") + integer + "." + fractional
    digits = str.maketrans("0123456789", "零一二三四五六七八九")
    display = ("是 " if predicate else "") + value + "。"
    spoken = ("是" if predicate else "") + ("负" if negative else "") + integer.translate(digits) + "点" + fractional.translate(digits) + "。"
    return DecimalReading(value, display, spoken)


NUMBER_WORDS = {**{word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())},
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def _chinese_number(value: int) -> str:
    digits = "零一二三四五六七八九"
    if value < 10:
        return digits[value]
    if value < 20:
        return "十" + (digits[value - 10] if value > 10 else "")
    if value < 100:
        return digits[value // 10] + "十" + (digits[value % 10] if value % 10 else "")
    high, rest = divmod(value, 1000 if value >= 1000 else 100)
    unit = "千" if value >= 1000 else "百"
    head = ("两" if high == 2 else digits[high]) if value >= 1000 else digits[high]
    if rest == 0:
        return head + unit
    if rest < 10:
        tail = "零" + digits[rest]
    elif rest < 20:
        tail = "零一十" if value >= 1000 else "一十"
        tail += digits[rest - 10] if rest > 10 else ""
    else:
        tail = ('零' if value >= 1000 and rest < 100 else '') + _chinese_number(rest)
    return head + unit + tail


def number_utterance(source: str) -> DecimalReading | None:
    """Recognize a standalone spoken integer such as "seventy one." without translating context."""
    numeric = re.fullmatch(r'(?:(minus|negative)\s+)?([+-]?\d+)[.!?,;]?',
                           unicodedata.normalize('NFKC', source).strip().casefold().replace('−', '-'))
    if numeric is not None:
        sign, digits = numeric.groups()
        sign = '-' if sign or digits.startswith('-') else ''
        digits = digits.lstrip('+-')
        reading = (digits.translate(str.maketrans('0123456789', '零一二三四五六七八九'))
                   if len(digits) > 4 or (len(digits) > 1 and digits.startswith('0')) else _chinese_number(int(digits)))
        return DecimalReading(sign + digits, sign + digits + '。', ('负' if sign else '') + reading + '。')
    match = re.fullmatch(r"([a-z]+(?:[\s-]+[a-z]+)*)[.!?,;]?", source.strip().casefold())
    if match is None:
        return None
    words = match[1].replace('-', ' ').split()
    if 2 <= len(words) <= 64 and all(word in DIGITS_EN for word in words):
        digits = ''.join(DIGITS_EN[word] for word in words)
        return DecimalReading(digits, digits + '。', digits.translate(str.maketrans('0123456789', '零一二三四五六七八九')) + '。')

    def cardinal(tokens: list[str], ceiling: int) -> int | None:
        if not tokens:
            return 0
        if len(tokens) == 1:
            return NUMBER_WORDS.get(tokens[0])
        if (len(tokens) == 2 and NUMBER_WORDS.get(tokens[0], 0) >= 20
                and 1 <= NUMBER_WORDS.get(tokens[1], 0) <= 9):
            return NUMBER_WORDS[tokens[0]] + NUMBER_WORDS[tokens[1]]
        if len(tokens) >= 2 and 1 <= NUMBER_WORDS.get(tokens[0], 0) <= 9:
            scale = {'hundred': 100, 'thousand': 1000}.get(tokens[1])
            if scale is not None and scale < ceiling:
                rest = tokens[2:]
                if rest and rest[0] == 'and':
                    rest = rest[1:]
                    if not rest:
                        return None
                remainder = cardinal(rest, scale)
                if remainder is not None and 0 <= remainder < scale:
                    return NUMBER_WORDS[tokens[0]] * scale + remainder
        return None

    value = cardinal(words, 10_000)
    if value is None or not 0 < value < 10_000:
        return None
    return DecimalReading(str(value), f"{value}。", _chinese_number(value) + "。")


def preserves_number(text: str, expected: DecimalReading) -> bool:
    def readable(value):
        value = canonical_numbers(value.strip().rstrip('。.!！?？;,，；'))
        return ''.join(c for c in value if c.isalnum() or c in '-.')

    value = readable(text)
    return any(value == prefix + target for prefix in ('', '是', '数值是', '这个数值是', '对应的数字是', '这里对应的数字是')
               for target in (readable(expected.value), readable(expected.spoken)))


def _source_decimal_spans(source: str) -> list[tuple[int, int, str]]:
    """Locate numeric readings without crossing punctuation or consuming a prior fraction."""
    normalized = source.casefold().replace("’", "'")
    matches = list(re.finditer(r"[a-z]+(?:'[a-z]+)?|\d+", normalized))
    tokens = [match[0] for match in matches]
    result = [(hit.start(), hit.end(), hit[0].replace('−', '-')) for hit in re.finditer(
        r'(?<![\w.])[-+−]?(?:\d+)?\.\d+(?!\d)', normalized)]
    consumed = 0

    def adjacent(left: int, right: int) -> bool:
        return left >= 0 and normalized[matches[left].end():matches[right].start()].isspace()

    for i, token in enumerate(tokens):
        if token != "point" or matches[i].start() < consumed:
            continue
        digits = []
        cursor = i + 1
        while cursor < len(tokens):
            if not adjacent(cursor - 1, cursor):
                break
            word = tokens[cursor]
            if word in DIGITS_EN:
                digits.append(DIGITS_EN[word])
                cursor += 1
            elif 10 <= NUMBER_WORDS.get(word, 0) <= 99:
                value = NUMBER_WORDS[word]
                cursor += 1
                if (value >= 20 and cursor < len(tokens) and adjacent(cursor - 1, cursor)
                        and tokens[cursor] in DIGITS_EN and tokens[cursor] != 'zero'):
                    value += int(DIGITS_EN[tokens[cursor]])
                    cursor += 1
                digits.extend(str(value))
            else:
                break
        if not digits or normalized[matches[cursor - 1].end():].lstrip().startswith(':'):
            continue
        previous = tokens[i - 1] if adjacent(i - 1, i) else ""
        following = tokens[cursor] if cursor < len(tokens) else ''
        if previous == 'point' or (following == 'point' and adjacent(cursor - 1, cursor)):
            continue
        first = i
        if previous in DIGITS_EN or previous.isdigit():
            before = tokens[i - 2] if adjacent(i - 2, i - 1) else ""
            if before in NUMBER_WORDS or before.isdigit() or before in ("hundred", "thousand", "million", 'point'):
                continue
            if matches[i - 1].start() < consumed:
                continue
            first = i - 1
            whole = DIGITS_EN.get(previous, previous)
        elif previous not in NUMBER_WORDS and previous not in ('hundred', 'thousand', 'million'):
            whole = "0"
        else:
            continue
        if len(digits) == 2 and digits[0] == digits[1] and following in ('log', 'logarithm'):
            continue  # can mean a probability followed by the count multiplying its logarithm
        sign = tokens[first - 1] if adjacent(first - 1, first) else ''
        before_sign = tokens[first - 2] if adjacent(first - 2, first - 1) else ''
        # "minus" after an operand is subtraction; after "is/have/get" it is a signed value.
        negative = sign == 'negative' or (sign == 'minus' and (first == 1 or before_sign in
                    ('is', 'was', 'equals', 'equal', 'have', 'has', 'get', 'gets', 'got', 'gives', 'be', 'then')))
        if negative:
            first -= 1
        end = matches[cursor - 1].end()
        result.append((matches[first].start(), end, ('-' if negative else '') + whole + '.' + ''.join(digits)))
        consumed = end
    return sorted(result)


def explicit_source_decimals(source: str) -> tuple[str, ...]:
    """Return explicit decimal values in source order, including repetitions and unary signs."""
    return tuple(value for _, _, value in _source_decimal_spans(source))


def normalized_source_decimals(source: str) -> str:
    """Render unambiguous spoken numbers as literals for the translation model."""
    for start, end, value in reversed(_source_decimal_spans(source)):
        source = source[:start] + value + source[end:]
    return source


def _numeric_list_readings(text: str) -> list[DecimalReading] | None:
    text = unicodedata.normalize('NFKC', text).strip().rstrip('。.!！?？')
    for prefix in ('这里对应的数字是', '对应的数字是', '这个数值是', '数值是', '是'):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    parts = re.split(r'[,，、;；]|\band\b', text, flags=re.IGNORECASE)
    if not 2 <= len(parts) <= 64:
        return None
    readings = []
    for part in parts:
        part = canonical_numbers(normalized_source_decimals(part.strip()))
        reading = decimal_utterance(part) or number_utterance(part)
        if reading is None:
            return None
        readings.append(reading)
    return readings


def numeric_list_reading(text: str) -> str:
    """Read a complete numeric enumeration; prose is left to the translator."""
    readings = _numeric_list_readings(text)
    return '，'.join(reading.spoken.rstrip('。') for reading in readings) + '。' if readings else ''


def numeric_list_values(text: str) -> tuple[str, ...] | None:
    readings = _numeric_list_readings(text)
    return tuple(str(Decimal(reading.value).normalize()) for reading in readings) if readings else None


def complete_decimal_prefix(source: str, before: str) -> str:
    """Use only a cut numeric prefix from the immediately preceding cue."""
    digits = '|'.join(DIGITS_EN)
    previous = re.search(rf'(?:(\b(?:{digits}|\d+))\s+)?\bpoint[.!?,;\s]*$', before, re.IGNORECASE)
    # A digit followed by punctuation is a numeric list fragment. Ordinary
    # prose such as "two apples" must not acquire a decimal from context.
    first = re.match(rf'\s*(?:{digits}|\d+)(?=\s*(?:[,;.!?]|$))', source, re.IGNORECASE)
    if previous and first:
        return ((previous[1] + ' ') if previous[1] else '') + 'point ' + source
    return source


def protected_math_source(source: str) -> tuple[str, dict[str, str]]:
    """Protect a recognized sum of coefficient/log terms; retain all surrounding prose."""
    normalized = normalized_source_decimals(source)
    # Integer coefficients are words in the ASR output. Normalize them only when
    # immediately followed by an explicit logarithm term.
    normalized = re.sub(r'\b(' + '|'.join(NUMBER_WORDS) + r')(?=\s+(?:log|logarithm)\b)',
                        lambda hit: str(NUMBER_WORDS[hit[0].casefold()]), normalized, flags=re.IGNORECASE)
    number = r'[-+]?(?:\d+\.\d+|\d+)'
    term = rf'({number})\s+(?:log|logarithm)(?:\s+of)?\s+({number})'
    chain = re.compile(rf'(?<![\w.]){term}(?:\s*,?\s*(?:plus|minus)\s+{term})+(?!\w|\.\d)', re.IGNORECASE)
    if '[[VDMATH' in source:
        return source, {}
    replacements = {}

    def replace_chain(hit):
        expression = hit[0]
        terms = list(re.finditer(term, expression, re.IGNORECASE))
        parts = []
        end = 0
        for item in terms:
            operator = expression[end:item.start()].strip(' ,').casefold()
            coefficient = item[1]
            if coefficient.startswith('-'):
                coefficient = '负' + coefficient[1:]
            prefix = '' if not parts else '，减去' if operator == 'minus' else '，加上'
            parts.append(prefix + coefficient + '乘以' + item[2].replace('-', '负') + '的对数')
            end = item.end()
        marker = f'[[VDMATH{len(replacements)}]]'
        replacements[marker] = ''.join(parts)
        return marker

    masked = chain.sub(replace_chain, normalized)
    return (masked, replacements) if replacements else (source, {})


def canonical_numbers(text: str) -> str:
    """Normalize numeric spelling for transcript comparison without changing values or signs."""
    text = unicodedata.normalize('NFKC', text).replace('−', '-')
    digits = dict(zip('零〇一二三四五六七八九两', '001234567892'))
    units = {'十': 10, '百': 100, '千': 1000}

    def integer(value):
        if not any(char in units for char in value):
            return ''.join(digits[char] for char in value)
        total = number = 0
        for char in value:
            if char in units:
                total += (number or 1) * units[char]
                number = 0
            else:
                number = int(digits[char])
        return str(total + number)

    pattern = (r'(?<![\d.零〇一二三四五六七八九两十百千点])([-负]?)'
               r'([0-9零〇一二三四五六七八九两十百千]*)点'
               r'([0-9零〇一二三四五六七八九]+)(?![0-9零〇一二三四五六七八九点])')

    def decimal(match):
        whole = match[2] or '0'
        whole = whole if whole.isascii() and whole.isdigit() else integer(whole)
        fraction = ''.join(digits.get(char, char) for char in match[3])
        return ('-' if match[1] else '') + whole + '.' + fraction

    text = re.sub(pattern, decimal, text)
    text = re.sub(r'(?<![\d.])([-+]?)(\.\d+)', lambda match: match[1] + '0' + match[2], text)
    # Only a complete integer reading is unambiguous. Prose such as 一一对应
    # must remain prose rather than becoming the number 11.
    scalar = re.fullmatch(r'(数值是|这个数值是|对应的数字是|这里对应的数字是|是)?([-负]?)([零〇一二三四五六七八九两十百千]+)([。.!！?？]?)', text.strip())
    if scalar:
        text = (scalar[1] or '') + ('-' if scalar[2] else '') + integer(scalar[3]) + scalar[4]
    return re.sub(r'负(?=\d)', '-', text)


def preserves_decimals(text: str, expected: tuple[str, ...]) -> bool:
    if not expected:
        return True
    compact = ''.join(unicodedata.normalize('NFKC', text).split())
    # The aligner sometimes inserts separators between decimal digits.
    compact = re.sub(r'(?<=[点零〇一二三四五六七八九])[,、](?=[零〇一二三四五六七八九])(?![零〇一二三四五六七八九]+点)', '', compact)
    compact = canonical_numbers(compact)
    values = []
    for hit in re.finditer(r'(?<![\d.])[-+]?\d+(?:\.\d+)?%?', compact):
        token = hit[0]
        if '.' in token or token.endswith('%'):
            number = Decimal(token.rstrip('%'))
            values.append(number / 100 if token.endswith('%') else number)
    # Consume occurrences in order. One number cannot cover several repeated source values.
    cursor = 0
    for expected_value in expected:
        expected_number = Decimal(expected_value)
        while cursor < len(values) and (values[cursor] != expected_number or
                (expected_number.is_zero() and values[cursor].is_signed() != expected_number.is_signed())):
            cursor += 1
        if cursor == len(values):
            return False
        cursor += 1
    return True
