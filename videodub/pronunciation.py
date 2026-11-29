"""只改变 TTS 输入的中文读音提示，不修改字幕和原始朗读稿。

用等长同音汉字引导多音字，最长短语优先，替换一次后不重复匹配。
每次命中保留原词、替换词和位置，便于缓存校验与听审。
"""

from dataclasses import dataclass
from pathlib import Path
import re

from .project import read_json

DEFAULT_ALIASES = {
    "去重": "去崇",   # qù chóng
    "行情": "杭情",   # háng qíng
    "行情况": "行情况",  # e.g. 执行情况: 情 belongs to 情况
    "去重症": "去重症",  # 重 is zhòng in 重症
    "去重型": "去重型",
}
HAN_PHRASE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


@dataclass(frozen=True)
class PronunciationHit:
    start: int
    source: str
    replacement: str


@dataclass(frozen=True)
class PronunciationInput:
    """发送给 TTS 的提示文本与命中记录；原始字幕稿仍由 Line 保存。"""
    text: str
    hits: tuple[PronunciationHit, ...]


class PronunciationLexicon:
    def __init__(self, aliases: dict[str, str]) -> None:
        self._aliases = aliases
        terms = sorted(aliases, key=lambda term: (-len(term), term))
        self._pattern = re.compile("|".join(map(re.escape, terms))) if terms else None

    @classmethod
    def load(cls, job: Path) -> "PronunciationLexicon":
        path = job / "pronunciations.json"
        aliases = DEFAULT_ALIASES.copy()
        if path.exists():
            for phrase, alias in read_json(path).items():
                if len(phrase) < 2 or not HAN_PHRASE.fullmatch(phrase):
                    raise ValueError(f"invalid pronunciation phrase {phrase!r}; use at least two Han characters")
                if alias is None:
                    aliases.pop(phrase, None)
                    continue
                if not isinstance(alias, str) or len(alias) != len(phrase) or not HAN_PHRASE.fullmatch(alias):
                    raise ValueError(f"invalid pronunciation alias for {phrase!r}; require equal-length Han text or null")
                aliases[phrase] = alias
        return cls(aliases)

    def apply(self, text: str) -> PronunciationInput:
        """一次最长匹配产生等长同音提示，同时记录命中位置，不递归套用替换。"""
        hits = []

        def replace(match: re.Match[str]) -> str:
            phrase = match[0]
            alias = self._aliases[phrase]
            if alias != phrase:
                hits.append(PronunciationHit(match.start(), phrase, alias))
            return alias

        actual = self._pattern.sub(replace, text) if self._pattern else text
        # 不回写 Line，字幕仍展示原词；hits 让读回和审核知道哪些字只是发音提示。
        return PronunciationInput(actual, tuple(hits))

    @property
    def fingerprint(self):
        return tuple(sorted(self._aliases.items()))
