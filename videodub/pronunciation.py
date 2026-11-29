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
        hits = []

        def replace(match: re.Match[str]) -> str:
            phrase = match[0]
            alias = self._aliases[phrase]
            if alias != phrase:
                hits.append(PronunciationHit(match.start(), phrase, alias))
            return alias

        actual = self._pattern.sub(replace, text) if self._pattern else text
        return PronunciationInput(actual, tuple(hits))

    @property
    def fingerprint(self):
        return tuple(sorted(self._aliases.items()))
