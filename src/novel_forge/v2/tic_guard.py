from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from .models import BookBlueprint, DynamicBanlist, StateLedger

_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f]+")
_RULE_TERMS = re.compile(r"[《「『【“]([^》」』】”]+)[》」』】”]")
_SEEDS = (
    "喉结",
    "指节发白",
    "指节泛白",
    "声音不高",
    "压得很低",
    "顿了顿",
    "抿成一条线",
    "眼皮抬了抬",
    "嘴角动了动",
    "垂在身侧",
    "深吸一口气",
    "不由自主",
)
_HEADING = (
    "【本章动态避讳清单（近 8 章已过度使用，严禁再用，请换全新微动作与感官写法）】"
)


def _protected_terms(ledger: StateLedger, blueprint: BookBlueprint | None) -> set[str]:
    terms = {char.name for char in ledger.characters.values()}
    terms.update(char.location for char in ledger.characters.values())
    terms.update(prop.name for prop in ledger.props.values())
    terms.update(prop.location for prop in ledger.props.values() if prop.location)
    terms.update(faction.name for faction in ledger.genre_facets.factions.values())
    terms.update(faction.region for faction in ledger.genre_facets.factions.values())
    terms.update(re.split(r"[｜\n]", ledger.world_rules_summary))
    terms.update(_RULE_TERMS.findall(ledger.world_rules_summary))
    if blueprint is not None:
        terms.update(char.name for char in blueprint.characters)
        terms.update(char.initial_location for char in blueprint.characters)
        terms.update(prop.name for prop in blueprint.key_props)
        terms.update(prop.location for prop in blueprint.key_props if prop.location)
        for rule in blueprint.world_rules:
            terms.update((rule.rule_id, rule.rule, rule.cost, rule.exception))
            for text in (rule.rule, rule.cost, rule.exception):
                terms.update(_RULE_TERMS.findall(text))
        if blueprint.initial_genre_facets is not None:
            for faction in blueprint.initial_genre_facets.factions.values():
                terms.update((faction.name, faction.region))
    return {term.strip() for term in terms if term.strip()}


def render_dynamic_banlist(banlist: DynamicBanlist) -> str:
    if not banlist.banned_phrases:
        return ""
    return "\n\n" + _HEADING + "\n" + "、".join(banlist.banned_phrases)


class DynamicTicGuard:
    @staticmethod
    def build_banlist(
        final_prose: Sequence[tuple[int, str]],
        ledger: StateLedger,
        blueprint: BookBlueprint | None = None,
        *,
        window_chapters: int = 8,
    ) -> DynamicBanlist:
        if window_chapters < 1:
            raise ValueError("window_chapters must be positive")
        recent = sorted(dict(final_prose).items(), reverse=True)[:window_chapters]
        protected = _protected_terms(ledger, blueprint)
        mask = (
            re.compile(
                "|".join(
                    map(
                        re.escape,
                        sorted(protected, key=lambda term: (-len(term), term)),
                    )
                )
            )
            if protected
            else None
        )
        texts = [
            (chapter, mask.sub("\n", prose) if mask else prose)
            for chapter, prose in recent
        ]
        total: Counter[str] = Counter()
        coverage: Counter[str] = Counter()
        seed_chapters: dict[str, set[int]] = {seed: set() for seed in _SEEDS}
        for chapter, prose in texts:
            for seed in _SEEDS:
                count = prose.count(seed)
                if count:
                    total[seed] += count
                    seed_chapters[seed].add(chapter)
            if len(texts) < 3:
                continue
            counts: Counter[str] = Counter()
            for run in _HAN.findall(prose):
                for width in range(4, 8):
                    counts.update(
                        run[start : start + width]
                        for start in range(len(run) - width + 1)
                    )
            total.update(
                {
                    phrase: count
                    for phrase, count in counts.items()
                    if phrase not in seed_chapters
                }
            )
            coverage.update(counts.keys())
        last_three = {recent[0][0] - offset for offset in range(3)} if recent else set()
        banned = [
            seed
            for seed in _SEEDS
            if not any(seed in term for term in protected)
            and (total[seed] >= 4 or last_three and last_three <= seed_chapters[seed])
        ]
        protected_ngrams = {
            run[start : start + width]
            for term in protected
            for run in _HAN.findall(term)
            for width in range(4, 8)
            for start in range(len(run) - width + 1)
        }
        ranked = sorted(
            (
                phrase
                for phrase, count in coverage.items()
                if count >= 3 and phrase not in protected_ngrams
            ),
            key=lambda phrase: (
                -coverage[phrase],
                -total[phrase],
                -len(phrase),
                phrase,
            ),
        )
        for phrase in ranked:
            if len(banned) == 12:
                break
            if not any(phrase in other or other in phrase for other in banned):
                banned.append(phrase)
        return DynamicBanlist(
            banned_phrases=banned,
            phrase_counts={phrase: total[phrase] for phrase in banned},
            window_chapters=window_chapters,
            repeated_tactics=ledger.pacing_history[-1].repeated_tactics
            if ledger.pacing_history
            else [],
        )
