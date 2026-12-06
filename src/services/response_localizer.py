"""Bilingual normalization of API responses.

The knowledge graph (MOOCCubeX) is mostly in Chinese, and the LLM sometimes
answers in Chinese when the context is Chinese. Before a response leaves the
API, this module walks it recursively and, for every text field that contains
Chinese characters, adds a French and an English version next to it:

    "concept": "血浆胶体渗透压"
 -> "concept": "血浆胶体渗透压",
    "concept_fr": "Pression oncotique plasmatique",
    "concept_en": "Plasma colloid osmotic pressure"

Lists of strings get list siblings (``priority_concepts_fr``...). The
original field is never modified, so existing clients keep working.

Rules:
  * identifiers are never translated (keys ending in ``id`` / ``ids``);
  * a field that already has its ``_fr`` / ``_en`` version is left alone;
  * fields named ``*_original``, ``*_fr``, ``*_en`` are left alone;
  * verified concept translations take priority over machine translation;
  * a translation failure never breaks the response (the original is kept).

Translations go through TranslationService (DeepL + SQLite cache), so a text
already translated by the GraphRAG context builder costs nothing.

Configuration:
    RESPONSE_TRANSLATION   "1" (default) or "0" to disable
    RESPONSE_LANGUAGES     default "fr,en"
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Callable

logger = logging.getLogger(__name__)

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

# Translations checked by hand; machine translation is ambiguous for them
# (e.g. DeepL renders 谱 as "Partition/Score" instead of "Spectre/Spectrum").
VERIFIED_TERMS: dict[str, dict[str, str]] = {
    "主极大": {"fr": "Maximum principal", "en": "Principal maximum"},
    "焦面": {"fr": "Plan focal", "en": "Focal plane"},
    "色": {"fr": "Couleur", "en": "Color"},
    "谱": {"fr": "Spectre", "en": "Spectrum"},
    "血浆胶体渗透压": {"fr": "Pression oncotique plasmatique",
                "en": "Plasma colloid osmotic pressure"},
    # Exercise types (MOOCCubeX "typetext")
    "单选题": {"fr": "Question à choix unique", "en": "Single-choice question"},
    "多选题": {"fr": "Question à choix multiples", "en": "Multiple-choice question"},
    "判断题": {"fr": "Question vrai/faux", "en": "True/false question"},
    "填空题": {"fr": "Question à compléter", "en": "Fill-in-the-blank question"},
}

SUFFIXES = ("_original", "_fr", "_en", "_zh")


def contains_cjk(value: Any) -> bool:
    return isinstance(value, str) and bool(CJK.search(value))


def _is_identifier(key: str) -> bool:
    k = key.lower()
    return k == "id" or k.endswith("_id") or k.endswith("_ids")


class ResponseLocalizer:

    def __init__(self, translate: Callable[[str, str], str | None],
                 languages: tuple[str, ...] = ("fr", "en")) -> None:
        self._translate = translate
        self.languages = languages
        self.failures = 0

    def _translate_text(self, text: str, lang: str, memo: dict) -> str:
        key = (text, lang)
        if key in memo:
            return memo[key]
        verified = VERIFIED_TERMS.get(text.strip())
        if verified and lang in verified:
            result = verified[lang]
        else:
            try:
                result = self._translate(text, lang) or text
            except Exception as exc:  # never break the API response
                self.failures += 1
                logger.warning("[LOCALIZER] translation failed (%s): %s",
                               lang, type(exc).__name__)
                result = text
        memo[key] = result
        return result

    def localize(self, value: Any, memo: dict | None = None) -> Any:
        memo = {} if memo is None else memo
        if isinstance(value, list):
            return [self.localize(v, memo) for v in value]
        if not isinstance(value, dict):
            return value

        out: dict[str, Any] = {}
        for key, item in value.items():
            out[key] = self.localize(item, memo)

            if not isinstance(key, str) or _is_identifier(key) \
                    or key.endswith(SUFFIXES):
                continue

            for lang in self.languages:
                sibling = f"{key}_{lang}"
                if sibling in value:
                    continue
                if contains_cjk(item):
                    out[sibling] = self._translate_text(item, lang, memo)
                elif (isinstance(item, list) and item
                      and all(isinstance(v, str) for v in item)
                      and any(contains_cjk(v) for v in item)):
                    out[sibling] = [
                        self._translate_text(v, lang, memo) if contains_cjk(v) else v
                        for v in item
                    ]
        return out


_localizer: ResponseLocalizer | None = None
_initialized = False


def get_localizer() -> ResponseLocalizer | None:
    """Shared localizer, or None when disabled or DeepL is not configured."""
    global _localizer, _initialized
    if _initialized:
        return _localizer
    _initialized = True

    if os.getenv("RESPONSE_TRANSLATION", "1").strip() == "0":
        return None
    languages = tuple(l.strip() for l in
                      os.getenv("RESPONSE_LANGUAGES", "fr,en").split(",")
                      if l.strip() in {"fr", "en"})
    try:
        from services.translation_service import TranslationService
        _localizer = ResponseLocalizer(TranslationService().translate,
                                       languages or ("fr", "en"))
    except Exception as exc:
        logger.warning("[LOCALIZER] disabled: %s", exc)
        _localizer = None
    return _localizer


def localize_response(response: Any) -> Any:
    localizer = get_localizer()
    return localizer.localize(response) if localizer else response
