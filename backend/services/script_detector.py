"""Unicode-script → country prior.

Runs over OCR output (vision.visible_text + scene_description) and returns
a country-code probability distribution. Strong-signal scripts (Uyghur
Arabic with Hanzi context, Tibetan, Mongolian traditional with Hanzi)
pin specific CN regions; weaker signals (Hanzi, Cyrillic, Thai) give
general country biases.

Fires as its own `EvidenceItem` (source="script") in the Bayesian re-ranker,
so it can combine with StreetCLIP / NER evidence rather than overriding them.
"""
from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Unicode ranges (inclusive)
# ---------------------------------------------------------------------------
_HANZI               = (0x4E00, 0x9FFF)
_HANZI_EXT_A         = (0x3400, 0x4DBF)
_TIBETAN             = (0x0F00, 0x0FFF)
_MONGOLIAN_TRAD      = (0x1800, 0x18AF)
_ARABIC              = (0x0600, 0x06FF)
_ARABIC_SUPPLEMENT   = (0x0750, 0x077F)
_CYRILLIC            = (0x0400, 0x04FF)
_THAI                = (0x0E00, 0x0E7F)
_HANGUL              = (0xAC00, 0xD7AF)
_HIRAGANA            = (0x3040, 0x309F)
_KATAKANA            = (0x30A0, 0x30FF)
_DEVANAGARI          = (0x0900, 0x097F)
_HEBREW              = (0x0590, 0x05FF)
_GREEK               = (0x0370, 0x03FF)
_GEORGIAN            = (0x10A0, 0x10FF)
_ARMENIAN            = (0x0530, 0x058F)

# Uyghur-specific Arabic vowels/consonants (post-1983 orthography).
# Finding any of these inside an Arabic run ≈ Uyghur, not standard Arabic.
_UYGHUR_MARKERS = set("ۇۆۋېىڭ")  # ۇ ۆ ۋ ې ى ڭ


@dataclass
class ScriptEvidence:
    distribution: dict[str, float]
    confidence: float
    label: str
    detail: str


def _count(text: str, lo: int, hi: int) -> int:
    return sum(1 for ch in text if lo <= ord(ch) <= hi)


def _has_uyghur_markers(text: str) -> bool:
    return any(ch in _UYGHUR_MARKERS for ch in text)


def detect(visible_text: list[str] | None,
           scene_description: str = "",
           reasoning: str = "") -> ScriptEvidence | None:
    """Scan OCR text + scene description for scripts and return the
    strongest country prior they imply. None if no informative script.

    Order of checks is *most discriminative first* — once a strong signal
    fires (Tibetan, Uyghur+Hanzi, Mongolian+Hanzi), we return it rather
    than mix with weaker ones. Multi-script layering (both Hanzi AND
    Tibetan on a border-region sign) is handled by the compound branches.
    """
    parts: list[str] = []
    if visible_text:
        parts.extend(visible_text)
    if scene_description:
        parts.append(scene_description)
    if reasoning:
        parts.append(reasoning)
    blob = " ".join(parts)
    if not blob.strip():
        return None

    hanzi      = _count(blob, *_HANZI) + _count(blob, *_HANZI_EXT_A)
    tibetan    = _count(blob, *_TIBETAN)
    mongolian  = _count(blob, *_MONGOLIAN_TRAD)
    arabic     = _count(blob, *_ARABIC) + _count(blob, *_ARABIC_SUPPLEMENT)
    cyrillic   = _count(blob, *_CYRILLIC)
    thai       = _count(blob, *_THAI)
    hangul     = _count(blob, *_HANGUL)
    kana       = _count(blob, *_HIRAGANA) + _count(blob, *_KATAKANA)
    devanagari = _count(blob, *_DEVANAGARI)
    hebrew     = _count(blob, *_HEBREW)
    greek      = _count(blob, *_GREEK)
    georgian   = _count(blob, *_GEORGIAN)
    armenian   = _count(blob, *_ARMENIAN)
    uyghur     = arabic >= 2 and _has_uyghur_markers(blob)

    # --- compound / pathognomonic signals ---
    if tibetan >= 2 and hanzi >= 1:
        return ScriptEvidence(
            distribution={"CN": 0.95, "IN": 0.03, "BT": 0.02},
            confidence=0.95,
            label="Tibetan + Hanzi (Xizang signal)",
            detail=f"{tibetan} Tibetan + {hanzi} Hanzi codepoint(s)",
        )
    if tibetan >= 2:
        # Tibetan without Hanzi: still mostly PRC (Xizang), but BT/IN possible
        return ScriptEvidence(
            distribution={"CN": 0.82, "IN": 0.09, "BT": 0.07, "NP": 0.02},
            confidence=min(1.0, 0.65 + 0.03 * tibetan),
            label="Tibetan script",
            detail=f"{tibetan} Tibetan codepoint(s)",
        )
    if uyghur and hanzi >= 1:
        return ScriptEvidence(
            distribution={"CN": 0.95, "KZ": 0.02, "UZ": 0.02, "KG": 0.01},
            confidence=0.92,
            label="Uyghur Arabic + Hanzi (Xinjiang signal)",
            detail=f"Uyghur-specific vowels + {hanzi} Hanzi",
        )
    if uyghur:
        return ScriptEvidence(
            distribution={"CN": 0.55, "KZ": 0.15, "UZ": 0.10, "KG": 0.08,
                          "TR": 0.05, "SA": 0.04, "IR": 0.03},
            confidence=0.68,
            label="Uyghur Arabic (vowel markers)",
            detail=f"{arabic} Arabic + Uyghur-specific codepoints",
        )
    if mongolian >= 1 and hanzi >= 1:
        return ScriptEvidence(
            distribution={"CN": 0.85, "MN": 0.15},
            confidence=0.85,
            label="Mongolian traditional + Hanzi (Inner Mongolia signal)",
            detail=f"{mongolian} Mongolian + {hanzi} Hanzi",
        )
    if mongolian >= 1:
        return ScriptEvidence(
            distribution={"MN": 0.70, "CN": 0.30},
            confidence=0.72,
            label="Mongolian traditional script",
            detail=f"{mongolian} Mongolian codepoint(s)",
        )

    # --- script-only signals ---
    if hanzi >= 3:
        # Hanzi without a disambiguator — could be CN/TW/HK/SG/MO/JP-kanji-only
        return ScriptEvidence(
            distribution={"CN": 0.70, "TW": 0.10, "HK": 0.08, "SG": 0.06, "MO": 0.03, "JP": 0.03},
            confidence=min(1.0, 0.4 + 0.05 * hanzi),
            label=f"Hanzi ({hanzi} chars)",
            detail="CJK Unified Ideographs without JP kana",
        )
    if hangul >= 2:
        return ScriptEvidence(
            distribution={"KR": 0.90, "KP": 0.10},
            confidence=0.85,
            label="Hangul script",
            detail=f"{hangul} Hangul syllable(s)",
        )
    if kana >= 2:
        return ScriptEvidence(
            distribution={"JP": 1.0},
            confidence=0.92,
            label="Japanese kana",
            detail=f"{kana} kana codepoint(s)",
        )
    if thai >= 2:
        return ScriptEvidence(
            distribution={"TH": 0.95, "LA": 0.05},
            confidence=0.88,
            label="Thai script",
            detail=f"{thai} Thai codepoint(s)",
        )
    if hebrew >= 2:
        return ScriptEvidence(
            distribution={"IL": 0.95, "PS": 0.05},
            confidence=0.90,
            label="Hebrew script",
            detail=f"{hebrew} Hebrew codepoint(s)",
        )
    if georgian >= 2:
        return ScriptEvidence(
            distribution={"GE": 1.0},
            confidence=0.92,
            label="Georgian (Mkhedruli)",
            detail=f"{georgian} Georgian codepoint(s)",
        )
    if armenian >= 2:
        return ScriptEvidence(
            distribution={"AM": 1.0},
            confidence=0.92,
            label="Armenian script",
            detail=f"{armenian} Armenian codepoint(s)",
        )
    if devanagari >= 2:
        return ScriptEvidence(
            distribution={"IN": 0.80, "NP": 0.20},
            confidence=0.75,
            label="Devanagari script",
            detail=f"{devanagari} Devanagari codepoint(s)",
        )
    if greek >= 3:
        return ScriptEvidence(
            distribution={"GR": 0.88, "CY": 0.12},
            confidence=0.75,
            label="Greek script",
            detail=f"{greek} Greek codepoint(s)",
        )
    if cyrillic >= 4:
        # Cyrillic is widely shared — low confidence without secondary cues
        return ScriptEvidence(
            distribution={"RU": 0.55, "UA": 0.12, "BY": 0.08, "KZ": 0.08,
                          "KG": 0.05, "BG": 0.04, "RS": 0.04, "MK": 0.02, "MD": 0.02},
            confidence=0.5,
            label=f"Cyrillic ({cyrillic} chars)",
            detail="Cyrillic without disambiguators",
        )

    return None
