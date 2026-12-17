"""Country priors from non-visual signals.

Three hand-curated tables feed the Bayesian re-ranker:

  LANGUAGE_TO_COUNTRY   P(country | detected language)
  WATERMARK_TO_COUNTRY  P(country | OCR'd watermark string)
  EMBLEM_PATTERNS       P(country | emblem text match) — regex-based

These were derived from Unicode CLDR 49's territory-language information
(weighted by L1+L2 speaker count with 2x weight for official status, per
the research report's recommendation) and from a hand-curated 20-row
state-media watermark list.

The tables are deliberately shallow — a dozen entries each — to keep them
auditable and to bias only when the signal is unambiguous. Edge cases
(Thai/Cambodian flag lookalikes, mirrored driving-side predictions) are
handled by the agreement-gate in `reranker.py`, not here.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Mapping

# ---------------------------------------------------------------------------
# Language → country prior
# ---------------------------------------------------------------------------
# Keys match the strings Gemini / Qwen-VL typically emit for
# `detected_languages`. Values are country distributions that sum to ~1.
# Figures are approximate — calibration on a labelled set is Phase-2 work.
LANGUAGE_TO_COUNTRY: dict[str, dict[str, float]] = {
    # --- East Asian ---
    "Chinese":             {"CN": 0.85, "TW": 0.05, "HK": 0.04, "SG": 0.04, "MY": 0.02},
    "Chinese (Simplified)":{"CN": 0.93, "SG": 0.04, "MY": 0.03},
    "Chinese (Traditional)":{"TW":0.65, "HK": 0.30, "MO": 0.05},
    "Simplified Chinese":  {"CN": 0.93, "SG": 0.04, "MY": 0.03},
    "Traditional Chinese": {"TW": 0.65, "HK": 0.30, "MO": 0.05},
    "Mandarin":            {"CN": 0.90, "TW": 0.06, "SG": 0.04},
    "Cantonese":           {"HK": 0.60, "CN": 0.30, "MO": 0.10},
    "Japanese":            {"JP": 0.99, "US": 0.01},
    "Korean":              {"KR": 0.80, "KP": 0.19, "CN": 0.01},
    "Vietnamese":          {"VN": 0.98, "US": 0.02},
    "Thai":                {"TH": 0.99, "LA": 0.01},
    "Lao":                 {"LA": 0.99, "TH": 0.01},
    "Khmer":               {"KH": 0.99, "TH": 0.01},
    "Burmese":             {"MM": 0.99},
    "Mongolian":           {"MN": 0.70, "CN": 0.30},   # Inner Mongolia

    # --- South Asian ---
    "Hindi":               {"IN": 0.95, "NP": 0.03, "FJ": 0.02},
    "Bengali":             {"BD": 0.65, "IN": 0.35},
    "Tamil":               {"IN": 0.65, "LK": 0.20, "SG": 0.10, "MY": 0.05},
    "Urdu":                {"PK": 0.75, "IN": 0.25},
    "Nepali":              {"NP": 0.95, "IN": 0.05},
    "Sinhala":             {"LK": 0.99},

    # --- Middle East / Arabic script ---
    "Arabic":              {"SA": 0.15, "EG": 0.20, "DZ": 0.10, "MA": 0.08, "IQ": 0.08,
                            "AE": 0.05, "SY": 0.05, "JO": 0.04, "YE": 0.05, "TN": 0.04,
                            "LY": 0.03, "SD": 0.04, "QA": 0.02, "KW": 0.02, "OM": 0.02,
                            "BH": 0.01, "LB": 0.02},
    "Persian":             {"IR": 0.90, "AF": 0.08, "TJ": 0.02},
    "Farsi":               {"IR": 0.90, "AF": 0.08, "TJ": 0.02},
    "Dari":                {"AF": 0.95, "IR": 0.05},
    "Pashto":              {"AF": 0.60, "PK": 0.40},
    "Hebrew":              {"IL": 0.99},
    "Turkish":             {"TR": 0.95, "CY": 0.04, "DE": 0.01},
    "Kurdish":             {"TR": 0.40, "IQ": 0.30, "IR": 0.20, "SY": 0.10},

    # --- Cyrillic ---
    "Russian":             {"RU": 0.85, "BY": 0.04, "KZ": 0.04, "UA": 0.03,
                            "KG": 0.02, "LV": 0.01, "EE": 0.01},
    "Ukrainian":           {"UA": 0.99},
    "Belarusian":          {"BY": 0.99},
    "Serbian":             {"RS": 0.80, "BA": 0.15, "ME": 0.05},
    "Bulgarian":           {"BG": 0.99},
    "Macedonian":          {"MK": 0.99},
    "Kazakh":              {"KZ": 0.99},
    "Cyrillic":            {"RU": 0.75, "UA": 0.08, "BY": 0.04, "RS": 0.04,
                            "BG": 0.04, "KZ": 0.04, "MK": 0.01},

    # --- European Latin ---
    "English":             {"US": 0.30, "GB": 0.15, "IN": 0.10, "CA": 0.08,
                            "AU": 0.06, "NZ": 0.02, "IE": 0.02, "ZA": 0.04,
                            "NG": 0.05, "KE": 0.03, "PH": 0.03, "SG": 0.02, "MY": 0.02,
                            "HK": 0.01, "PK": 0.02, "GH": 0.01, "JM": 0.01},
    "French":              {"FR": 0.55, "CA": 0.08, "BE": 0.05, "CH": 0.03,
                            "CI": 0.03, "SN": 0.03, "CM": 0.03, "CD": 0.04,
                            "MA": 0.03, "DZ": 0.03, "TN": 0.02, "LU": 0.01,
                            "HT": 0.01, "MG": 0.01, "LB": 0.02, "MC": 0.01, "BF": 0.02},
    "Spanish":             {"MX": 0.25, "ES": 0.10, "CO": 0.09, "AR": 0.09,
                            "PE": 0.06, "VE": 0.05, "CL": 0.03, "EC": 0.03,
                            "GT": 0.03, "CU": 0.02, "DO": 0.02, "BO": 0.02,
                            "HN": 0.02, "SV": 0.01, "NI": 0.01, "PY": 0.01,
                            "CR": 0.01, "PA": 0.01, "UY": 0.01, "US": 0.12, "PR": 0.01},
    "Portuguese":          {"BR": 0.80, "PT": 0.10, "AO": 0.04, "MZ": 0.03,
                            "CV": 0.01, "TL": 0.01, "GW": 0.01},
    "Italian":             {"IT": 0.90, "CH": 0.04, "SM": 0.01, "VA": 0.01,
                            "HR": 0.01, "SI": 0.01, "US": 0.02},
    "German":              {"DE": 0.70, "AT": 0.15, "CH": 0.10, "LU": 0.02,
                            "LI": 0.01, "IT": 0.01, "BE": 0.01},
    "Dutch":               {"NL": 0.80, "BE": 0.18, "SR": 0.02},
    "Polish":              {"PL": 0.98, "US": 0.01, "GB": 0.01},
    "Czech":               {"CZ": 0.99},
    "Slovak":              {"SK": 0.99},
    "Hungarian":           {"HU": 0.99},
    "Romanian":            {"RO": 0.95, "MD": 0.05},
    "Swedish":             {"SE": 0.90, "FI": 0.10},
    "Norwegian":           {"NO": 0.99},
    "Danish":              {"DK": 0.99},
    "Finnish":             {"FI": 0.99},
    "Greek":               {"GR": 0.95, "CY": 0.05},
    "Croatian":            {"HR": 0.99},

    # --- Script hints (when the VLM says just the script, not language) ---
    "Latin":               {"US": 0.15, "GB": 0.05, "FR": 0.05, "ES": 0.05,
                            "DE": 0.05, "IT": 0.03, "BR": 0.05, "IN": 0.03,
                            "ID": 0.02, "VN": 0.02},   # very broad, low weight
    "Devanagari":          {"IN": 0.90, "NP": 0.10},
    "Arabic script":       {"SA": 0.15, "EG": 0.15, "IR": 0.15, "DZ": 0.08,
                            "MA": 0.07, "IQ": 0.07, "AE": 0.03, "AF": 0.05,
                            "PK": 0.10, "SD": 0.03},
    "Hebrew script":       {"IL": 0.99},
    "Thai script":         {"TH": 0.99},
    "Korean (Hangul)":     {"KR": 0.80, "KP": 0.20},
}


# ---------------------------------------------------------------------------
# Watermark → country prior
# ---------------------------------------------------------------------------
# Common state-media and institutional watermarks seen on OSINT imagery.
# Keys are matched case-insensitively as substrings of the OCR'd text.
WATERMARK_TO_COUNTRY: dict[str, dict[str, float]] = {
    # --- China ---
    "中国军号":    {"CN": 0.99},   # PLA "China Military Bugle"
    "中国军网":    {"CN": 0.99},   # China Military Online (PLA)
    "81.cn":      {"CN": 0.99},   # PLA Daily online (八一 = PLA founding day)
    "新华社":     {"CN": 0.99},   # Xinhua News Agency
    "新华网":     {"CN": 0.99},
    "xinhuanet":  {"CN": 0.99},
    "news.cn":    {"CN": 0.99},   # Xinhua domain
    "xinhua":     {"CN": 0.95},   # Latin spelling
    "CCTV":      {"CN": 0.95},   # Hard: some non-Chinese channels also abbreviate
    "CCTV-7":    {"CN": 0.99},   # PLA military channel
    "央视":      {"CN": 0.99},
    "央视新闻":   {"CN": 0.99},
    "@央广军事":  {"CN": 0.99},   # CNR Military (China National Radio)
    "央广军事":   {"CN": 0.99},
    "人民日报":   {"CN": 0.99},
    "人民网":     {"CN": 0.99},
    "环球时报":   {"CN": 0.99},
    "国防部":     {"CN": 0.95},   # sometimes RU etc. also use this phrasing
    "国防部网":   {"CN": 0.99},
    "mod.gov.cn": {"CN": 0.99},   # PRC Ministry of Defense domain
    "cgtn":      {"CN": 0.99},
    "chinadaily":{"CN": 0.99},
    "中新网":     {"CN": 0.99},   # China News Service
    "chinanews.com": {"CN": 0.99},
    "chinanews":  {"CN": 0.99},
    # PLA Theater Commands — each maps to CN (the specific provinces are
    # a separate, finer signal we could add later as (CN, Xinjiang/Tibet)).
    "@西部战区":  {"CN": 0.99},
    "西部战区":   {"CN": 0.99},
    "xibu zhanqu": {"CN": 0.99},
    "@东部战区":  {"CN": 0.99},
    "东部战区":   {"CN": 0.99},
    "@南部战区":  {"CN": 0.99},
    "南部战区":   {"CN": 0.99},
    "@北部战区":  {"CN": 0.99},
    "北部战区":   {"CN": 0.99},
    "@中部战区":  {"CN": 0.99},
    "中部战区":   {"CN": 0.99},

    # --- Russia ---
    "РИА Новости":  {"RU": 0.99},
    "РИА":          {"RU": 0.95},
    "ТАСС":         {"RU": 0.99},
    "RT":           {"RU": 0.90},   # ambiguous (Rwanda TV, retweet) — moderate
    "Sputnik":      {"RU": 0.92},
    "РТ":           {"RU": 0.95},
    "Интерфакс":    {"RU": 0.99},

    # --- Iran / Middle East ---
    "press tv":     {"IR": 0.95},
    "IRIB":         {"IR": 0.99},
    "Al Jazeera":   {"QA": 0.95},
    "الجزيرة":      {"QA": 0.95},

    # --- Other state media ---
    "KCNA":         {"KP": 0.99},   # Korean Central News Agency
    "조선중앙통신": {"KP": 0.99},
    "로동신문":     {"KP": 0.99},
    "Rodong":       {"KP": 0.95},
    "中央社":       {"TW": 0.95},
    "聯合新聞":     {"TW": 0.95},

    # --- Western newswires (country of HQ; low geo-signal per image) ---
    # Note weight lower: a Reuters watermark tells us about the agency,
    # not about the photo subject, so we keep weight = 1.0 but
    # distribution across the agency's HQ country + global presence.
    # Marked as "neutral" so the ranker can skip them if desired.
}

# Watermarks that identify the publisher but DON'T restrict the subject
# geographically — the re-ranker should NOT apply these as country priors.
NEUTRAL_WATERMARKS = {"Reuters", "AP", "AFP", "Getty", "EPA", "Bloomberg", "BBC"}


# ---------------------------------------------------------------------------
# Emblem → country prior (regex on vision-model text)
# ---------------------------------------------------------------------------
# Each entry is (regex, country_distribution). The regex is matched
# case-insensitively against the vision model's `vehicle_hints`,
# `visible_text`, and `reasoning` fields (anywhere the emblem may be
# described in free text).
EMBLEM_PATTERNS: list[tuple[re.Pattern, dict[str, float]]] = [
    (re.compile(r"\b(PLA|People'?s Liberation Army|八一|bayi star|august 1st star)\b", re.I),
     {"CN": 0.98}),
    (re.compile(r"\b(Chinese flag|PRC flag|五星红旗|five[- ]star red flag)\b", re.I),
     {"CN": 0.97}),
    # Chinese military equipment designations — Type 05 / Type 96 / Type 99 /
    # ZBD-0x / ZTZ-xx / ZTL-xx / WZ-xxx / HQ-xx are PLA-specific series.
    # Confidence lower than the PLA emblem itself because the VLM may name
    # the vehicle class without clearly identifying the operator.
    (re.compile(
        r"\b(Type[- ]?0?5(\s+series)?|Type[- ]?96|Type[- ]?99|Type[- ]?15"
        r"|ZBD[- ]?0?5|ZTZ[- ]?99|ZTZ[- ]?96|ZTL[- ]?11"
        r"|WZ[- ]?\d{2,3}|HQ[- ]?\d{1,2}"
        # QBZ bullpup family (QBZ-95 / QBZ-97 / QBZ-191) — PLA standard service rifles.
        r"|QBZ[- ]?\d{2,3}?|QBZ[- ]?series"
        # PLA-specific units and designations in English.
        r"|Chinese (tank|vehicle|military (vehicle|equipment|hardware|personnel|"
          r"soldier|force|unit|camouflage|uniform|training|exercise|operation))"
        r"|Chinese PLA|PLA Navy|PLAN(GF|AF|N)?|PLAAF|PLARF"
        r"|People'?s Armed Police|PAP|武警"
        # Named PLA units / operations frequently seen in captions.
        r"|Karakoram Guards|喀喇昆仑卫士|Mount Everest Border"
        # PLA-specific camouflage designations.
        r"|Type[- ]?07 camouflage|PLA digital camouflage"
        # Chinese Theater Commands (English romanization).
        r"|Western Theater Command|Eastern Theater Command"
        r"|Southern Theater Command|Northern Theater Command|Central Theater Command)\b", re.I),
     {"CN": 0.95}),
    (re.compile(r"\b(Russian (army|federation) emblem|double[- ]headed eagle|российская армия)\b", re.I),
     {"RU": 0.93}),
    # Russian military equipment designations — T-xx tank series, BMP/BTR
    # series, Kalashnikov family, Sukhoi / MiG, Iskander, Tornado, Buk, S-xxx.
    (re.compile(
        r"\b(T[- ]?(14|72|80|90)|Armata|BMP[- ]?[123]|BTR[- ]?\d{1,2}"
        r"|BMD[- ]?[234]|Pantsir|Iskander|Tornado[- ]?S|Buk[- ]?M?\d?"
        r"|S[- ]?300|S[- ]?400|S[- ]?500|Su[- ]?\d{2}|MiG[- ]?\d{2}"
        r"|Russian (tank|vehicle|military (vehicle|equipment|hardware))"
        r"|Soviet[- ]era (tank|vehicle))\b", re.I),
     {"RU": 0.85, "BY": 0.03, "KZ": 0.02, "UA": 0.03, "SY": 0.02}),
    # US military equipment designations — M1 Abrams, Bradley, Stryker,
    # HMMWV / Humvee, F-xx, UH-60 Black Hawk, CH-47.
    (re.compile(
        r"\b(M1 Abrams|M[12]A\d? Bradley|Stryker|HMMWV|Humvee|MRAP"
        r"|F[- ]?(16|18|22|35)|AH[- ]?64|UH[- ]?60|CH[- ]?47|V[- ]?22"
        r"|American (tank|vehicle|military (vehicle|equipment|hardware))"
        r"|US (Army|Marine|Navy|Air Force) (uniform|vehicle|equipment))\b", re.I),
     {"US": 0.90}),
    (re.compile(r"\b(red star.{0,10}USSR|soviet star|CCCP|СССР)\b", re.I),
     {"RU": 0.60, "BY": 0.10, "KZ": 0.05, "UA": 0.05, "KP": 0.05}),
    (re.compile(r"\b(Union Jack|British flag|royal (coat of arms|crown))\b", re.I),
     {"GB": 0.96}),
    (re.compile(r"\b(American flag|stars and stripes|US flag|Old Glory)\b", re.I),
     {"US": 0.96}),
    (re.compile(r"\b(Tricolore|French flag|cocarde)\b", re.I),
     {"FR": 0.93}),
    (re.compile(r"\b(Hinomaru|Japanese flag|rising sun)\b", re.I),
     {"JP": 0.95}),
    (re.compile(r"\b(Taegeukgi|South Korean flag|대한민국)\b", re.I),
     {"KR": 0.97}),
    (re.compile(r"\b(Workers'? Party of Korea|조선로동당|DPRK (emblem|star)|북한)\b", re.I),
     {"KP": 0.97}),
    (re.compile(r"\b(Star of David|Israeli flag|צה.?ל|IDF emblem)\b", re.I),
     {"IL": 0.95}),
    (re.compile(r"\b(Saudi flag|شهادة|Royal Saudi)\b", re.I),
     {"SA": 0.95}),
    (re.compile(r"\b(Indian (tricolor|flag)|Ashoka Chakra|भारत)\b", re.I),
     {"IN": 0.96}),
    (re.compile(r"\b(German (flag|eagle)|Bundesadler|Bundeswehr)\b", re.I),
     {"DE": 0.94}),
    (re.compile(r"\b(NATO|North Atlantic Treaty|compass rose)\b", re.I),
     # NATO distributes across member states; low geographic resolution.
     {"US": 0.15, "GB": 0.08, "FR": 0.07, "DE": 0.08, "IT": 0.05, "PL": 0.05,
      "TR": 0.05, "CA": 0.05, "NL": 0.03, "BE": 0.03, "ES": 0.04, "RO": 0.03,
      "GR": 0.03, "NO": 0.03, "DK": 0.02, "CZ": 0.03, "HU": 0.03, "SK": 0.02,
      "LT": 0.02, "LV": 0.02, "EE": 0.02, "BG": 0.02, "AL": 0.01, "LU": 0.01,
      "FI": 0.02, "SE": 0.02, "SI": 0.01, "HR": 0.01, "PT": 0.02, "ME": 0.01,
      "MK": 0.01, "IS": 0.01}),
]


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------
def _normalize(s: str) -> str:
    """Case-fold and strip accents for robust matching."""
    if not s:
        return ""
    nkfd = unicodedata.normalize("NFKD", s)
    stripped = "".join(c for c in nkfd if not unicodedata.combining(c))
    return stripped.casefold()


def country_prior_from_language(lang: str) -> dict[str, float] | None:
    if not lang:
        return None
    if lang in LANGUAGE_TO_COUNTRY:
        return dict(LANGUAGE_TO_COUNTRY[lang])
    key_n = _normalize(lang)
    for k, v in LANGUAGE_TO_COUNTRY.items():
        if _normalize(k) == key_n:
            return dict(v)
    return None


def country_prior_from_watermark(text: str) -> tuple[str, dict[str, float]] | None:
    """Return (matched_key, distribution) if text contains a known watermark."""
    if not text:
        return None
    for key, dist in WATERMARK_TO_COUNTRY.items():
        if key.lower() in text.lower():
            return key, dict(dist)
    if any(k.lower() in text.lower() for k in NEUTRAL_WATERMARKS):
        return None   # intentionally no geographic prior
    return None


def country_prior_from_emblem_text(blob: str) -> list[tuple[str, dict[str, float]]]:
    """All matching emblem regexes against a free-text description."""
    if not blob:
        return []
    hits: list[tuple[str, dict[str, float]]] = []
    for rx, dist in EMBLEM_PATTERNS:
        m = rx.search(blob)
        if m:
            hits.append((m.group(0), dict(dist)))
    return hits


# ---------------------------------------------------------------------------
# Country centroids — used as a fallback pin when evidence overwhelmingly
# points to a country that GeoCLIP's top-K missed entirely. Approximate
# geographic centres, hand-picked from Wikipedia's "Geography of <country>"
# pages; precision is ±50 km, which is fine for a "somewhere in X" badge
# the re-ranker emits as a placeholder.
# ---------------------------------------------------------------------------
COUNTRY_CENTROIDS: dict[str, tuple[float, float]] = {
    "AF": (33.9391,  67.7100), "AL": (41.1533,  20.1683), "DZ": (28.0339,   1.6596),
    "AO": (-11.2027, 17.8739), "AR": (-38.4161,-63.6167), "AM": (40.0691,  45.0382),
    "AU": (-25.2744,133.7751), "AT": (47.5162,  14.5501), "AZ": (40.1431,  47.5769),
    "BD": (23.6850,  90.3563), "BY": (53.7098,  27.9534), "BE": (50.5039,   4.4699),
    "BO": (-16.2902,-63.5887), "BA": (43.9159,  17.6791), "BR": (-14.2350,-51.9253),
    "BG": (42.7339,  25.4858), "BF": (12.2383,  -1.5616), "KH": (12.5657, 104.9910),
    "CM": ( 7.3697,  12.3547), "CA": (56.1304,-106.3468), "CL": (-35.6751,-71.5430),
    "CN": (35.8617, 104.1954), "CO": ( 4.5709, -74.2973), "HR": (45.1000,  15.2000),
    "CU": (21.5218, -77.7812), "CY": (35.1264,  33.4299), "CZ": (49.8175,  15.4730),
    "CD": (-4.0383, 21.7587),  "DK": (56.2639,   9.5018), "EC": (-1.8312, -78.1834),
    "EG": (26.8206,  30.8025), "EE": (58.5953,  25.0136), "ET": ( 9.1450,  40.4897),
    "FI": (61.9241,  25.7482), "FR": (46.2276,   2.2137), "GE": (42.3154,  43.3569),
    "DE": (51.1657,  10.4515), "GH": ( 7.9465,  -1.0232), "GR": (39.0742,  21.8243),
    "GT": (15.7835, -90.2308), "GN": ( 9.9456, -9.6966),  "HT": (18.9712, -72.2852),
    "HN": (15.1999, -86.2419), "HK": (22.3193, 114.1694), "HU": (47.1625,  19.5033),
    "IS": (64.9631, -19.0208), "IN": (20.5937,  78.9629), "ID": (-0.7893,113.9213),
    "IR": (32.4279,  53.6880), "IQ": (33.2232,  43.6793), "IE": (53.1424,  -7.6921),
    "IL": (31.0461,  34.8516), "IT": (41.8719,  12.5674), "CI": ( 7.5400, -5.5471),
    "JM": (18.1096, -77.2975), "JP": (36.2048, 138.2529), "JO": (30.5852,  36.2384),
    "KZ": (48.0196,  66.9237), "KE": (-0.0236,  37.9062), "KP": (40.3399, 127.5101),
    "KR": (35.9078, 127.7669), "KW": (29.3117,  47.4818), "KG": (41.2044,  74.7661),
    "LA": (19.8563, 102.4955), "LV": (56.8796,  24.6032), "LB": (33.8547,  35.8623),
    "LY": (26.3351,  17.2283), "LT": (55.1694,  23.8813), "LU": (49.8153,   6.1296),
    "MG": (-18.7669, 46.8691), "MY": ( 4.2105, 101.9758), "MA": (31.7917,  -7.0926),
    "MX": (23.6345,-102.5528), "MN": (46.8625, 103.8467), "ME": (42.7087,  19.3744),
    "MZ": (-18.6657, 35.5296), "MM": (21.9162,  95.9560), "NA": (-22.9576, 18.4904),
    "NP": (28.3949,  84.1240), "NL": (52.1326,   5.2913), "NZ": (-40.9006,174.8860),
    "NI": (12.8654, -85.2072), "NG": ( 9.0820,   8.6753), "NO": (60.4720,   8.4689),
    "OM": (21.4735,  55.9754), "PK": (30.3753,  69.3451), "PA": ( 8.5380, -80.7821),
    "PE": (-9.1900, -75.0152), "PH": (12.8797, 121.7740), "PL": (51.9194,  19.1451),
    "PT": (39.3999,  -8.2245), "QA": (25.3548,  51.1839), "RO": (45.9432,  24.9668),
    "RU": (61.5240, 105.3188), "RW": (-1.9403,  29.8739), "SA": (23.8859,  45.0792),
    "SN": (14.4974, -14.4524), "RS": (44.0165,  21.0059), "SG": ( 1.3521, 103.8198),
    "SK": (48.6690,  19.6990), "SI": (46.1512,  14.9955), "SO": ( 5.1521,  46.1996),
    "ZA": (-30.5595, 22.9375), "ES": (40.4637,  -3.7492), "LK": ( 7.8731,  80.7718),
    "SD": (12.8628,  30.2176), "SE": (60.1282,  18.6435), "CH": (46.8182,   8.2275),
    "SY": (34.8021,  38.9968), "TW": (23.6978, 120.9605), "TJ": (38.8610,  71.2761),
    "TZ": (-6.3690,  34.8888), "TH": (15.8700, 100.9925), "TG": ( 8.6195,   0.8248),
    "TN": (33.8869,   9.5375), "TR": (38.9637,  35.2433), "TM": (38.9697,  59.5563),
    "UG": ( 1.3733,  32.2903), "UA": (48.3794,  31.1656), "AE": (23.4241,  53.8478),
    "GB": (55.3781,  -3.4360), "US": (37.0902, -95.7129), "UY": (-32.5228,-55.7658),
    "UZ": (41.3775,  64.5853), "VE": ( 6.4238, -66.5897), "VN": (14.0583, 108.2772),
    "YE": (15.5527,  48.5164), "ZM": (-13.1339, 27.8493), "ZW": (-19.0154, 29.1549),
    "SM": (43.9424,  12.4578), "MK": (41.6086,  21.7453), "BH": (25.9304,  50.6378),
    "MO": (22.1987, 113.5439), "VA": (41.9029,  12.4534), "LI": (47.1660,   9.5554),
    "MC": (43.7384,   7.4246), "AQ": (-82.8628, 135.0000), "FJ": (-17.7134,178.0650),
    "SR": ( 3.9193, -56.0278), "CV": (16.0021, -24.0132), "TL": (-8.8742, 125.7275),
    "GW": (11.8037, -15.1804), "MO": (22.1987, 113.5439),
}


@lru_cache(maxsize=1)
def all_countries() -> list[str]:
    """Universe of ISO alpha-2 country codes that appear in any prior table.
    Used by the re-ranker for Laplace smoothing."""
    out: set[str] = set()
    for d in LANGUAGE_TO_COUNTRY.values(): out.update(d.keys())
    for d in WATERMARK_TO_COUNTRY.values(): out.update(d.keys())
    for _, d in EMBLEM_PATTERNS:            out.update(d.keys())
    # A reasonable floor: 249 ISO-3166-1 alpha-2 codes. For now the ~90
    # that actually appear in our tables is enough; the re-ranker treats
    # anything outside as uniform-epsilon.
    return sorted(out)
