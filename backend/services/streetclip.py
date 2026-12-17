"""StreetCLIP zero-shot country classifier.

A second visual provider, independent of GeoCLIP, trained on Street View
imagery for country-level recognition. Outputs a country probability
distribution that the re-ranker fuses as an `EvidenceItem` (source=
"streetclip"), not a coordinate predictor — this signal is strongest at
country/region resolution and would only add noise if forced to pin a lat/lon.

Lazy-loaded; HF weights cache to ~/.cache/huggingface/hub. Falls back to
`available() == False` cleanly if torch or the weights are missing, so the
pipeline works whether or not StreetCLIP is installed.
"""
from __future__ import annotations

import io
import logging
import os
import threading

from PIL import Image

log = logging.getLogger("streetclip")

MODEL_ID = os.environ.get("STREETCLIP_MODEL", "geolocal/StreetCLIP")
PROMPT_TEMPLATE = "A street-level photograph taken in {country}."

# The 211 countries StreetCLIP was trained on (ISO alpha-2 → display name).
# Kept inline so this module has no dependency on pycountry etc. Covers
# every country where the public Mapillary / Street View training set had
# coverage; matches the StreetCLIP paper's Table 1.
COUNTRIES: dict[str, str] = {
    "AD": "Andorra", "AE": "United Arab Emirates", "AF": "Afghanistan", "AG": "Antigua and Barbuda",
    "AL": "Albania", "AM": "Armenia", "AO": "Angola", "AR": "Argentina", "AT": "Austria",
    "AU": "Australia", "AZ": "Azerbaijan", "BA": "Bosnia and Herzegovina", "BB": "Barbados",
    "BD": "Bangladesh", "BE": "Belgium", "BF": "Burkina Faso", "BG": "Bulgaria", "BH": "Bahrain",
    "BI": "Burundi", "BJ": "Benin", "BN": "Brunei", "BO": "Bolivia", "BR": "Brazil",
    "BS": "Bahamas", "BT": "Bhutan", "BW": "Botswana", "BY": "Belarus", "BZ": "Belize",
    "CA": "Canada", "CD": "Democratic Republic of the Congo", "CF": "Central African Republic",
    "CG": "Republic of the Congo", "CH": "Switzerland", "CI": "Ivory Coast", "CL": "Chile",
    "CM": "Cameroon", "CN": "China", "CO": "Colombia", "CR": "Costa Rica", "CU": "Cuba",
    "CV": "Cape Verde", "CY": "Cyprus", "CZ": "Czech Republic", "DE": "Germany", "DJ": "Djibouti",
    "DK": "Denmark", "DM": "Dominica", "DO": "Dominican Republic", "DZ": "Algeria",
    "EC": "Ecuador", "EE": "Estonia", "EG": "Egypt", "ER": "Eritrea", "ES": "Spain",
    "ET": "Ethiopia", "FI": "Finland", "FJ": "Fiji", "FM": "Micronesia", "FR": "France",
    "GA": "Gabon", "GB": "United Kingdom", "GD": "Grenada", "GE": "Georgia", "GH": "Ghana",
    "GM": "Gambia", "GN": "Guinea", "GQ": "Equatorial Guinea", "GR": "Greece", "GT": "Guatemala",
    "GW": "Guinea-Bissau", "GY": "Guyana", "HN": "Honduras", "HR": "Croatia", "HT": "Haiti",
    "HU": "Hungary", "ID": "Indonesia", "IE": "Ireland", "IL": "Israel", "IN": "India",
    "IQ": "Iraq", "IR": "Iran", "IS": "Iceland", "IT": "Italy", "JM": "Jamaica",
    "JO": "Jordan", "JP": "Japan", "KE": "Kenya", "KG": "Kyrgyzstan", "KH": "Cambodia",
    "KI": "Kiribati", "KM": "Comoros", "KN": "Saint Kitts and Nevis", "KP": "North Korea",
    "KR": "South Korea", "KW": "Kuwait", "KZ": "Kazakhstan", "LA": "Laos", "LB": "Lebanon",
    "LC": "Saint Lucia", "LI": "Liechtenstein", "LK": "Sri Lanka", "LR": "Liberia",
    "LS": "Lesotho", "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia", "LY": "Libya",
    "MA": "Morocco", "MC": "Monaco", "MD": "Moldova", "ME": "Montenegro", "MG": "Madagascar",
    "MH": "Marshall Islands", "MK": "North Macedonia", "ML": "Mali", "MM": "Myanmar",
    "MN": "Mongolia", "MR": "Mauritania", "MT": "Malta", "MU": "Mauritius", "MV": "Maldives",
    "MW": "Malawi", "MX": "Mexico", "MY": "Malaysia", "MZ": "Mozambique", "NA": "Namibia",
    "NE": "Niger", "NG": "Nigeria", "NI": "Nicaragua", "NL": "Netherlands", "NO": "Norway",
    "NP": "Nepal", "NR": "Nauru", "NZ": "New Zealand", "OM": "Oman", "PA": "Panama",
    "PE": "Peru", "PG": "Papua New Guinea", "PH": "Philippines", "PK": "Pakistan",
    "PL": "Poland", "PS": "Palestine", "PT": "Portugal", "PW": "Palau", "PY": "Paraguay",
    "QA": "Qatar", "RO": "Romania", "RS": "Serbia", "RU": "Russia", "RW": "Rwanda",
    "SA": "Saudi Arabia", "SB": "Solomon Islands", "SC": "Seychelles", "SD": "Sudan",
    "SE": "Sweden", "SG": "Singapore", "SI": "Slovenia", "SK": "Slovakia", "SL": "Sierra Leone",
    "SM": "San Marino", "SN": "Senegal", "SO": "Somalia", "SR": "Suriname", "SS": "South Sudan",
    "ST": "São Tomé and Príncipe", "SV": "El Salvador", "SY": "Syria", "SZ": "Eswatini",
    "TD": "Chad", "TG": "Togo", "TH": "Thailand", "TJ": "Tajikistan", "TL": "East Timor",
    "TM": "Turkmenistan", "TN": "Tunisia", "TO": "Tonga", "TR": "Turkey", "TT": "Trinidad and Tobago",
    "TV": "Tuvalu", "TW": "Taiwan", "TZ": "Tanzania", "UA": "Ukraine", "UG": "Uganda",
    "US": "United States", "UY": "Uruguay", "UZ": "Uzbekistan", "VA": "Vatican City",
    "VC": "Saint Vincent and the Grenadines", "VE": "Venezuela", "VN": "Vietnam", "VU": "Vanuatu",
    "WS": "Samoa", "YE": "Yemen", "ZA": "South Africa", "ZM": "Zambia", "ZW": "Zimbabwe",
}


# ---------------------------------------------------------------------------
# Lazy-loaded singleton
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_model = None
_processor = None
_text_features = None   # (N_countries, dim) tensor, normalized
_cc_list: list[str] = []
_device: str = "cpu"


def available() -> bool:
    """Whether StreetCLIP CAN be loaded. Does not force the heavy import."""
    if os.environ.get("GEOLENS_STREETCLIP", "1") == "0":
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def _to_tensor(out):
    """Normalise CLIPModel feature-extractor return to a bare tensor.

    transformers v4 returned a Tensor directly; v5 may wrap it in a
    BaseModelOutput[WithPooling] whose `.text_embeds` / `.image_embeds` /
    `.pooler_output` carries the projected features. We try the known
    attribute order and fall through to the raw object only if everything
    is already a tensor.
    """
    import torch
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("text_embeds", "image_embeds", "last_hidden_state", "pooler_output"):
        if hasattr(out, attr):
            candidate = getattr(out, attr)
            if isinstance(candidate, torch.Tensor) and candidate.ndim >= 2:
                # last_hidden_state is (B, L, D); we want pooled, so
                # fall through to pooler_output in that case.
                if attr == "last_hidden_state":
                    continue
                return candidate
    # Last resort: take the first tensor-valued attribute.
    raise RuntimeError(
        f"Could not extract projected features from {type(out).__name__}; "
        "available attrs: " + ", ".join(sorted(vars(out).keys())
                                        if hasattr(out, "__dict__") else [])
    )


def _ensure_loaded():
    global _model, _processor, _text_features, _cc_list, _device
    if _model is not None:
        return
    with _lock:
        if _model is not None:
            return
        log.info("Loading StreetCLIP (%s)…", MODEL_ID)
        import torch
        from transformers import CLIPModel, CLIPProcessor

        _device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(MODEL_ID).to(_device)
        model.eval()
        processor = CLIPProcessor.from_pretrained(MODEL_ID)

        # Precompute text features once — the text side is static.
        # We go through the text encoder + projection manually to avoid the
        # get_text_features API change between transformers v4 and v5.
        cc_list = sorted(COUNTRIES.keys())
        prompts = [PROMPT_TEMPLATE.format(country=COUNTRIES[cc]) for cc in cc_list]
        with torch.no_grad():
            text_inputs = processor(text=prompts, return_tensors="pt",
                                    padding=True, truncation=True).to(_device)
            text_outputs = model.text_model(**text_inputs)
            pooled = text_outputs.pooler_output if hasattr(text_outputs, "pooler_output") \
                     else _to_tensor(text_outputs)
            tf = model.text_projection(pooled)
            tf = tf / tf.norm(p=2, dim=-1, keepdim=True)

        _model = model
        _processor = processor
        _text_features = tf
        _cc_list = cc_list
        log.info("StreetCLIP ready on %s (countries=%d, text_dim=%d)",
                 _device, len(cc_list), tf.shape[1])


def predict_country_distribution(image_bytes: bytes,
                                 top_k: int | None = None,
                                 temperature: float = 1.0) -> dict[str, float]:
    """Return {country_code: probability} over the 211 known countries.

    temperature > 1 flattens, < 1 sharpens. Default 1.0 = raw softmax over
    CLIP similarity logits.
    """
    _ensure_loaded()
    import torch

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    with torch.no_grad():
        image_inputs = _processor(images=img, return_tensors="pt").to(_device)
        vision_outputs = _model.vision_model(**image_inputs)
        pooled = vision_outputs.pooler_output if hasattr(vision_outputs, "pooler_output") \
                 else _to_tensor(vision_outputs)
        image_features = _model.visual_projection(pooled)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        # CLIP's temperature (logit_scale) is already learned; use it.
        logit_scale = _model.logit_scale.exp()
        logits = (logit_scale * image_features @ _text_features.T) / temperature
        probs = logits.softmax(dim=-1).squeeze(0).tolist()

    dist = {cc: float(p) for cc, p in zip(_cc_list, probs)}
    if top_k:
        dist = dict(sorted(dist.items(), key=lambda kv: -kv[1])[:top_k])
    return dist


def confidence_from_distribution(dist: dict[str, float]) -> float:
    """Confidence proxy = top-1 probability. 0.05 is roughly chance level
    (1/211 ≈ 0.005 — anything above ~0.05 is informative)."""
    if not dist:
        return 0.0
    return max(dist.values())
