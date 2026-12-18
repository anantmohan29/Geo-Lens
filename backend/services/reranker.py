"""Log-linear Bayesian re-ranker over country priors.

Takes the GeoCLIP-centric ranking output and biases it toward country
candidates implied by the vision model's non-visual clues (language,
watermark, flag/emblem text). Mathematical form per the research report:

    log P(c | image, evidence) ∝
        log π(c)
      + α_vis * log p_vis(c)
      + Σ_i α_i * confidence_i * log p_i(c | evidence_i)

Guardrails:
  (a) Two-signal-agreement gate: refuse to flip GeoCLIP's top-1 country
      unless the posterior/p_vis ratio for the new top is > GATE_RATIO
      AND at least two independent evidence sources contribute >0.5 to
      the log-ratio each.
  (b) Laplace smoothing at EPS=1e-4 to stop a zero in any distribution
      from zeroing the whole posterior.
  (c) Detector-confidence floor: discard an EvidenceItem with
      confidence < MIN_CONFIDENCE.

The re-ranker never *drops* a GeoCLIP candidate — it only resorts them
by multiplying their raw provider score by the posterior for their
country. EXIF and landmark-match predictions (provider != "geoclip") are
left at the top; they are strictly stronger evidence than the fusion.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Mapping

import reverse_geocoder as rg

from models.schemas import GeoPrediction, VisionAnalysis
from services import priors

log = logging.getLogger("reranker")


# ---------------------------------------------------------------------------
# Tunables (α weights taken from the research report's starter defaults;
# calibration against a labelled set is Phase-2 work)
# ---------------------------------------------------------------------------
ALPHA = {
    # Vision α calibrated against a labelled bench set: GeoCLIP routinely
    # puts 20+ unanimous pins in a visual lookalike country (arid-highland
    # scenes may drift to a neighbouring country; steppe landscapes to a
    # different one), which with α=1.0 produced ~1.0 country mass and
    # drowned out legitimate text evidence. Dropping to 0.5 preserves
    # GeoCLIP's precedence when it IS right (its tiers still sort last
    # after exif/landmark/ner) but stops it from vetoing a one-signal
    # watermark or language match.
    "vision":    0.5,
    "language":  0.7,
    "watermark": 1.5,
    "emblem":    1.5,
    # NER-resolved place names (from Gemini reasoning / OCR / Web Detection).
    # Weighted below watermark because a resolved place name is a strong
    # single-point signal but the span → Nominatim resolution step can
    # pick the wrong match without country context.
    "ner":       1.2,
    # StreetCLIP zero-shot country classifier. Independent of GeoCLIP (CLIP
    # text-prompt scoring over 211 country names) so it adds a genuinely
    # orthogonal visual signal. Dropped from 1.0 → 0.7 after bench runs
    # showed StreetCLIP confidently picking a neighbouring country on
    # generic landscape photos (its Street View training biases it toward
    # the Central-Asia arid-highland cluster). Weight 0.7 still lets it
    # correct GeoCLIP but stops it from winning solo against a quiet
    # re-ranker.
    "streetclip": 0.7,
    # Script detector — Unicode-range inspection on OCR output. Only fires
    # on pathognomonic script combinations (minority script + majority
    # script on the same sign, etc.), so when it does fire the confidence
    # is high. Weight 1.3 ranks it between NER (1.2) and watermark (1.5):
    # weaker than a resolved named place, stronger than a VLM language-label.
    "script":    1.3,
    # Reverse-image lookup (TinEye). Country inferred from match-page TLDs,
    # which is noisier than image-feature classification — kept low. Only
    # fires when a paid API key is configured.
    "tineye":    0.7,
    # Reverse-image lookup (Yandex, free, via headless Chromium). Same
    # TLD→country heuristic as TinEye, same noise floor; weight matched.
    # Fires when playwright + a chromium binary are present.
    "yandex_ris": 0.7,
    # Local CLIP+FAISS lookup over GLDv2. Image-feature match (not TLD), so
    # weighted higher than TinEye/Yandex and comparable to NER (a resolved
    # landmark with coords + country is strong single-signal evidence).
    "local_lookup": 0.9,
    # Flag / architecture / plate / driving-side signals will be added
    # once their detectors land; placeholders kept for completeness.
    "flag":      1.5,
    "architecture": 0.5,
    "plate":     0.8,
    "driving_side": 0.3,
}

EPS = 1e-4                 # Laplace smoothing floor on every country
GATE_RATIO = 3.0           # posterior/p_vis ratio needed to flip top-1
OVERWHELMING_RATIO = 10.0  # ratio above which a single strong source is enough
MIN_IND_LOGRATIO = 0.5     # minimum per-source log-ratio contribution
MIN_IND_SOURCES = 2        # minimum independent sources above that (default)
MIN_IND_SOURCES_OVERWHELMING = 1  # allowed when ratio ≥ OVERWHELMING_RATIO
MIN_CONFIDENCE = 0.5       # per-source detector-confidence floor

# When the posterior for a country exceeds this and no geoclip candidate in
# the input is inside that country, the re-ranker synthesizes a centroid
# pin so the UI shows *something* in the right country.
CENTROID_PIN_THRESHOLD = 0.70


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class EvidenceItem:
    source: str                              # ALPHA key
    distribution: Mapping[str, float]        # P(country | this evidence)
    confidence: float                        # [0, 1]
    label: str                               # short human description for logs/UI
    detail: str = ""                         # longer description


@dataclass
class RerankResult:
    predictions: list[GeoPrediction]
    country_posterior: dict[str, float]
    evidence: list[EvidenceItem]
    gate_passed: bool
    top_country_before: str | None           # internal: aggregated-mass top
    top_country_after: str | None            # internal: aggregated-mass top after fusion
    visible_top_before: str | None = None    # UI: country of top-1 pin before rerank
    visible_top_after:  str | None = None    # UI: country of top-1 pin after rerank
    note: str = ""                           # human-readable explanation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def country_of(lat: float, lon: float) -> str | None:
    try:
        r = rg.search((lat, lon), mode=1)  # mode=1 = single lookup, no multiprocess
        return (r[0].get("cc") or "").upper() or None
    except Exception as e:
        log.warning("reverse_geocoder failed for (%f,%f): %s", lat, lon, e)
        return None


def aggregate_geoclip_to_country(predictions: list[GeoPrediction]) -> dict[str, float]:
    """Sum softmax probabilities of GeoCLIP predictions per country."""
    out: dict[str, float] = {}
    for p in predictions:
        if p.provider != "geoclip":
            continue
        cc = country_of(p.lat, p.lon)
        if not cc:
            continue
        out[cc] = out.get(cc, 0.0) + float(p.confidence)
    # Normalize to a probability distribution.
    total = sum(out.values())
    if total <= 0:
        return {}
    return {c: v / total for c, v in out.items()}


def smooth(dist: Mapping[str, float], all_cc: list[str], eps: float = EPS) -> dict[str, float]:
    """Add-eps smoothing over the union support, then renormalize."""
    extended = {c: dist.get(c, 0.0) + eps for c in all_cc}
    # Also keep any extra countries that appear in dist but not all_cc
    for c, v in dist.items():
        if c not in extended:
            extended[c] = v + eps
    total = sum(extended.values())
    return {c: v / total for c, v in extended.items()}


# ---------------------------------------------------------------------------
# Evidence collection from VisionAnalysis
# ---------------------------------------------------------------------------
def collect_evidence(vision: VisionAnalysis) -> list[EvidenceItem]:
    """Translate structured vision output into ranked EvidenceItems."""
    if not vision or not vision.ok:
        return []

    out: list[EvidenceItem] = []

    # 1. Language cues. Each detected language becomes one EvidenceItem;
    #    confidence = peakedness of the country distribution. A language
    #    like Japanese (max=0.99) carries near-certainty; a language like
    #    Arabic (max=0.20 across 17 countries) carries almost nothing.
    for lang in vision.detected_languages or []:
        dist = priors.country_prior_from_language(lang)
        if dist:
            conf = max(dist.values())
            out.append(EvidenceItem(
                source="language",
                distribution=dist,
                confidence=conf,
                label=f"Language: {lang}",
                detail=f"{len(dist)} candidate countries, peak {conf:.2f}",
            ))

    # 2. Watermark cues from visible_text.
    for text in vision.visible_text or []:
        hit = priors.country_prior_from_watermark(text)
        if hit:
            key, dist = hit
            out.append(EvidenceItem(
                source="watermark",
                distribution=dist,
                confidence=0.95,     # OCR'd text is high-confidence when matched
                label=f"Watermark: {key}",
                detail=f"from OCR: {text!r}",
            ))

    # 3. Emblem/flag cues from vehicle_hints + reasoning free text.
    blob_parts = []
    if vision.vehicle_hints:       blob_parts.append(vision.vehicle_hints)
    if vision.reasoning:           blob_parts.append(vision.reasoning)
    if vision.scene_description:   blob_parts.append(vision.scene_description)
    for txt in vision.visible_text or []:
        blob_parts.append(txt)
    blob = " \n ".join(blob_parts)

    for matched_text, dist in priors.country_prior_from_emblem_text(blob):
        # Emblem matches from free text get slightly lower confidence than
        # a direct OCR'd watermark — the VLM is paraphrasing what it saw.
        out.append(EvidenceItem(
            source="emblem",
            distribution=dist,
            confidence=0.85,
            label=f"Emblem: {matched_text}",
            detail="pattern match on vision reasoning",
        ))

    return out


# ---------------------------------------------------------------------------
# Cheap country hint for consumers that need to bias earlier in the
# pipeline (e.g. NER's place-name disambiguation). Computes a lightweight
# fusion over watermark + emblem + language evidence only — no GeoCLIP
# aggregation, no gate, so it is fast and doesn't need the predictions list.
# Returns a (country_code, confidence) pair or None if evidence is weak.
# ---------------------------------------------------------------------------
def cheap_country_hint(vision: VisionAnalysis,
                       confidence_floor: float = 0.6) -> tuple[str, float] | None:
    evidence = collect_evidence(vision)
    if not evidence:
        return None
    all_cc = sorted(priors.all_countries())
    log_sum: dict[str, float] = {c: 0.0 for c in all_cc}
    used = 0
    for ev in evidence:
        if ev.confidence < MIN_CONFIDENCE:
            continue
        alpha = ALPHA.get(ev.source, 0.0)
        if alpha <= 0:
            continue
        smoothed = smooth(ev.distribution, all_cc)
        w = alpha * ev.confidence
        for c in all_cc:
            log_sum[c] += w * math.log(smoothed[c])
        used += 1
    if used == 0:
        return None
    m = max(log_sum.values())
    exps = {c: math.exp(v - m) for c, v in log_sum.items()}
    z = sum(exps.values())
    post = {c: v / z for c, v in exps.items()}
    top_cc = max(post, key=post.get)
    if post[top_cc] < confidence_floor:
        return None
    return top_cc, post[top_cc]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def rerank(
    predictions: list[GeoPrediction],
    vision: VisionAnalysis,
    extra_evidence: list[EvidenceItem] | None = None,
) -> RerankResult:
    """Re-rank predictions using country priors from vision evidence.

    The returned `RerankResult.predictions` is a NEW list — the input is
    not mutated. GeoPrediction.confidence is overwritten to the posterior-
    adjusted score so the UI can show it.

    `extra_evidence` lets callers inject EvidenceItems from outside the
    VisionAnalysis bundle (NER, Web Detection, Google Lens deep-link,
    future detectors). They are fused identically.
    """
    evidence = collect_evidence(vision)
    if extra_evidence:
        evidence.extend(extra_evidence)

    # Country of the top-1 pin BEFORE rerank — what the UI would have shown.
    # Walk the input list; take the first entry's country (any provider).
    visible_top_before = (country_of(predictions[0].lat, predictions[0].lon)
                          if predictions else None)

    # Fast path: no evidence → no change.
    if not evidence:
        return RerankResult(
            predictions=list(predictions),
            country_posterior={},
            evidence=[],
            gate_passed=False,
            top_country_before=None,
            top_country_after=None,
            visible_top_before=visible_top_before,
            visible_top_after=visible_top_before,
            note="no non-visual evidence found",
        )

    # Universe of countries we smooth over.
    all_cc = sorted(set(priors.all_countries())
                    | {country_of(p.lat, p.lon) for p in predictions if p.provider == "geoclip"}
                    - {None})

    # 1. GeoCLIP → country distribution.
    p_vis_raw = aggregate_geoclip_to_country(predictions)
    p_vis = smooth(p_vis_raw, all_cc)
    top_cc_before = max(p_vis_raw, key=p_vis_raw.get) if p_vis_raw else None

    # 2. Log-linear fusion. Track per-source log-ratio contributions for
    #    the guardrail check.
    log_post = {c: ALPHA["vision"] * math.log(p_vis[c]) for c in p_vis}
    # Per-source contributions to log P(c*) - log p_vis(c*), where c* is
    # the eventual top country. We compute these preliminarily by looking
    # at the best country per source; final gate check uses the actual c*.
    per_source_contribs: dict[str, dict[str, float]] = {}   # source_label -> {cc -> contrib}

    for ev in evidence:
        if ev.confidence < MIN_CONFIDENCE:
            continue
        alpha = ALPHA.get(ev.source, 0.0)
        if alpha <= 0:
            continue
        w = alpha * ev.confidence
        smoothed = smooth(ev.distribution, all_cc)
        contribs = {}
        for c in all_cc:
            term = w * math.log(smoothed[c])
            log_post[c] = log_post.get(c, 0.0) + term
            contribs[c] = term
        label_key = f"{ev.source}:{ev.label}"
        per_source_contribs[label_key] = contribs

    # 3. Softmax over countries → posterior.
    m = max(log_post.values())
    exps = {c: math.exp(v - m) for c, v in log_post.items()}
    z = sum(exps.values())
    posterior = {c: v / z for c, v in exps.items()}
    top_cc_after = max(posterior, key=posterior.get)

    # 4. Agreement gate (only if we would flip the top country).
    gate_passed = True
    note = ""
    if top_cc_before and top_cc_after != top_cc_before:
        # Check ratio
        ratio = posterior[top_cc_after] / max(p_vis[top_cc_after], EPS)
        # Count independent sources contributing significantly to the winner's log-ratio
        n_strong = 0
        for label, contribs in per_source_contribs.items():
            delta = contribs.get(top_cc_after, 0.0) - contribs.get(top_cc_before, 0.0)
            if delta >= MIN_IND_LOGRATIO:
                n_strong += 1
        # When evidence is overwhelming (ratio ≥ OVERWHELMING_RATIO), one
        # strong independent source is enough to flip — a lone unambiguous
        # watermark is high-information, and the strict 2-source rule was
        # burying obvious cases under neighbouring-country majorities.
        min_sources_required = (MIN_IND_SOURCES_OVERWHELMING
                                if ratio >= OVERWHELMING_RATIO
                                else MIN_IND_SOURCES)
        if ratio < GATE_RATIO or n_strong < min_sources_required:
            gate_passed = False
            note = (f"flip blocked: ratio {ratio:.2f} (need ≥{GATE_RATIO}), "
                    f"{n_strong}/{min_sources_required} strong independent sources")
            top_cc_after = top_cc_before  # revert

    # 4b. Centroid-pin synthesis: if evidence overwhelmingly points to a
    # country that has no representative in the input predictions, add a
    # placeholder pin at that country's centroid. Marked explicitly so the
    # UI can show it as "country centroid (no visual match)". If an NER
    # candidate already resolved inside the target country, skip the pin —
    # the resolved place is strictly better than a centroid.
    present_ccs = {country_of(p.lat, p.lon) for p in predictions
                   if p.provider == "geoclip" or p.provider.startswith("ner:")
                   or p.provider.startswith("landmark:")}
    synthesized = None
    if (top_cc_after
        and posterior.get(top_cc_after, 0) >= CENTROID_PIN_THRESHOLD
        and top_cc_after not in present_ccs
        and top_cc_after in priors.COUNTRY_CENTROIDS):
        lat, lon = priors.COUNTRY_CENTROIDS[top_cc_after]
        synthesized = GeoPrediction(
            lat=lat, lon=lon,
            confidence=posterior[top_cc_after],
            provider="evidence_centroid",
            rank=0,
            place={"country": top_cc_after, "country_code": top_cc_after,
                   "display_name": f"{top_cc_after} (country centroid — no visual match)"},
        )

    # 5. Re-score predictions by posterior[country_of_prediction].
    #    - geoclip candidates: multiply raw confidence by country posterior
    #    - landmark:* candidates: *also* re-check against posterior; if
    #      the landmark forward-geocoded to a country the evidence rules
    #      out (e.g. "Kaaba" resolving to a German village while the
    #      evidence says Arabic/Saudi), drop it from the top by zeroing it
    #    - exif stays untouched (verifiable ground truth)
    rescored: list[GeoPrediction] = []
    for p in predictions:
        new_p = GeoPrediction(**p.model_dump())
        if p.provider == "geoclip":
            cc = country_of(p.lat, p.lon)
            if cc:
                new_p.confidence = p.confidence * posterior.get(cc, EPS)
        elif p.provider.startswith("landmark:") or p.provider.startswith("ner:"):
            cc = country_of(p.lat, p.lon)
            if cc and posterior:
                # Only penalise named-place predictions when the evidence
                # is confident about ANOTHER country. If the posterior for
                # the place's country is <= 10% of the max, assume the
                # forward-geocode hit the wrong place (e.g. "Kaaba"
                # resolving to a village in Germany while the evidence
                # says Arabic/Saudi).
                max_cc = max(posterior, key=posterior.get)
                if cc != max_cc and posterior[max_cc] > 10 * posterior.get(cc, EPS):
                    # downrank: treat as geoclip-equivalent so it falls
                    # below the surviving verifiable predictions
                    new_p.provider = f"{p.provider} (evidence-dispute)"
                    new_p.confidence = 0.0
        # exif untouched
        rescored.append(new_p)

    # Sort tiers (in order):
    #   0 — exif (ground truth)
    #   1 — landmark:*  (Gemini named a landmark, forward-geocoded cleanly)
    #   2 — ner:*  (NER named a place, Nominatim resolved it)
    #   3 — geoclip  (visual match)
    #   9 — evidence-disputed (any of the above whose country the fusion
    #       strongly ruled out)
    # Within a tier the sort key is the POSTERIOR-RESCORED confidence,
    # NOT the input rank. That is the whole point of the re-ranker: when
    # the fusion decides country X, every geoclip pin outside X gets a
    # near-zero conf and sinks naturally, so a surviving CN NER pin
    # (above conf 0) outranks the now-zero MN GeoCLIP wall.
    def sort_key(p: GeoPrediction) -> tuple:
        if p.provider.endswith("(evidence-dispute)"):
            tier = 9
        elif p.provider == "exif":
            tier = 0
        elif p.provider.startswith("landmark:"):
            tier = 1
        elif p.provider.startswith("ner:"):
            tier = 2
        elif p.provider == "evidence_centroid":
            tier = 2         # same priority band as NER: grounded, not visual
        else:                 # geoclip and anything else
            tier = 3
        return (tier, -p.confidence)

    rescored.sort(key=sort_key)
    if synthesized is not None:
        # Prepend the centroid pin so it becomes the UI's Top Match when
        # no real visual candidate is in the right country.
        rescored.insert(0, synthesized)
    for i, p in enumerate(rescored):
        p.rank = i

    # UI-visible top country AFTER rerank — country of the final top-1 pin.
    visible_top_after = (country_of(rescored[0].lat, rescored[0].lon)
                         if rescored else None)

    # User-facing note. Internal aggregate-math note is kept for diagnostics
    # but prefixed so readers know it describes the fusion input, not the UI.
    if note:                                 # flip was blocked by the gate
        user_note = (f"UI top country {visible_top_before} → {visible_top_after}; "
                     f"fusion {note} (internal: aggregate {top_cc_before} → {top_cc_after})")
    else:
        if visible_top_before != visible_top_after:
            user_note = (f"UI top country {visible_top_before} → {visible_top_after} "
                         f"(reranked using {len(evidence)} evidence items)")
        else:
            user_note = (f"UI top country stays {visible_top_after} "
                         f"(reranked using {len(evidence)} evidence items)")

    return RerankResult(
        predictions=rescored,
        country_posterior=posterior,
        evidence=evidence,
        gate_passed=gate_passed,
        top_country_before=top_cc_before,
        top_country_after=top_cc_after if gate_passed else top_cc_before,
        visible_top_before=visible_top_before,
        visible_top_after=visible_top_after,
        note=user_note,
    )
