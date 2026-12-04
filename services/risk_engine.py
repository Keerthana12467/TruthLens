"""Combined explainable risk assessment engine (NLP cues + ML classification)."""
from typing import Dict, List, Optional

import config
from services import ml_classifier, nlp_analyzer


def _build_advice(categories: List[str], classification: str, has_mitigated: bool) -> str:
    if classification == "uncertain":
        return (
            "The recording is too short, unclear, or ambiguous for confident automated classification. "
            "If this was an unexpected call asking for action, verify the caller through an independent trusted number."
        )
    if not categories and has_mitigated:
        return (
            "This transcript mentions security-related terms in a warning or protective context rather than a direct demand. "
            "Still, never share OTPs, passwords, or banking PINs with unverified callers."
        )
    if not categories and classification == "legitimate":
        return (
            "No configured scam cues were detected, though automated screening is not a guarantee. "
            "Always verify unexpected requests for money or sensitive information independently."
        )

    parts = [
        "Do not share OTPs, passwords, PINs, or card details, and do not transfer money under pressure."
    ]
    if "Suspicious link or verification request" in categories:
        parts.append("Avoid clicking links or updating KYC from unverified messages or calls.")
    if "Threat or intimidation" in categories or "Impersonation cue" in categories:
        parts.append(
            "End the call and verify independently using an official number from your bank card, statement, or trusted website."
        )
    else:
        parts.append("Verify the request independently through a trusted channel before acting.")
    return " ".join(parts)


def assess_transcript(transcript: str, language: Optional[str] = None) -> Dict[str, object]:
    nlp = nlp_analyzer.analyze_transcript(
        transcript,
        language=language,
        min_confident_words=config.MIN_TRANSCRIPT_WORDS_CONFIDENT,
    )
    ml = ml_classifier.predict_transcript(transcript)

    model_label_note = (
        "ML model trained on supplied labelled dataset."
        if ml.trained_on_real_dataset
        else "ML score uses the unvalidated synthetic demo fallback (no real labelled dataset loaded)."
    )

    if nlp.is_empty:
        return {
            "risk_score": 0,
            "risk_level": "UNCERTAIN",
            "classification": "uncertain",
            "confidence": "low",
            "summary": "No spoken words were available in the transcript to classify.",
            "flags": [],
            "advice": _build_advice([], "uncertain", False),
            "matched_patterns": [],
            "matched_phrases": [],
            "highlights": [],
            "mitigated_cues": [],
            "ml_probability": 0.0,
            "model_source": ml.model_source,
            "is_demo_fallback": ml.is_demo_fallback,
            "trained_on_real_dataset": ml.trained_on_real_dataset,
            "score_breakdown": {
                "nlp_score": 0,
                "ml_score": 0,
                "categories_detected": 0,
                "notes": list(nlp.notes) + [model_label_note],
            },
            "disclaimer": (
                "Prototype decision-support output only; not a definitive fraud verdict. " + model_label_note
            ),
        }

    ml_score = int(round(ml.suspicious_probability * 100))
    categories = [str(item["category"]) for item in nlp.matched_patterns]
    non_english_unmatched = bool(
        language and language.lower() not in {"en", "english"} and not categories
    )

    # Combine NLP cues and ML probability transparently.
    if nlp.nlp_score > 0:
        combined = int(round(0.65 * nlp.nlp_score + 0.35 * ml_score))
        # Ensure strong explicit cues (e.g. OTP + urgency) are never masked by a short clip.
        combined = max(combined, min(100, int(round(nlp.nlp_score * 0.8))))
    else:
        # When no suspicious NLP patterns fired, keep ML influence bounded to avoid false highs
        # on benign everyday conversations or negated warnings.
        damping = 0.45 if nlp.mitigated_cues else 0.70
        combined = int(round(ml_score * damping))

    if nlp.is_short and not categories:
        combined = min(combined, 45)

    combined = max(0, min(100, combined))

    # Determine classification, risk_level, confidence, and summary.
    if non_english_unmatched or (nlp.is_short and not categories):
        classification = "uncertain"
        risk_level = "UNCERTAIN"
        confidence = "low"
        summary = (
            "The transcript is too short or outside English NLP coverage for confident classification. "
            "Review manually and verify the caller independently."
        )
    elif not categories and 40 <= combined < 60:
        classification = "uncertain"
        risk_level = "UNCERTAIN"
        confidence = "low"
        summary = (
            "No explicit scam phrase matched, but language patterns were borderline. "
            "Review the transcript carefully and verify independently."
        )
    elif combined >= 60:
        classification = "suspicious"
        risk_level = "HIGH"
        confidence = "high" if len(categories) >= 2 or combined >= 75 else "medium"
        summary = (
            "Multiple high-risk scam indicators were detected across the transcript. "
            "Verify independently before taking any action."
        )
    elif combined >= 30:
        classification = "suspicious"
        risk_level = "MODERATE"
        confidence = "medium"
        summary = (
            "Suspicious language cues were detected. Review the highlighted phrases and verify the caller."
        )
    else:
        classification = "legitimate"
        risk_level = "LOW"
        confidence = "medium" if nlp.mitigated_cues or ml.is_demo_fallback else "high"
        if nlp.mitigated_cues:
            summary = (
                "Warning keywords appeared only in a protective or negated context, and overall risk appears low."
            )
        else:
            summary = (
                "No configured suspicious cues were detected and language appears benign. "
                "This does not guarantee the call is safe."
            )

    flags = [
        f"{item['category']}: {', '.join(item['matches'])}"
        for item in nlp.matched_patterns
    ]
    highlights = [
        {
            "text": h.text,
            "category": h.category,
            "start": h.start,
            "end": h.end,
        }
        for h in nlp.highlights
    ]

    notes = list(nlp.notes)
    notes.append(model_label_note)

    return {
        # Phase 1 / script.js compatible fields:
        "risk_score": combined,
        "risk_level": risk_level,
        "summary": summary,
        "flags": flags,
        "advice": _build_advice(categories, classification, bool(nlp.mitigated_cues)),
        "matched_patterns": list(nlp.matched_patterns),
        # Phase 2 explainability & ML fields:
        "classification": classification,
        "confidence": confidence,
        "matched_phrases": list(nlp.matched_phrases),
        "highlights": highlights,
        "mitigated_cues": list(nlp.mitigated_cues),
        "ml_probability": ml.suspicious_probability,
        "model_source": ml.model_source,
        "is_demo_fallback": ml.is_demo_fallback,
        "trained_on_real_dataset": ml.trained_on_real_dataset,
        "score_breakdown": {
            "nlp_score": nlp.nlp_score,
            "ml_score": ml_score,
            "categories_detected": len(categories),
            "notes": notes,
        },
        "disclaimer": (
            "Prototype decision-support output only; not a validated fraud verdict. " + model_label_note
        ),
    }
