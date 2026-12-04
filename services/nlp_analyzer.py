"""Rule-based NLP suspicious-pattern detector with negation and span highlighting."""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PatternRule:
    category: str
    weight: int
    patterns: Tuple[str, ...]


# Word-boundary regex patterns grouped across the six core scam-signal categories.
CATEGORY_RULES: Tuple[PatternRule, ...] = (
    PatternRule(
        category="Urgency or pressure",
        weight=16,
        patterns=(
            r"\bimmediately\b",
            r"\bright now\b",
            r"\burgent(?:ly)?\b",
            r"\bwithin\s+(?:\d+|twenty[- ]four|24)\s+hours?\b",
            r"\bact now\b",
            r"\blast chance\b",
            r"\btoday only\b",
            r"\bwithout delay\b",
            r"\bbefore (?:midnight|tonight|it(?:'s| is) too late)\b",
            r"\bdo not hang up\b",
            r"\bdon't hang up\b",
        ),
    ),
    PatternRule(
        category="Threat or intimidation",
        weight=22,
        patterns=(
            r"\baccount will be (?:blocked|suspended|frozen|closed|terminated|deactivated)\b",
            r"\b(?:you will|you'll) be (?:arrested|jailed|prosecuted|fined)\b",
            r"\bpolice (?:are|is) coming\b",
            r"\bwarrant(?:s)? (?:has been|have been|issued|for your arrest)\b",
            r"\blegal action\b",
            r"\bpermanently closed\b",
            r"\bfreeze your (?:bank )?account\b",
            r"\bcriminal (?:case|charges|investigation)\b",
        ),
    ),
    PatternRule(
        category="OTP or credential request",
        weight=28,
        patterns=(
            r"\b(?:share|tell me|give me|send|read|provide|confirm|enter)\s+(?:your|the)\s+(?:otp|one[- ]time password|verification code|security code|pin|cvv|password)\b",
            r"\b(?:banking|atm|debit|credit)\s+pin\b",
            r"\b(?:card|cvv|account)\s+number\b",
            r"\b(?:otp|one[- ]time password)\b",
            r"\byour password\b",
        ),
    ),
    PatternRule(
        category="Payment or transfer request",
        weight=26,
        patterns=(
            r"\b(?:send|transfer|wire|deposit|pay)\s+(?:the\s+)?(?:money|funds|cash|amount|fee|fine|penalty)\b",
            r"\bpay now\b",
            r"\b(?:gift cards?|google play cards?|apple gift cards?|crypto(?:currency)?|bitcoin|upi)\b",
            r"\b(?:processing|release|clearance|verification)\s+fee\b",
            r"\brefund\s+(?:fee|deposit|charge)\b",
        ),
    ),
    PatternRule(
        category="Impersonation cue",
        weight=20,
        patterns=(
            r"\b(?:i am|i'm|we are|we're)\s+calling from\s+(?:your bank|the bank|customer support|fraud department|the police|police department|tax department|irs|customs|government)\b",
            r"\bfrom\s+(?:the\s+)?(?:police department|fraud department|security team|customer support|tax office|cyber cell)\b",
            r"\byour account has been (?:compromised|hacked|flagged|breached)\b",
            r"\bunauthorized (?:transaction|activity|login|access)\b",
        ),
    ),
    PatternRule(
        category="Suspicious link or verification request",
        weight=22,
        patterns=(
            r"\b(?:click|open|tap|visit|follow)\s+(?:this|the)\s+link\b",
            r"\bverify your (?:account|identity|details|kyc)\b",
            r"\bupdate your (?:kyc|account|billing|banking) details\b",
            r"\bconfirm your (?:details|identity|account)\b",
            r"https?://[^\s<>\"']+",
            r"\b(?:bit\.ly|tinyurl\.com|t\.co|rb\.gy|shorturl\.at)/[a-z0-9_-]+\b",
        ),
    ),
)

_COMPILED_RULES: Tuple[Tuple[PatternRule, Tuple[re.Pattern, ...]], ...] = tuple(
    (rule, tuple(re.compile(pat, re.IGNORECASE) for pat in rule.patterns))
    for rule in CATEGORY_RULES
)

_NEGATION_RE = re.compile(
    r"\b(?:never|do not|don't|does not|doesn't|did not|didn't|won't|will not|"
    r"cannot|can't|avoid|refuse(?:d)? to|stop|not ask(?:ing)? for|nobody|no one|without)\b",
    re.IGNORECASE,
)
_COERCIVE_CONDITIONAL_RE = re.compile(
    r"\b(?:if you (?:do not|don't)|unless you|or else)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK_RE = re.compile(r"[.!?;,\n]+|\b(?:but|however|instead|because|then)\b", re.IGNORECASE)


@dataclass(frozen=True)
class PhraseHighlight:
    text: str
    category: str
    start: int
    end: int
    weight: int


@dataclass(frozen=True)
class NLPAnalysis:
    is_empty: bool
    is_short: bool
    word_count: int
    language: Optional[str]
    nlp_score: int
    highlights: Tuple[PhraseHighlight, ...]
    matched_phrases: Tuple[str, ...]
    matched_patterns: Tuple[Dict[str, object], ...]
    mitigated_cues: Tuple[str, ...]
    notes: Tuple[str, ...]


def _clause_before(text: str, start: int) -> str:
    window = text[max(0, start - 80):start]
    parts = _CLAUSE_BREAK_RE.split(window)
    return parts[-1] if parts else window


def _is_negated_context(text: str, start: int) -> bool:
    clause = _clause_before(text, start)
    if not _NEGATION_RE.search(clause):
        return False
    # Threats like "if you don't pay now, your account will be blocked" are coercive, not protective.
    if _COERCIVE_CONDITIONAL_RE.search(clause):
        return False
    return True


def _dedupe_overlaps(items: List[PhraseHighlight]) -> List[PhraseHighlight]:
    """Keep the longest or earliest span when multiple patterns overlap inside a category."""
    ordered = sorted(items, key=lambda h: (h.start, -(h.end - h.start)))
    kept: List[PhraseHighlight] = []
    for item in ordered:
        if any(
            existing.category == item.category
            and not (item.end <= existing.start or item.start >= existing.end)
            for existing in kept
        ):
            continue
        kept.append(item)
    return kept


def analyze_transcript(
    transcript: Optional[str],
    language: Optional[str] = None,
    min_confident_words: int = 4,
) -> NLPAnalysis:
    clean = (transcript or "").strip()
    words = re.findall(r"\b\w+\b", clean)
    word_count = len(words)

    if not clean or word_count == 0:
        return NLPAnalysis(
            is_empty=True,
            is_short=True,
            word_count=0,
            language=language,
            nlp_score=0,
            highlights=(),
            matched_phrases=(),
            matched_patterns=(),
            mitigated_cues=(),
            notes=("Transcript is empty; no spoken content could be analyzed.",),
        )

    is_short = word_count < min_confident_words
    raw_highlights: List[PhraseHighlight] = []
    mitigated: List[str] = []

    for rule, regexes in _COMPILED_RULES:
        for regex in regexes:
            for match in regex.finditer(clean):
                phrase = match.group(0).strip()
                if not phrase:
                    continue
                if _is_negated_context(clean, match.start()):
                    mitigated.append(f"{rule.category}: {phrase}")
                else:
                    raw_highlights.append(
                        PhraseHighlight(
                            text=phrase,
                            category=rule.category,
                            start=match.start(),
                            end=match.end(),
                            weight=rule.weight,
                        )
                    )

    highlights = _dedupe_overlaps(raw_highlights)

    by_category: Dict[str, List[PhraseHighlight]] = {}
    for h in highlights:
        by_category.setdefault(h.category, []).append(h)

    matched_patterns: List[Dict[str, object]] = []
    category_score = 0.0
    for rule, _ in _COMPILED_RULES:
        cat_hits = by_category.get(rule.category, [])
        if not cat_hits:
            continue
        unique_texts: List[str] = []
        seen_lower = set()
        for h in cat_hits:
            key = h.text.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                unique_texts.append(h.text)
        matched_patterns.append({"category": rule.category, "matches": unique_texts})
        # First match in a category gives full weight; extra distinct matches add diminishing weight.
        extra = min(2, len(unique_texts) - 1) * (rule.weight * 0.35)
        category_score += rule.weight + extra

    # Cross-category combination bonus (e.g., urgency + OTP/payment or impersonation + threat).
    if len(matched_patterns) >= 3:
        category_score += 12
    elif len(matched_patterns) == 2:
        category_score += 6

    nlp_score = min(100, int(round(category_score)))

    # Deduplicate exact matched phrases in appearance order.
    matched_phrases: List[str] = []
    seen_phrases = set()
    for h in sorted(highlights, key=lambda item: item.start):
        low = h.text.lower()
        if low not in seen_phrases:
            seen_phrases.add(low)
            matched_phrases.append(h.text)

    dedup_mitigated: List[str] = []
    seen_mit = set()
    for m in mitigated:
        low = m.lower()
        if low not in seen_mit:
            seen_mit.add(low)
            dedup_mitigated.append(m)

    notes: List[str] = []
    if is_short:
        notes.append("Transcript is very short; automated classification has lower certainty.")
    if dedup_mitigated and not matched_phrases:
        notes.append("Potential warning phrases appeared in a protective or negated context.")
    if language and language.lower() not in {"en", "english"} and not matched_phrases:
        notes.append(
            f"Detected language '{language}'; English keyword/NLP rules may have limited coverage."
        )

    return NLPAnalysis(
        is_empty=False,
        is_short=is_short,
        word_count=word_count,
        language=language,
        nlp_score=nlp_score,
        highlights=tuple(sorted(highlights, key=lambda item: item.start)),
        matched_phrases=tuple(matched_phrases),
        matched_patterns=tuple(matched_patterns),
        mitigated_cues=tuple(dedup_mitigated),
        notes=tuple(notes),
    )
