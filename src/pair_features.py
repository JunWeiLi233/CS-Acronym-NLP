"""Pair-level evidence features for Rule-Guided Confidence-Aware Linking.

The functions in this module only describe an acronym and a proposed long
form. Candidate generation and classifier scoring remain separate.
"""

from utils import strip_plural

FEATURE_GROUPS = {
    "alignment": ("character_alignment",),
    "confidence": (
        "acronym_confidence",
        "long_form_mean_confidence",
        "long_form_min_confidence",
        "combined_span_confidence",
    ),
    "structure": (
        "long_form_then_acronym",
        "acronym_then_long_form",
        "equals_definition",
        "colon_definition",
        "parenthesis_delimiter",
    ),
    "proximity": ("token_gap", "normalized_proximity", "long_form_precedes"),
    "agreement": (
        "regex_support",
        "schwartz_hearst_support",
        "crf_span_support",
        "rule_agreement",
        "rule_statistical_agreement",
    ),
    "morphology": (
        "acronym_length",
        "long_form_token_count",
        "has_digit",
        "has_hyphen",
        "all_caps_acronym",
        "mixed_case_acronym",
        "word_initial_alignment",
    ),
    "interaction": (
        "confidence_x_structure",
        "alignment_x_rule_agreement",
        "alignment_x_proximity",
        "digit_x_confidence",
    ),
}


def alphanumeric(text):
    return "".join(char.casefold() for char in text if char.isalnum())


def lcs_length(left, right):
    """Return the longest common subsequence length for two strings."""
    previous = [0] * (len(right) + 1)
    for left_char in left:
        current = [0]
        for index, right_char in enumerate(right, start=1):
            if left_char == right_char:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def _lcs_ratio(left, right):
    return lcs_length(left, right) / len(left) if left else 0.0


def _confidence(marginals, index, label):
    if marginals is None or index >= len(marginals):
        return 0.0
    return float(marginals[index].get(label, 0.0))


def _word_initials(tokens):
    """Initial characters, retaining a leading numeric token such as ``3D``."""
    initials = []
    for token in tokens:
        for component in token.split("-"):
            word = alphanumeric(component)
            if word:
                initials.append(word if word[0].isdigit() else word[0])
    return "".join(initials)


def _structure(tokens, acronym, long_form):
    ac_start, ac_end = acronym
    lf_start, lf_end = long_form
    long_first_delimiter = ac_start == lf_end + 1 and tokens[lf_end] == "("
    short_first_delimiter = lf_start == ac_end + 1 and tokens[ac_end] == "("
    long_then_short = (long_first_delimiter and ac_end < len(tokens)
                       and tokens[ac_end] in (")", ",", ";"))
    short_then_long = short_first_delimiter and lf_end < len(tokens) and tokens[lf_end] == ")"
    equals = ac_end < len(tokens) and tokens[ac_end] == "=" and lf_start == ac_end + 1
    colon = ac_end < len(tokens) and tokens[ac_end] == ":" and lf_start == ac_end + 1
    return {
        "long_form_then_acronym": float(long_then_short),
        "acronym_then_long_form": float(short_then_long),
        "equals_definition": float(equals),
        "colon_definition": float(colon),
        "parenthesis_delimiter": float(long_first_delimiter or short_first_delimiter),
    }


def pair_features(tokens, pair, sources=(), marginals=None):
    """Return numeric evidence for ``((ac_start, ac_end), (lf_start, lf_end))``.

    ``sources`` contains the systems that proposed this *specific* candidate.
    A ``crf`` source means the CRF predicted both corresponding spans, even
    when its own generic linker would have selected a different relationship.
    """
    acronym, long_form = pair
    ac_start, ac_end = acronym
    lf_start, lf_end = long_form
    short_text = " ".join(tokens[ac_start:ac_end])
    long_tokens = tokens[lf_start:lf_end]
    normalized_short = alphanumeric(strip_plural(short_text))
    normalized_long = alphanumeric(" ".join(long_tokens))
    initials = _word_initials(long_tokens)

    acronym_confidences = [_confidence(marginals, index, "B-AC") for index in range(ac_start, ac_end)]
    long_confidences = [
        _confidence(marginals, index, "B-LF" if index == lf_start else "I-LF")
        for index in range(lf_start, lf_end)
    ]
    acronym_confidence = sum(acronym_confidences) / len(acronym_confidences) if acronym_confidences else 0.0
    long_mean = sum(long_confidences) / len(long_confidences) if long_confidences else 0.0
    long_min = min(long_confidences) if long_confidences else 0.0

    sources = set(sources)
    rule_support = {"regex", "schwartz_hearst"} & sources
    gap = max(ac_start - lf_end, lf_start - ac_end, 0)
    letters = [char for char in short_text if char.isalpha()]
    features = {
        "character_alignment": _lcs_ratio(normalized_short, normalized_long),
        "word_initial_alignment": _lcs_ratio(normalized_short, initials),
        "acronym_confidence": acronym_confidence,
        "long_form_mean_confidence": long_mean,
        "long_form_min_confidence": long_min,
        "combined_span_confidence": (acronym_confidence + long_mean) / 2,
        "token_gap": float(gap),
        "normalized_proximity": 1 / (1 + gap),
        "long_form_precedes": float(lf_end <= ac_start),
        "regex_support": float("regex" in sources),
        "schwartz_hearst_support": float("schwartz_hearst" in sources),
        "crf_span_support": float("crf" in sources),
        "rule_agreement": float(len(rule_support) == 2),
        "rule_statistical_agreement": float(bool(rule_support) and "crf" in sources),
        "acronym_length": float(len(normalized_short)),
        "long_form_token_count": float(len(long_tokens)),
        "has_digit": float(any(char.isdigit() for char in short_text)),
        "has_hyphen": float("-" in short_text),
        "all_caps_acronym": float(bool(letters) and all(char.isupper() for char in letters)),
        "mixed_case_acronym": float(any(char.isupper() for char in letters) and any(char.islower() for char in letters)),
    }
    features.update(_structure(tokens, acronym, long_form))
    return features


def with_interactions(features):
    """Add the optional, general interaction features without mutating input."""
    enriched = dict(features)
    structure = max(
        enriched["long_form_then_acronym"],
        enriched["acronym_then_long_form"],
        enriched["equals_definition"],
        enriched["colon_definition"],
    )
    enriched.update({
        "confidence_x_structure": enriched["combined_span_confidence"] * structure,
        "alignment_x_rule_agreement": enriched["character_alignment"] * enriched["rule_agreement"],
        "alignment_x_proximity": enriched["character_alignment"] * enriched["normalized_proximity"],
        "digit_x_confidence": enriched["has_digit"] * enriched["combined_span_confidence"],
    })
    return enriched
