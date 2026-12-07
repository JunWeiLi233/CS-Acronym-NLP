"""Generate same-sentence abbreviation-definition candidates for RGCAL.

Candidates are the union of raw Regex and parenthetical Schwartz--Hearst
proposals with CRF span combinations.  We retain source provenance and add
small boundary alternatives around observed long forms.  This produces useful
competing links and boundary negatives without pairing arbitrary text spans.
"""

from collections import defaultdict

import regex_based
from rule_based import find_definitions
from utils import chars_match, is_word, spans_from_labels

MAX_CANDIDATE_GAP = 12
MAX_BOUNDARY_VARIANT_GAP = 4


def valid_pair(tokens, pair):
    """Return whether token spans form a nonoverlapping abbreviation/link pair."""
    (ac_start, ac_end), (long_start, long_end) = pair
    size = len(tokens)
    return (
        0 <= ac_start < ac_end <= size and ac_end - ac_start == 1
        and 0 <= long_start < long_end <= size
        and (ac_end <= long_start or long_end <= ac_start)
    )


def rule_candidates(tokens):
    """Collect raw Regex and standalone Schwartz–Hearst links with their sources."""
    pairs = defaultdict(set)
    for pair in regex_based.definition_pairs(tokens):
        if valid_pair(tokens, pair):
            pairs[pair].add("regex")
    for short_index, long_form in find_definitions(tokens):
        pair = ((short_index, short_index + 1), long_form)
        if valid_pair(tokens, pair):
            pairs[pair].add("schwartz_hearst")
    return pairs


def _long_form_variants(tokens, long_form):
    """Return the observed span plus one-token trim/extension alternatives."""
    start, end = long_form
    variants = {long_form}
    if end - start > 1:
        variants.add((start + 1, end))
        variants.add((start, end - 1))
    if start > 0 and is_word(tokens[start - 1]):
        variants.add((start - 1, end))
    if end < len(tokens) and is_word(tokens[end]):
        variants.add((start, end + 1))
    return variants


def generate_candidates(tokens, crf_labels):
    """Return ``{pair: frozenset(proposing_systems)}`` for one sentence.

    ``crf`` means that its abbreviation and long-form spans were both predicted
    exactly. Cross-source and boundary alternatives can have no direct support.
    Nearby spans can compete even if the acronym only partially aligns.
    """
    candidates = rule_candidates(tokens)
    crf_abbreviations, crf_long_forms = spans_from_labels(crf_labels)
    rule_abbreviations = {pair[0] for pair in candidates}
    rule_long_forms = {pair[1] for pair in candidates}
    abbreviations = set(crf_abbreviations) | rule_abbreviations
    observed_long_forms = set(crf_long_forms) | rule_long_forms
    for abbreviation in abbreviations:
        for long_form in observed_long_forms:
            pair = (abbreviation, long_form)
            if not valid_pair(tokens, pair):
                continue
            gap = max(abbreviation[0] - long_form[1], long_form[0] - abbreviation[1])
            if (gap > MAX_CANDIDATE_GAP and pair not in candidates
                    and not chars_match(tokens[abbreviation[0]], tokens[slice(*long_form)])):
                continue
            sources = candidates.setdefault(pair, set())
            if abbreviation in crf_abbreviations and long_form in crf_long_forms:
                sources.add("crf")
            if gap <= MAX_BOUNDARY_VARIANT_GAP:
                for variant in _long_form_variants(tokens, long_form):
                    alternative = (abbreviation, variant)
                    if valid_pair(tokens, alternative):
                        candidates.setdefault(alternative, set())

    return {pair: frozenset(candidates[pair]) for pair in sorted(candidates)}
