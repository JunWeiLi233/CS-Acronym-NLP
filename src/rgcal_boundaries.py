"""Propose conservative left-boundary repairs for parenthetical definitions.

The CRF and rule linkers sometimes agree on the head of a long form but omit
its modifiers.  This module only proposes proper, nested extensions of an
existing ``long form (AC)`` link.  Scoring and acceptance belong to RGCAL's
training and inference code.
"""

from pair_features import alphanumeric, lcs_length
from utils import strip_plural

MAX_BOUNDARY_EXTENSION_TOKENS = 16
_PUNCTUATION_BOUNDARIES = {".", ",", ";", ":", "!", "?", "(", ")", "—", "–"}
_CONNECTORS = {"of", "in", "for", "to", "with", "by", "on", "from", "and", "or", "the", "a", "an"}
_NOMINAL_POS = {"NOUN", "PROPN", "ADJ"}
_PARTICIPIAL_TAGS = {"VBG", "VBN"}


def _word_initials(tokens):
    initials = []
    for token in tokens:
        word = alphanumeric(token)
        if word:
            initials.append(word if word.isdecimal() else word[0])
    return "".join(initials)


def _tag_lists(pos_tags, size):
    if pos_tags is None:
        return [""] * size, [""] * size
    coarse, fine = pos_tags
    if len(coarse) != size or len(fine) != size:
        raise ValueError("POS tags must align with tokens")
    return coarse, fine


def _is_nominal_start(token, coarse_tag, fine_tag):
    if coarse_tag in _NOMINAL_POS or fine_tag.startswith(("NN", "JJ")):
        return True
    if fine_tag in _PARTICIPIAL_TAGS:
        return True
    return bool(alphanumeric(token)) and token.casefold() not in _CONNECTORS


def _is_strong_boundary(token, coarse_tag, fine_tag):
    if token in _PUNCTUATION_BOUNDARIES:
        return True
    return coarse_tag in {"VERB", "AUX"} and fine_tag not in _PARTICIPIAL_TAGS


def _is_parenthetical_long_then_short(tokens, pair):
    (ac_start, ac_end), (_, long_end) = pair
    return (
        long_end < len(tokens)
        and tokens[long_end] == "("
        and ac_start == long_end + 1
        and ac_end < len(tokens)
        and tokens[ac_end] == ")"
    )


def _alignment_features(tokens, acronym, long_form):
    short = alphanumeric(strip_plural(" ".join(tokens[slice(*acronym)])))
    long_text = alphanumeric(" ".join(tokens[slice(*long_form)]))
    initials = _word_initials(tokens[slice(*long_form)])
    character_matches = lcs_length(short, long_text)
    initial_matches = lcs_length(short, initials)
    length = len(short)
    return {
        "boundary_character_alignment": character_matches / length if length else 0.0,
        "boundary_initial_alignment": initial_matches / length if length else 0.0,
        "boundary_character_matches": float(character_matches),
        "boundary_initial_matches": float(initial_matches),
    }


def _has_partial_alignment(features, acronym, tokens):
    short = alphanumeric(strip_plural(" ".join(tokens[slice(*acronym)])))
    required_matches = min(2, len(short))
    return (
        max(features["boundary_character_matches"], features["boundary_initial_matches"])
        >= required_matches
        and max(features["boundary_character_alignment"], features["boundary_initial_alignment"])
        >= 1 / 3
    )


def _boundary_features(tokens, pair, old_long_form, old_alignment, lower_bound, coarse_tags, fine_tags):
    acronym, long_form = pair
    start, end = long_form
    extension = tokens[start:old_long_form[0]]
    features = _alignment_features(tokens, acronym, long_form)
    preceding_pos = coarse_tags[start - 1] if start else "START"
    features.update({
        "boundary_start": float(start),
        "boundary_extension_tokens": float(old_long_form[0] - start),
        "boundary_long_form_tokens": float(end - start),
        "boundary_parenthetical_definition": float(_is_parenthetical_long_then_short(tokens, pair)),
        "boundary_nominal_start": float(_is_nominal_start(tokens[start], coarse_tags[start], fine_tags[start])),
        "boundary_participial_start": float(fine_tags[start] in _PARTICIPIAL_TAGS),
        "boundary_starts_clause_phrase": float(start == lower_bound),
        "boundary_preceding_pos": preceding_pos,
        "boundary_starts_pos": coarse_tags[start],
        "boundary_precedes_nominal_run": float(preceding_pos not in _NOMINAL_POS),
        "boundary_char_alignment_gain": (
            features["boundary_character_alignment"] - old_alignment["boundary_character_alignment"]
        ),
        "boundary_initial_alignment_gain": (
            features["boundary_initial_alignment"] - old_alignment["boundary_initial_alignment"]
        ),
        "boundary_connector_count": float(sum(token.casefold() in _CONNECTORS for token in extension)),
        "boundary_has_connector": float(any(token.casefold() in _CONNECTORS for token in extension)),
        "boundary_nominal_tokens": float(sum(
            tag in _NOMINAL_POS or fine.startswith(("NN", "JJ"))
            for tag, fine in zip(coarse_tags[start:end], fine_tags[start:end], strict=True)
        )),
    })
    return features


def boundary_candidates(tokens, pair, pos_tags):
    """Return sorted proper left extensions for a parenthetical definition.

    ``pos_tags`` is the ``(coarse_tags, fine_tags)`` tuple returned by
    :func:`pos.get_pos_tags`; ``None`` uses a conservative lexical fallback.
    Every result keeps the original acronym and long-form end unchanged.
    """
    acronym, old_long_form = pair
    old_start, old_end = old_long_form
    if not _is_parenthetical_long_then_short(tokens, pair):
        return []
    coarse_tags, fine_tags = _tag_lists(pos_tags, len(tokens))
    old_alignment = _alignment_features(tokens, acronym, old_long_form)
    if old_alignment["boundary_initial_alignment"] == 1.0:
        return []
    lower_bound = max(0, old_start - MAX_BOUNDARY_EXTENSION_TOKENS)
    for index in range(lower_bound, old_start):
        if _is_strong_boundary(tokens[index], coarse_tags[index], fine_tags[index]):
            lower_bound = index + 1

    proposals = []
    for start in range(lower_bound, old_start):
        if not _is_nominal_start(tokens[start], coarse_tags[start], fine_tags[start]):
            continue
        enlarged = (acronym, (start, old_end))
        features = _boundary_features(
            tokens, enlarged, old_long_form, old_alignment, lower_bound, coarse_tags, fine_tags,
        )
        if _has_partial_alignment(features, acronym, tokens):
            proposals.append((enlarged, features))
    return proposals
