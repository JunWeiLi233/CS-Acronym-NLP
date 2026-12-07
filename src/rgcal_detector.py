"""Learn which acronym detector to trust for each proposed token."""

import json
from collections import defaultdict
from functools import lru_cache

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import baseline
import regex_based
from features import CSIT_LEXICON_PATH
from rule_based import find_definitions
from utils import is_word, load_lexicon, strip_plural, upper_count

EXPERTS = (
    "hybrid_crf",
    "regex",
    "schwartz_hearst",
    "heuristic",
    "plain_crf",
    "lexicon_crf",
)
EXTRA_CRF_EXPERTS = ("plain_crf", "lexicon_crf")
HYBRID_CANDIDATE_MINIMUM = 0.15
SEED = 13


@lru_cache(maxsize=1)
def _csit_acronyms():
    with CSIT_LEXICON_PATH.open(encoding="utf-8") as source:
        return frozenset(json.load(source))


def _token_features(
    tokens, index, confidence, decoded, sources, csit_acronyms, extra_predictions,
):
    token = tokens[index]
    letters = [character for character in token if character.isalpha()]
    previous = tokens[index - 1] if index else ""
    following = tokens[index + 1] if index + 1 < len(tokens) else ""
    features = {
        "crf_acronym_probability": float(confidence.get("B-AC", 0.0)),
        "crf_outside_probability": float(confidence.get("B-O", 0.0)),
        "crf_long_form_probability": float(confidence.get("B-LF", 0.0) + confidence.get("I-LF", 0.0)),
        "crf_decoded_acronym": float(decoded == "B-AC"),
        "in_csit_lexicon": float(token in csit_acronyms or strip_plural(token) in csit_acronyms),
        "token_length": float(len(token)),
        "uppercase_count": float(upper_count(token)),
        "has_digit": float(any(character.isdigit() for character in token)),
        "has_hyphen": float("-" in token),
        "all_caps": float(bool(letters) and all(character.isupper() for character in letters)),
        "mixed_case": float(any(character.isupper() for character in letters)
                            and any(character.islower() for character in letters)),
        "in_parentheses": float(previous == "(" and following == ")"),
        "after_open_parenthesis": float(previous == "("),
        "before_close_parenthesis": float(following == ")"),
        "before_definition_delimiter": float(following in ("=", ":")),
        "after_definition_delimiter": float(previous in ("=", ":")),
        "previous_is_word": float(is_word(previous)),
        "next_is_word": float(is_word(following)),
        "at_sentence_start": float(index == 0),
        "at_sentence_end": float(index + 1 == len(tokens)),
        **{f"supports_{expert}": float(expert in sources) for expert in EXPERTS},
    }
    for expert in EXTRA_CRF_EXPERTS:
        extra_confidence, extra_decoded = extra_predictions.get(expert, ({}, ""))
        features[f"{expert}_acronym_probability"] = float(extra_confidence.get("B-AC", 0.0))
        features[f"{expert}_decoded_acronym"] = float(extra_decoded == "B-AC")
    return features


def detector_candidates(records, crf_labels, marginals, extra_crfs=None):
    """Return token candidates from bundled and optional CRF experts.

    ``extra_crfs`` maps ``plain_crf`` and/or ``lexicon_crf`` to a pair of
    sentence-aligned ``(labels_by_sentence, marginals_by_sentence)`` values.
    """
    extra_crfs = extra_crfs or {}
    unexpected = set(extra_crfs).difference(EXTRA_CRF_EXPERTS)
    if unexpected:
        raise ValueError(f"Unknown extra CRF experts: {sorted(unexpected)}")
    batches = []
    lexicon = load_lexicon()
    csit_acronyms = _csit_acronyms()
    for sentence_index, (record, labels, sentence_marginals) in enumerate(
        zip(records, crf_labels, marginals, strict=True),
    ):
        tokens = record["tokens"]
        proposed = defaultdict(set)
        extra_predictions = {
            expert: (extra_labels[sentence_index], extra_marginals[sentence_index])
            for expert, (extra_labels, extra_marginals) in extra_crfs.items()
        }
        crf_predictions = {"hybrid_crf": (labels, sentence_marginals), **extra_predictions}
        for expert, (expert_labels, expert_marginals) in crf_predictions.items():
            for index, (label, confidence) in enumerate(zip(expert_labels, expert_marginals, strict=True)):
                if label == "B-AC" or confidence.get("B-AC", 0.0) >= HYBRID_CANDIDATE_MINIMUM:
                    proposed[index].add(expert)
        for (index, _), _long_form in regex_based.definition_pairs(tokens):
            proposed[index].add("regex")
        for index, _long_form in find_definitions(tokens):
            proposed[index].add("schwartz_hearst")
        for index in baseline.detect_abbreviations(tokens, lexicon):
            proposed[index].add("heuristic")
        batches.append([
            {
                "index": index,
                "sources": tuple(source for source in EXPERTS if source in sources),
                "features": _token_features(
                    tokens,
                    index,
                    sentence_marginals[index],
                    labels[index],
                    sources,
                    csit_acronyms,
                    {
                        expert: (expert_marginals[index], expert_labels[index])
                        for expert, (expert_labels, expert_marginals) in extra_predictions.items()
                    },
                ),
            }
            for index, sources in sorted(proposed.items())
        ])
    return batches


def _fit_expert(rows, labels):
    if not rows:
        return None
    if len(set(labels)) == 1:
        return {"constant": float(labels[0])}
    pipeline = make_pipeline(
        DictVectorizer(sparse=False),
        StandardScaler(),
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=SEED),
    )
    pipeline.fit(rows, labels)
    return {"pipeline": pipeline}


def fit_detectors(records, batches):
    """Fit an occurrence-validity classifier for every detector expert."""
    examples = {expert: ([], []) for expert in EXPERTS}
    for record, batch in zip(records, batches, strict=True):
        gold = {index for index, label in enumerate(record["labels"]) if label == "B-AC"}
        for candidate in batch:
            for expert in candidate["sources"]:
                rows, labels = examples[expert]
                rows.append(candidate["features"])
                labels.append(int(candidate["index"] in gold))
    return {expert: _fit_expert(*examples[expert]) for expert in EXPERTS}


def _probabilities(model, features):
    if model is None:
        return [0.0] * len(features)
    if "constant" in model:
        return [model["constant"]] * len(features)
    return model["pipeline"].predict_proba(features)[:, 1].tolist()


def score_detectors(batches, experts):
    """Choose the highest-probability proposing expert for each token."""
    scored = [{} for batch in batches]
    for expert in EXPERTS:
        proposals = [
            (sentence, candidate)
            for sentence, batch in zip(scored, batches, strict=True)
            for candidate in batch
            if expert in candidate["sources"]
        ]
        if not proposals:
            continue
        probabilities = _probabilities(experts.get(expert), [candidate["features"] for _, candidate in proposals])
        for (sentence, candidate), probability in zip(proposals, probabilities, strict=True):
            index = candidate["index"]
            current = sentence.get(index)
            if current is None or probability > current[1]:
                sentence[index] = expert, probability
    return scored


def fit_revision_gates(records, batches):
    """Fit separate validity gates for decoded and newly proposed acronyms."""
    examples = {False: ([], []), True: ([], [])}
    for record, batch in zip(records, batches, strict=True):
        gold = {index for index, label in enumerate(record["labels"]) if label == "B-AC"}
        for candidate in batch:
            context = bool(candidate["features"]["crf_decoded_acronym"])
            rows, labels = examples[context]
            rows.append(candidate["features"])
            labels.append(int(candidate["index"] in gold))
    return {context: _fit_expert(*examples[context]) for context in examples}


def score_revision_gates(batches, gates, scored_experts):
    """Attach a context-specific acceptance confidence to routed proposals.

    The winning expert is retained from ``scored_experts``.  Each output
    sentence maps token index to ``(expert_source, gate_confidence)``.
    """
    revised = []
    for batch, routed in zip(batches, scored_experts, strict=True):
        candidates = {candidate["index"]: candidate for candidate in batch}
        grouped = {False: [], True: []}
        for index in routed:
            candidate = candidates.get(index)
            if candidate is not None:
                context = bool(candidate["features"]["crf_decoded_acronym"])
                grouped[context].append(candidate)
        confidences = {}
        for context, candidates_in_context in grouped.items():
            if not candidates_in_context:
                continue
            probabilities = _probabilities(
                gates.get(context),
                [candidate["features"] for candidate in candidates_in_context],
            )
            confidences.update({
                candidate["index"]: probability
                for candidate, probability in zip(candidates_in_context, probabilities, strict=True)
            })
        revised.append({
            index: (source, confidences[index])
            for index, (source, _expert_confidence) in routed.items()
            if index in confidences
        })
    return revised
