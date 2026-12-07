"""Rank same-sentence abbreviation definitions using rule and CRF evidence."""

import pickle
from pathlib import Path

from candidate_generator import generate_candidates, rule_candidates, valid_pair
from evaluate import evaluate, gold_pair_strings
from pair_features import FEATURE_GROUPS, pair_features, with_interactions
from prepare_data import tokenize
from rule_based import propagate
from utils import (
    MODEL_DIR,
    OUTSIDE,
    doc_key,
    labels_from_spans,
    link_pairs,
    pair_string,
    spans_from_labels,
)

MODEL_PATH = MODEL_DIR / "rgcal.pkl"


def reference_links(record):
    """Return occurrence-level links from explicit pairs or the legacy SDU linker."""
    tokens, labels = record["tokens"], record["labels"]
    if "pairs" not in record:
        return set(link_pairs(tokens, labels))
    gold = gold_pair_strings(record)
    abbreviations, long_forms = spans_from_labels(labels)
    return {
        (acronym, long_form)
        for acronym in abbreviations
        for long_form in long_forms
        if pair_string(tokens, (acronym, long_form)) in gold
    }


def candidate_features(records, labels, marginals):
    """Return per-sentence candidate evidence without reading reference labels."""
    batches = []
    for record, predicted, confidence in zip(records, labels, marginals, strict=True):
        tokens = record["tokens"]
        batches.append([
            {"pair": pair, "sources": sorted(sources),
             "features": pair_features(tokens, pair, sources, confidence)}
            for pair, sources in generate_candidates(tokens, predicted).items()
        ])
    return batches


def feature_rows(batches, names):
    """Flatten candidate batches in order and restrict them to selected features."""
    include_interactions = set(names).intersection(FEATURE_GROUPS["interaction"])
    rows = []
    for batch in batches:
        for candidate in batch:
            features = candidate["features"]
            if include_interactions:
                features = with_interactions(features)
            rows.append({name: features[name] for name in names})
    return rows


def predict_scores(batches, model):
    rows = feature_rows(batches, model["features"])
    probabilities = iter(model["pipeline"].predict_proba(rows)[:, 1].tolist() if rows else [])
    return [[next(probabilities) for _ in batch] for batch in batches]


def occupied_positions(spans):
    return {index for start, end in spans for index in range(start, end)}


def rank_candidates(tokens, pairs, scores, threshold):
    """Keep one winner per acronym, then assign nonoverlapping links by score."""
    decisions = ["below_threshold"] * len(pairs)
    winners = set()
    occupied = set()
    for index in sorted(range(len(pairs)), key=lambda i: (-scores[i], pairs[i])):
        pair, score = pairs[index], scores[index]
        if not valid_pair(tokens, pair):
            decisions[index] = "invalid_span"
            continue
        if pair[0] in winners:
            decisions[index] = "lower_rank"
            continue
        winners.add(pair[0])
        if score <= threshold:
            continue
        positions = occupied_positions(pair)
        if occupied.intersection(positions):
            decisions[index] = "span_conflict"
            continue
        occupied.update(positions)
        decisions[index] = "accepted"
    return decisions


def hybrid_links(records, labels):
    """Return the exact links produced by the hybrid CRF's usual linker."""
    return [
        link_pairs(record["tokens"], predicted)
        for record, predicted in zip(records, labels, strict=True)
    ]


def recover_links(records, batches, scores, threshold, existing_links):
    """Add nonoverlapping definitions to acronym occurrences the hybrid left unlinked."""
    recovered = []
    for record, batch, sentence_scores, existing in zip(
        records, batches, scores, existing_links, strict=True,
    ):
        tokens = record["tokens"]
        occupied = occupied_positions(span for pair in existing for span in pair)
        ranked = sorted(
            ((score, candidate["pair"]) for candidate, score in zip(batch, sentence_scores, strict=True)),
            key=lambda item: (-item[0], item[1]),
        )
        additions = []
        for score, pair in ranked:
            if score <= threshold:
                break
            if not valid_pair(tokens, pair):
                continue
            positions = occupied_positions(pair)
            if occupied.intersection(positions):
                continue
            occupied.update(positions)
            additions.append(pair)
        recovered.append(additions)
    return recovered


def rule_first_links(records, crf_labels):
    """Prefer Regex, then Schwartz–Hearst, then the CRF's usual links."""
    output = []
    for record, labels in zip(records, crf_labels, strict=True):
        tokens = record["tokens"]
        fallback = set(link_pairs(tokens, labels))
        priorities = {}
        for pair, sources in rule_candidates(tokens).items():
            priorities[pair] = 3 if "regex" in sources else 2
        for pair in fallback:
            priorities.setdefault(pair, 1)
        pairs = list(priorities)
        decisions = rank_candidates(tokens, pairs, list(priorities.values()), 0)
        output.append([pair for pair, decision in zip(pairs, decisions) if decision == "accepted"])
    return output


def linked_labels(crf_labels, links):
    """Keep selected endpoints and any independent CRF spans that fit around them."""
    output = []
    for labels, sentence_links in zip(crf_labels, links, strict=True):
        if not sentence_links:
            output.append(labels)
            continue
        abbreviations, long_forms = spans_from_labels(labels)
        selected_abbreviations, selected_long_forms = map(list, zip(*sentence_links))
        occupied = occupied_positions(selected_abbreviations + selected_long_forms)
        abbreviations = selected_abbreviations + [
            span for span in abbreviations if not occupied.intersection(range(*span))
        ]
        long_forms = selected_long_forms + [
            span for span in long_forms if not occupied.intersection(range(*span))
        ]
        output.append(labels_from_spans(len(labels), abbreviations, long_forms))
    return output


def document_pairs(records, sentence_links):
    """Normalize occurrence-level predictions in the same space as the evaluator."""
    return {
        (doc_key(record), pair_string(record["tokens"], pair))
        for record, links in zip(records, sentence_links, strict=True)
        for pair in links
    }


def evaluate_links(records, crf_labels, sentence_links, *, existing_links=None):
    all_links = sentence_links
    if existing_links is not None:
        all_links = [
            [*existing, *added] for existing, added in zip(existing_links, sentence_links, strict=True)
        ]
    return evaluate_annotations(records, linked_labels(crf_labels, sentence_links), all_links)


def evaluate_annotations(records, labels, sentence_links):
    """Score the final annotation and its explicit links independently."""
    return evaluate(records, labels, predicted_pairs=link_strings(records, sentence_links))


def link_strings(records, sentence_links):
    """Convert explicit occurrence links to the evaluator's pair strings."""
    return [
        {pair_string(record["tokens"], pair) for pair in links}
        for record, links in zip(records, sentence_links, strict=True)
    ]


def sentence_offsets(record):
    """Return sentence text and character offsets, rebuilding them for token-only input."""
    tokens = record["tokens"]
    text = record.get("text", " ".join(tokens))
    if "offsets" in record:
        return text, record["offsets"]
    parsed = tokenize(text)
    if [token["text"] for token in parsed] == tokens:
        return text, [(token["start"], token["end"]) for token in parsed]
    offsets = []
    end = 0
    for token in tokens:
        start = text.find(token, end)
        if start < 0:
            raise ValueError(f"could not find token {token!r} in record {record['id']}")
        end = start + len(token)
        offsets.append((start, end))
    return text, offsets


def describe_link(tokens, offsets, pair):
    acronym, long_form = pair
    return {
        "acronym": tokens[acronym[0]],
        "long_form": " ".join(tokens[slice(*long_form)]),
        "acronym_tokens": acronym,
        "long_form_tokens": long_form,
        "acronym_offsets": (offsets[acronym[0]][0], offsets[acronym[1] - 1][1]),
        "long_form_offsets": (offsets[long_form[0]][0], offsets[long_form[1] - 1][1]),
    }


def load_model(path=MODEL_PATH):
    with Path(path).open("rb") as source:
        return pickle.load(source)


def detector_group(expert, hybrid_label=None):
    """Find the cutoff group for a proposal or hybrid revision."""
    if hybrid_label is None:
        return expert
    return "keep" if hybrid_label == "B-AC" else "add"


def apply_detector(labels, existing, recovered, choices, cutoffs, *, hybrid_labels=None):
    """Route free acronym positions while keeping the BIO endpoints of selected links."""
    predictions, sources = [], []
    original_labels = hybrid_labels if hybrid_labels is not None else [None] * len(labels)
    for tagged, retained, additions, selected, original in zip(
        labels, existing, recovered, choices, original_labels, strict=True,
    ):
        protected = {ac[0]: "hybrid_link" for ac, _ in retained}
        protected.update({ac[0]: "recovered_link" for ac, _ in additions})
        result = list(tagged)
        source = {}
        for index, label in enumerate(tagged):
            if index in protected:
                source[index] = (protected[index], None)
                continue
            if label not in ("B-AC", OUTSIDE):
                continue
            result[index] = OUTSIDE
            choice = selected.get(index)
            if choice is None:
                continue
            expert, confidence = choice
            group = detector_group(expert, original[index] if original is not None else None)
            cutoff = cutoffs.get(group, 1.0) if isinstance(cutoffs, dict) else cutoffs
            if confidence > cutoff:
                source[index] = choice
                result[index] = "B-AC"
        predictions.append(result)
        sources.append(source)
    return predictions, sources


def annotate(records, model, *, propagation=None):
    """Return annotations with explicit links and the selected source at each acronym."""
    labels, marginals = model["crf"].predict_with_marginals(records)
    batches = candidate_features(records, labels, marginals)
    scores = predict_scores(batches, model["logistic"])
    link_labels = propagate(records, labels, scope=propagation) if propagation else labels
    existing = hybrid_links(records, link_labels)
    recovered = recover_links(records, batches, scores, model["logistic"]["threshold"], existing)
    predictions = linked_labels(link_labels, recovered)
    legacy_predictions = predictions
    sources = None
    if "detector" in model:
        from rgcal_detector import (
            detector_candidates,
            score_detectors,
            score_revision_gates,
        )
        from rgcal_ensemble import predict_supporting_crfs

        detector = model["detector"]
        extra_crfs = predict_supporting_crfs(records, detector.get("crfs", {}))
        proposals = detector_candidates(records, labels, marginals, extra_crfs=extra_crfs)
        choices = score_detectors(proposals, detector["experts"])
        gates = detector.get("gates")
        if gates is not None:
            choices = score_revision_gates(proposals, gates, choices)
        cutoffs = detector["cutoffs"] if "cutoffs" in detector else detector["threshold"]
        predictions, sources = apply_detector(
            predictions, existing, recovered, choices, cutoffs,
            hybrid_labels=labels if gates is not None else None,
        )
    elif propagation:
        predictions = propagate(records, predictions, scope=propagation)
    original_existing, original_recovered = existing, recovered
    changes = [[] for _ in records]
    if "boundary" in model:
        from rgcal_correction import correct_boundaries

        links = [[*older, *newer] for older, newer in zip(existing, recovered, strict=True)]
        corrected, changes = correct_boundaries(records, predictions, links, model["boundary"])
        predictions = linked_labels(predictions, [[change["after"] for change in items] for items in changes])
        existing, recovered = [], []
        for pairs, old in zip(corrected, original_existing, strict=True):
            existing.append(pairs[:len(old)])
            recovered.append(pairs[len(old):])
    return {
        "labels": predictions, "existing": existing, "recovered": recovered,
        "sources": sources, "legacy_labels": legacy_predictions, "candidates": batches, "scores": scores,
        "original_existing": original_existing, "original_recovered": original_recovered,
        "boundary_changes": changes,
    }


def acronym_annotations(records, result):
    """Yield accepted acronym occurrences with offsets and model choices."""
    if result["sources"] is None:
        return
    for number, (record, choices) in enumerate(zip(records, result["sources"], strict=True), start=1):
        _, offsets = sentence_offsets(record)
        for index, (source, confidence) in choices.items():
            yield {
                "sentence": number, "sentence_id": record["id"], "document_id": doc_key(record),
                "acronym": record["tokens"][index], "token_index": index, "offsets": offsets[index],
                "source": source, "confidence": confidence,
            }


def predict(records, model, *, propagation=None):
    """Return BIO labels, the hybrid's original links, and recovered links."""
    result = annotate(records, model, propagation=propagation)
    return result["labels"], result["existing"], result["recovered"]
