"""Span-level evaluation, as defined in the proposal (Part 2).

* Abbreviation detection: exact match of the single B-AC token.
* Long-form detection: exact match of the B-LF I-LF* span boundaries.
* Pairing: each distinct (abbreviation, long form) pair is counted once per
  document and is correct only if both strings and their link match gold.
  Gold and predictions can carry explicit ``pairs``. When links are absent,
  the evaluator infers them with utils.link_pairs.
* Token-level per-label scores are reported too, for error analysis.

Usage:
    python src/evaluate.py --gold dev --pred results/rule_based.dev.jsonl
    python src/evaluate.py --gold dev --pred results/comparison.json --system RGCAL

JSONL predictions contain one {"id": ..., "labels": [...]} per line and can
include a "pairs" list. Use --system to select a system from a comparison report.
"""

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from prepare_data import get_spans, tokenize
from terminal_table import format_table
from utils import (
    LABELS,
    doc_key,
    format_labeled_tokens,
    link_pairs,
    load_jsonl,
    load_split,
    pair_strings,
    spans_from_labels,
)

SPAN_METRICS = (("abbreviation", "Abbreviation"), ("long_form", "Long form"), ("pair", "Pair"))
METRICS_BY_PROTOCOL = {
    "bio": SPAN_METRICS,
    "document-pairs": (("abbreviation", "Acronym type"), ("pair", "Inline pair")),
    "character-spans": SPAN_METRICS[:2],
    "token-spans": SPAN_METRICS[:2],
}
SCORE_FIELDS = ("precision", "recall", "f1")
SCORE_HEADERS = ("Precision", "Recall", "F1")
SPAN_F1_HEADERS = tuple(f"{label} F1" for _, label in SPAN_METRICS)


def prf(tp, fp, fn):
    """Return micro-averaged scores and the counts behind them."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _score_sets(gold, pred):
    tp = len(gold & pred)
    return prf(tp, len(pred) - tp, len(gold) - tp)


def _normalize_pairs(pairs, record_id, *, lowercase=True):
    if not isinstance(pairs, list):
        raise ValueError(f"pairs for record {record_id} must be a list")  # noqa: TRY004
    normalized = set()
    for pair in pairs:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(isinstance(text, str) for text in pair)):
            raise ValueError(f"Invalid pair for record {record_id}: {pair}")
        abbreviation, long_form = pair
        normalized.add((abbreviation, long_form.lower() if lowercase else long_form))
    return normalized


def gold_pair_strings(record):
    """Return explicit gold links when supplied, otherwise infer legacy links."""
    if "pairs" not in record:
        return pair_strings(record["tokens"], record["labels"])
    return _normalize_pairs(record["pairs"], record["id"])


def _document_text(text):
    """Normalize a type or definition using the AcX comparison protocol."""
    return tuple(token["text"].casefold() for token in tokenize(unicodedata.normalize("NFKC", text)))


def _evaluate_document_pairs(records, predictions, predicted_pairs):
    gold_types, found_types = set(), set()
    gold_pairs, found_pairs = set(), set()
    for index, (record, labels) in enumerate(zip(records, predictions, strict=True)):
        doc = doc_key(record)
        tokens = record["tokens"]
        if len(tokens) != len(labels):
            raise ValueError(f"Length mismatch in record {record['id']}")
        types = record.get("acronym_types", [])
        if not isinstance(types, list) or not all(isinstance(acronym, str) for acronym in types):
            raise ValueError(f"acronym_types for record {record['id']} must be a list of strings")
        gold_types.update((doc, _document_text(acronym)) for acronym in types)
        found_types.update(
            (doc, _document_text(token))
            for token, label in zip(tokens, labels, strict=True)
            if label == "B-AC"
        )
        reference = _normalize_pairs(record.get("pairs", []), record["id"], lowercase=False)
        gold_pairs.update((doc, _document_text(short), _document_text(long)) for short, long in reference)
        links = predicted_pairs[index] if predicted_pairs is not None else None
        if links is None:
            links = [
                (" ".join(tokens[start:end]), " ".join(tokens[long_start:long_end]))
                for (start, end), (long_start, long_end) in link_pairs(tokens, labels)
            ]
        found_pairs.update((doc, _document_text(short), _document_text(long)) for short, long in links)
    return {
        "abbreviation": _score_sets(gold_types, found_types),
        "pair": _score_sets(gold_pairs, found_pairs),
        "n_sentences": len(records),
    }


def _evaluate_spans(records, predictions, *, character_offsets):
    gold_short, gold_long = set(), set()
    found_short, found_long = set(), set()
    for index, (record, labels) in enumerate(zip(records, predictions, strict=True)):
        if len(record["tokens"]) != len(labels):
            raise ValueError(f"Length mismatch in record {record['id']}")
        gold_short.update((index, span) for span in get_spans(record, "acronyms"))
        gold_long.update((index, span) for span in get_spans(record, "long-forms"))
        abbreviations, long_forms = spans_from_labels(labels)
        if character_offsets:
            offsets = get_spans(record, "offsets")
            if len(offsets) != len(labels):
                raise ValueError(f"Expected one character offset per token in record {record['id']}")
            abbreviations = [(offsets[start][0], offsets[end - 1][1]) for start, end in abbreviations]
            long_forms = [(offsets[start][0], offsets[end - 1][1]) for start, end in long_forms]
        found_short.update((index, span) for span in abbreviations)
        found_long.update((index, span) for span in long_forms)
    return {
        "abbreviation": _score_sets(gold_short, found_short),
        "long_form": _score_sets(gold_long, found_long),
        "n_sentences": len(records),
    }


def evaluate(records, predictions, *, predicted_pairs=None, protocol="bio"):
    """Score predictions under the selected gold annotation protocol."""
    assert len(records) == len(predictions), "predictions must align with records"
    if predicted_pairs is not None:
        assert len(records) == len(predicted_pairs), "predicted pairs must align with records"
    if protocol == "document-pairs":
        return _evaluate_document_pairs(records, predictions, predicted_pairs)
    if protocol in ("character-spans", "token-spans"):
        return _evaluate_spans(records, predictions, character_offsets=protocol == "character-spans")
    if protocol != "bio":
        raise ValueError(f"Unknown scoring protocol {protocol!r}")
    gold_abbreviations, predicted_abbreviations = set(), set()
    gold_long_forms, predicted_long_forms = set(), set()
    gold_document_pairs, predicted_document_pairs = set(), set()
    token_counts = Counter()

    for sentence_index, (record, predicted_labels) in enumerate(zip(records, predictions)):
        gold_labels = record["labels"]
        assert len(gold_labels) == len(predicted_labels), f"length mismatch in record {record['id']}"
        gold_short, gold_long = spans_from_labels(gold_labels)
        predicted_short, predicted_long = spans_from_labels(predicted_labels)
        gold_abbreviations.update((sentence_index, span) for span in gold_short)
        predicted_abbreviations.update((sentence_index, span) for span in predicted_short)
        gold_long_forms.update((sentence_index, span) for span in gold_long)
        predicted_long_forms.update((sentence_index, span) for span in predicted_long)

        document = doc_key(record)
        gold_document_pairs.update((document, pair) for pair in gold_pair_strings(record))
        links = predicted_pairs[sentence_index] if predicted_pairs is not None else None
        if links is None:
            links = pair_strings(record["tokens"], predicted_labels)
        predicted_document_pairs.update((document, pair) for pair in links)

        for gold, predicted in zip(gold_labels, predicted_labels):
            if gold == predicted:
                token_counts["tp", gold] += 1
            else:
                token_counts["fp", predicted] += 1
                token_counts["fn", gold] += 1

    token_scores = {
        label: prf(token_counts["tp", label], token_counts["fp", label], token_counts["fn", label])
        for label in LABELS
    }
    return {
        "abbreviation": _score_sets(gold_abbreviations, predicted_abbreviations),
        "long_form": _score_sets(gold_long_forms, predicted_long_forms),
        "pair": _score_sets(gold_document_pairs, predicted_document_pairs),
        "token": token_scores,
        "n_sentences": len(records),
    }


def format_report(name, scores, token_level=False, *, protocol="bio"):
    rows = []
    for key, label in METRICS_BY_PROTOCOL[protocol]:
        metric = scores[key]
        rows.append((label, *score_values(metric), metric["tp"], metric["fp"], metric["fn"]))
    tables = [format_table(
        ("Metric", *SCORE_HEADERS, "TP", "FP", "FN"), rows,
        title=f"{name} ({scores['n_sentences']:,} sentences)", right=range(1, 7),
    )]
    if token_level and protocol == "bio":
        tables.append(format_table(
            ("Token label", *SCORE_HEADERS),
            ((label, *score_values(scores["token"][label])) for label in LABELS),
            title="Token-level scores", right=range(1, 4),
        ))
    return "\n" + "\n\n".join(tables)


def score_values(metrics):
    return tuple(f"{metrics[field]:.3f}" for field in SCORE_FIELDS)


def span_f1_values(scores):
    return tuple(f"{scores[key]['f1']:.3f}" for key, _ in SPAN_METRICS)


def dump_errors(records, predictions, path, limit=300):
    """Write mismatched sentences with their gold and predicted spans marked."""
    written = 0
    with open(path, "w", encoding="utf-8") as output:
        for record, predicted_labels in zip(records, predictions):
            gold_labels = record["labels"]
            if gold_labels == list(predicted_labels):
                continue
            tokens = record["tokens"]
            output.write(
                f"id={record['id']}\n"
                f"  GOLD: {format_labeled_tokens(tokens, gold_labels)}\n"
                f"  PRED: {format_labeled_tokens(tokens, predicted_labels)}\n\n"
            )
            written += 1
            if written >= limit:
                break
    print(f"Wrote {written} error examples to {path}")


def evaluate_prediction_file(records, path, *, system=None, protocol="bio"):
    """Score a system's report or a JSONL prediction file against aligned gold records."""
    if system is None:
        rows = load_jsonl(path)
    else:
        with Path(path).open(encoding="utf-8") as source:
            report = json.load(source)
        if not isinstance(report, dict) or not isinstance(report.get("predictions"), list):
            raise ValueError("Comparison report must contain a predictions list")
        rows = report["predictions"]
    if any(not isinstance(row, dict) or "id" not in row for row in rows):
        raise ValueError("Each prediction must have an id")

    by_id = {str(row["id"]): row for row in rows}
    missing = [record["id"] for record in records if str(record["id"]) not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} gold sentences have no prediction (e.g. {missing[:5]})")

    labels, pairs = [], []
    for record in records:
        row = by_id[str(record["id"])]
        row_labels = row.get("labels")
        pair_fields = row
        pair_key = "pairs"
        if system is not None:
            if not isinstance(row_labels, dict) or system not in row_labels:
                raise ValueError(f"Unknown system {system!r} for record {row['id']}")
            row_labels = row_labels[system]
            pair_fields = row.get("pairs", {})
            if not isinstance(pair_fields, dict):
                raise ValueError(f"Comparison pairs for record {row['id']} must be keyed by system")
            pair_key = system
        if not isinstance(row_labels, list):
            raise TypeError(f"labels for record {row['id']} must be a list")
        labels.append(row_labels)
        pairs.append(
            _normalize_pairs(pair_fields[pair_key], row["id"], lowercase=protocol != "document-pairs")
            if pair_key in pair_fields else None
        )
    return evaluate(records, labels, predicted_pairs=pairs, protocol=protocol)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default="dev", help="train | dev | all | path to gold .jsonl")
    ap.add_argument("--pred", required=True, help="predictions JSONL or a comparison report")
    ap.add_argument("--system", help="system name to score from a comparison report")
    ap.add_argument("--data", default=None, help="dataset used for train/dev split")
    ap.add_argument("--protocol", choices=METRICS_BY_PROTOCOL, default="bio",
                    help="gold annotation format and scoring rules")
    ap.add_argument("--json", action="store_true", help="output span and pair scores as JSON")
    args = ap.parse_args()

    try:
        gold = load_split(args.gold, args.data)
        scores = evaluate_prediction_file(gold, args.pred, system=args.system, protocol=args.protocol)
    except (OSError, TypeError, ValueError) as error:
        ap.error(str(error))
    if args.json:
        print(json.dumps({key: scores[key] for key, _ in METRICS_BY_PROTOCOL[args.protocol]}, indent=2))
    else:
        name = args.pred if args.system is None else f"{args.system} from {args.pred}"
        print(format_report(f"Evaluation of {name} on {args.gold}", scores, token_level=True, protocol=args.protocol))


if __name__ == "__main__":
    main()
