"""Compare the frozen RGCAL linker before and after boundary correction."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluate import SPAN_METRICS, score_values
from rgcal import (
    MODEL_PATH,
    annotate,
    describe_link,
    evaluate_annotations,
    load_model,
    reference_links,
    sentence_offsets,
)
from rgcal_correction import boundary_proposals, score_boundaries, span_positions
from terminal_table import format_table
from train_boundaries import BOUNDARY_REPORT_DIR
from train_rgcal import sdu_splits
from utils import load_jsonl, reject_evaluation_overlap, save_jsonl


def annotation_links(result):
    return [
        [*old, *recovered] for old, recovered in zip(result["existing"], result["recovered"], strict=True)
    ]


def compare_boundaries(records, model):
    """Return scores and a per-proposal audit with gold consulted after inference."""
    baseline_model = {key: value for key, value in model.items() if key != "boundary"}
    before = annotate(records, baseline_model)
    after = annotate(records, model)
    base_links, final_links = annotation_links(before), annotation_links(after)
    changes = []
    counts = Counter()
    references = [reference_links(record) for record in records]
    for record, old, new, events, gold in zip(
        records, base_links, final_links, after["boundary_changes"], references, strict=True,
    ):
        edits = {event["before"]: event["after"] for event in events}
        if [edits.get(pair, pair) for pair in old] != new:
            raise ValueError(f"unexpected link change in record {record['id']}")
        if not events:
            continue
        _, offsets = sentence_offsets(record)
        for event in events:
            old_pair, new_pair = event["before"], event["after"]
            if old_pair in gold and new_pair not in gold:
                outcome = "regression"
            elif new_pair in gold and old_pair not in gold:
                outcome = "correction"
            elif new_pair in gold:
                outcome = "both_reference"
            else:
                outcome = "still_incorrect"
            counts[outcome] += 1
            changes.append({
                "id": record["id"], "outcome": outcome, "probability": event["probability"],
                "before": describe_link(record["tokens"], offsets, old_pair),
                "after": describe_link(record["tokens"], offsets, new_pair),
            })
    proposals = boundary_proposals(records, base_links)
    probabilities = score_boundaries(proposals, model["boundary"]["pipeline"])
    diagnostics = []
    for (sentence, index, proposed, _), probability in zip(proposals, probabilities, strict=True):
        record = records[sentence]
        old_pair = base_links[sentence][index]
        text, offsets = sentence_offsets(record)
        protected = {position for pair in base_links[sentence] for position in span_positions(pair)}
        protected.update(i for i, tag in enumerate(before["labels"][sentence]) if tag == "B-AC")
        diagnostics.append({
            "id": record["id"], "sentence": text,
            "current": describe_link(record["tokens"], offsets, old_pair),
            "candidate": describe_link(record["tokens"], offsets, proposed),
            "probability": probability, "reference": proposed in references[sentence],
            "overlaps_protected_spans": bool((span_positions(proposed) - span_positions(old_pair)) & protected),
            "selected": proposed == final_links[sentence][index],
        })
    report = {
        "sentences": len(records), "threshold": model["boundary"]["threshold"],
        "baseline": evaluate_annotations(records, before["labels"], base_links),
        "corrected": evaluate_annotations(records, after["labels"], final_links),
        "unchanged_links": sum(map(len, base_links)) - len(changes),
        "changed_links": len(changes),
        "outcomes": {
            name: counts[name] for name in ("correction", "regression", "still_incorrect", "both_reference")
        },
        "changes": changes,
    }
    return report, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--test", type=Path, help="evaluation JSONL; defaults to SDU development")
    parser.add_argument("--output-dir", type=Path, default=BOUNDARY_REPORT_DIR)
    args = parser.parse_args()
    train, dev = sdu_splits()
    records = dev if args.test is None else load_jsonl(args.test)
    if args.test is not None:
        reject_evaluation_overlap(train + dev, records, "SDU train/dev")
    model = load_model(args.model)
    if "boundary" not in model:
        parser.error("model has no boundary classifier")
    report, candidates = compare_boundaries(records, model)
    split = "dev" if args.test is None else args.test.stem
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"{split}-comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_jsonl(candidates, args.output_dir / f"{split}-candidates.jsonl")
    print(format_table(
        ("System", *(title for _, title in SPAN_METRICS)),
        ((name, *("/".join(score_values(report[key][metric])) for metric, _ in SPAN_METRICS))
         for name, key in (("Without boundary correction", "baseline"), ("With boundary correction", "corrected"))),
        title="Boundary comparison (precision / recall / F1)", right=(1, 2, 3),
    ))
    print(f"{report['changed_links']} edits, {report['unchanged_links']} unchanged links. Saved {report_path}")


if __name__ == "__main__":
    main()
