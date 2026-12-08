"""Fit RGCAL's long-form boundary correction."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import prf
from rgcal import (
    MODEL_PATH,
    annotate,
    document_pairs,
    hybrid_links,
    load_model,
    reference_links,
)
from rgcal_correction import boundary_proposals, score_boundaries, select_boundaries
from train_rgcal import (
    CACHE_DIR,
    HYBRID_GROUPS,
    REPORT_DIR,
    SEED,
    gold_document_pairs,
    out_of_fold_candidates,
    save_pickle,
    training_data_hash,
    training_splits,
)

BOUNDARY_REPORT_DIR = REPORT_DIR / "boundaries"
THRESHOLDS = tuple(step / 50 for step in range(51))


def training_links(oof_links, gold):
    """Pair real CRF outputs with controlled truncations of annotated spans."""
    seeds = []
    for observed, references in zip(oof_links, gold, strict=True):
        pairs = set(observed) | references
        for acronym, (start, end) in references:
            for index in range(start + 1, end):
                pairs.add((acronym, (index, end)))
                pairs.add((acronym, (start, index)))
        seeds.append(sorted(pairs))
    return seeds


def pair_metrics(records, links, gold):
    predicted = document_pairs(records, links)
    tp = len(predicted & gold)
    return prf(tp, len(predicted) - tp, len(gold) - tp)


def tune_boundary_threshold(records, labels, links, proposals, scores):
    """Maximize SDU dev pair F1 while keeping its exact reference links."""
    gold = gold_document_pairs(records)
    reference = [reference_links(record) for record in records]
    trials = []
    for cutoff in THRESHOLDS:
        corrected, changes = select_boundaries(records, labels, links, proposals, scores, cutoff)
        regressions = sum(
            change["before"] in expected and change["after"] not in expected
            for events, expected in zip(changes, reference, strict=True)
            for change in events
        )
        trials.append({
            "threshold": cutoff, "changes": sum(map(len, changes)),
            "regressions": regressions,
            **pair_metrics(records, corrected, gold),
        })
    return max(trials, key=trial_rank), trials


def trial_rank(trial):
    return trial["regressions"] == 0, trial["f1"], trial["precision"], -trial["changes"], trial["threshold"]


def train_boundaries(base_model, model_path, report_dir, cache_root, *, train_path=None, dev_path=None):
    started = perf_counter()
    model = load_model(base_model)
    train, dev = training_splits(train_path, dev_path)
    dev_hash = hashlib.sha256(dev_path.read_bytes()).hexdigest() if dev_path is not None else None
    if (model["training_data_sha256"] != training_data_hash(train_path)
            or model.get("development_data_sha256") != dev_hash
            or model["crf"].groups != HYBRID_GROUPS):
        raise ValueError("boundary training requires the checkpoint's training and development data and hybrid CRF")
    model.pop("boundary", None)

    cache = cache_root / model.get("detector_training_fingerprint", model["training_fingerprint"])
    _, (oof_labels, _), folds = out_of_fold_candidates(train, cache)
    gold = [reference_links(record) for record in train]
    observed = hybrid_links(train, oof_labels)
    seeds = training_links(observed, gold)
    proposals = boundary_proposals(train, seeds)
    examples = [features for _, _, _, features in proposals]
    targets = [int(pair in gold[sentence]) for sentence, _, pair, _ in proposals]
    counts = Counter(targets)
    if not counts[0] or not counts[1]:
        raise ValueError("boundary training needs POS tags and both positive and negative candidates")

    dev_annotation = annotate(dev, model)
    dev_labels = dev_annotation["labels"]
    dev_links = [
        [*existing, *recovered] for existing, recovered in zip(
            dev_annotation["existing"], dev_annotation["recovered"], strict=True,
        )
    ]
    dev_proposals = boundary_proposals(dev, dev_links)
    weight_trials = []
    for weight in (None, "balanced"):
        pipeline = make_pipeline(
            DictVectorizer(sparse=False), StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000, random_state=SEED, class_weight=weight),
        ).fit(examples, targets)
        scores = score_boundaries(dev_proposals, pipeline)
        best, trials = tune_boundary_threshold(dev, dev_labels, dev_links, dev_proposals, scores)
        weight_trials.append((pipeline, {**best, "class_weight": weight, "threshold_trials": trials}))
    pipeline, selected = max(weight_trials, key=lambda trial: trial_rank(trial[1]))
    model["boundary"] = {"pipeline": pipeline, "threshold": selected["threshold"]}
    model["boundary_fit_seconds"] = perf_counter() - started
    save_pickle(model, model_path)
    report = {
        "training_sentences": len(train), "development_sentences": len(dev),
        "folds": folds, "training_candidates": {"positive": counts[1], "negative": counts[0]},
        "development_candidates": len(dev_proposals),
        "before_correction": pair_metrics(dev, dev_links, gold_document_pairs(dev)),
        "selected": selected, "weight_trials": [report for _, report in weight_trials],
        "seconds": model["boundary_fit_seconds"],
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "training.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Boundary model saved to {model_path}")
    print(f"Selected cutoff {selected['threshold']:.2f}, dev pair F1 {selected['f1']:.4f}, "
          f"{selected['changes']:,} edits. Training report saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=MODEL_PATH)
    parser.add_argument("--model-out", type=Path, default=MODEL_PATH)
    parser.add_argument("--report-dir", type=Path, default=BOUNDARY_REPORT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--train", type=Path, help="explicit training JSONL")
    parser.add_argument("--dev", type=Path, help="explicit development JSONL")
    args = parser.parse_args()
    if (args.train is None) != (args.dev is None):
        parser.error("--train and --dev must be supplied together")
    train_boundaries(
        args.base_model, args.model_out, args.report_dir, args.cache_dir,
        train_path=args.train, dev_path=args.dev,
    )


if __name__ == "__main__":
    main()
