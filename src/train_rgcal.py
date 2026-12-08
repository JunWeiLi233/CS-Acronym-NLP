"""Train RGCAL using out-of-fold hybrid CRF predictions on bundled SDU."""

import argparse
import hashlib
import json
import pickle
import random
import sys
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_systems import HYBRID_GROUPS, SAVED_CRF_SETTINGS
from crf_model import CRFModel
from evaluate import gold_pair_strings, prf, span_f1_values
from features import CSIT_LEXICON_PATH
from pair_features import FEATURE_GROUPS
from rgcal import (
    MODEL_PATH,
    annotate,
    apply_detector,
    candidate_features,
    detector_group,
    document_pairs,
    evaluate_links,
    feature_rows,
    hybrid_links,
    load_model,
    predict_scores,
    recover_links,
    reference_links,
)
from rgcal_detector import (
    EXPERTS,
    detector_candidates,
    fit_detectors,
    score_detectors,
)
from rgcal_ensemble import fit_supporting_crfs, predict_supporting_crfs
from terminal_table import format_table
from utils import (
    DATA_DIR,
    LEXICON_PATH,
    RESULTS_DIR,
    doc_key,
    load_jsonl,
    reject_evaluation_overlap,
    split_records,
)

SDU_PATH = DATA_DIR / "SDU-train-data.partial.jsonl"
REPORT_DIR = RESULTS_DIR / "rgcal"
CACHE_DIR = REPORT_DIR / "cache"
SEED = 13
N_FOLDS = 5
THRESHOLDS = (*[step / 20 for step in range(20)], 0.975, 0.99, 1.0)
BASE_GROUPS = ("alignment", "confidence", "structure", "proximity", "agreement", "morphology")


def sdu_splits():
    train, dev = split_records(load_jsonl(SDU_PATH), seed=SEED)
    reject_evaluation_overlap(train, dev, SDU_PATH.name)
    return train, dev


def fold_indices(records, n_folds=N_FOLDS, seed=SEED):
    """Group documents, joining any groups that contain duplicate sentences."""
    parent = {}

    def root(group):
        while parent[group] != group:
            group = parent[group]
        return group

    first_document = {}
    for record in records:
        document = doc_key(record)
        parent.setdefault(document, document)
        text = tuple(token.casefold() for token in record["tokens"])
        prior = first_document.setdefault(text, document)
        parent[root(document)] = root(prior)

    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[root(doc_key(record))].append(index)
    if not 2 <= n_folds <= len(groups):
        raise ValueError("fold count must be between two and the number of independent groups")

    shuffled = list(groups.values())
    random.Random(seed).shuffle(shuffled)
    folds = [[] for _ in range(n_folds)]
    for group in sorted(shuffled, key=len, reverse=True):
        min(folds, key=len).extend(group)
    return [sorted(fold) for fold in folds]


def software_versions():
    versions = {"python": sys.version.split()[0]}
    for package in ("python-crfsuite", "spacy", "en-core-web-sm", "scikit-learn", "numpy", "scipy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def training_splits(train_path=None, dev_path=None):
    if (train_path is None) != (dev_path is None):
        raise ValueError("Specify both training and development files")
    if train_path is None:
        return sdu_splits()
    train, dev = load_jsonl(train_path), load_jsonl(dev_path)
    if not train or not dev:
        raise ValueError("Training and development files must both contain records")
    reject_evaluation_overlap(train, dev, train_path)
    return train, dev


def training_data_hash(train_path=None):
    return hashlib.sha256((train_path or SDU_PATH).read_bytes()).hexdigest()


def cache_key(train_path=None, dev_path=None):
    """Invalidate cached CRF evidence when inputs, dependencies or code change."""
    source = Path(__file__).parent
    modules = (
        "train_rgcal", "rgcal", "rgcal_detector", "rgcal_ensemble",
        "candidate_generator", "pair_features", "compare_systems",
        "crf_model", "features", "pos", "regex_based", "rule_based", "baseline",
        "evaluate", "utils",
    )
    data_paths = (train_path, dev_path) if train_path is not None else (SDU_PATH,)
    paths = (*data_paths, LEXICON_PATH, CSIT_LEXICON_PATH, *(source / f"{name}.py" for name in modules))
    digest = hashlib.sha256(json.dumps(software_versions(), sort_keys=True).encode())
    for path in paths:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def supporting_cache_path(cache_root, folds, train_path=None):
    """Keep the CRF evidence reusable across changes to the acronym scorer."""
    source = Path(__file__).parent
    modules = ("rgcal_ensemble", "crf_model", "features", "pos", "rule_based", "utils")
    settings = {"versions": software_versions(), "folds": folds, "crf": SAVED_CRF_SETTINGS}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in (train_path or SDU_PATH, LEXICON_PATH, CSIT_LEXICON_PATH, *(source / f"{name}.py" for name in modules)):
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return cache_root / "supporting-crfs" / digest.hexdigest()


def save_pickle(value, path):
    """Replace a completed cache entry or model atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            pickle.dump(value, output, protocol=pickle.HIGHEST_PROTOCOL)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def cached(path, build):
    if path.is_file():
        with path.open("rb") as source:
            return pickle.load(source)
    value = build()
    save_pickle(value, path)
    return value


def fit_crf(records, groups):
    started = perf_counter()
    model = CRFModel(groups=groups, backend="crfsuite", **SAVED_CRF_SETTINGS).fit(records)
    return model, perf_counter() - started


def out_of_fold_candidates(train, cache_dir, *, previous_cache=None):
    """Persist each fold's held-out token predictions, marginals and candidates."""
    folds = fold_indices(train)
    batches = [None] * len(train)
    oof_labels, oof_marginals = [None] * len(train), [None] * len(train)
    fold_reports = []
    for number, indices in enumerate(folds, start=1):
        current_path = cache_dir / f"fold-{number}.pkl"
        path = current_path
        if previous_cache is not None and not path.is_file():
            previous = previous_cache / path.name
            if previous.is_file():
                path = previous

        def build(indices=indices, number=number):
            held_out = set(indices)
            fitting = [record for i, record in enumerate(train) if i not in held_out]
            validation = [train[i] for i in indices]
            reject_evaluation_overlap(fitting, validation, f"fold {number} training")
            model, fit_seconds = fit_crf(fitting, HYBRID_GROUPS)
            started = perf_counter()
            labels, marginals = model.predict_with_marginals(validation)
            candidates = candidate_features(validation, labels, marginals)
            return {
                "ids": [record["id"] for record in validation],
                "crf_labels": labels, "marginals": marginals, "candidates": candidates,
                "fit_seconds": fit_seconds, "features_seconds": perf_counter() - started,
            }

        print(f"Fold {number}/{len(folds)} ({len(indices):,} held-out sentences)"
              + (" · cached" if path.is_file() else ""), flush=True)
        fold = cached(path, build)
        if fold["ids"] != [train[index]["id"] for index in indices]:
            raise ValueError(f"cached fold {number} does not match the selected records")
        if path != current_path:
            save_pickle(fold, current_path)
        for index, candidates, labels, marginals in zip(
            indices, fold["candidates"], fold["crf_labels"], fold["marginals"], strict=True,
        ):
            batches[index] = candidates
            oof_labels[index] = labels
            oof_marginals[index] = marginals
        fold_reports.append({
            "fold": number, "validation_ids": fold["ids"],
            "training_sentences": len(train) - len(indices),
            "fit_seconds": fold["fit_seconds"], "features_seconds": fold["features_seconds"],
        })
    return batches, (oof_labels, oof_marginals), fold_reports


def reference_labels(records, batches):
    labels = []
    for record, batch in zip(records, batches, strict=True):
        links = reference_links(record)
        labels.extend(int(candidate["pair"] in links) for candidate in batch)
    return labels


def gold_document_pairs(records):
    return {(doc_key(record), pair) for record in records for pair in gold_pair_strings(record)}


def tune_threshold(records, batches, scores, existing):
    """Choose the cutoff by dev pair F1 after preserving the hybrid links."""
    gold = gold_document_pairs(records)
    retained = document_pairs(records, existing)
    best = None
    trials = []
    for threshold in THRESHOLDS:
        recovered = recover_links(records, batches, scores, threshold, existing)
        predicted = retained | document_pairs(records, recovered)
        tp = len(gold & predicted)
        metrics = prf(tp, len(predicted) - tp, len(gold) - tp)
        trials.append({"threshold": threshold, **metrics})
        rank = metrics["f1"], metrics["precision"], threshold
        if best is None or rank > best:
            best = rank
    return best[2], trials


def coefficients(model):
    pipeline = model["pipeline"]
    vectorizer, _, logistic = pipeline.steps
    weights = zip(vectorizer[1].get_feature_names_out(), logistic[1].coef_[0], strict=True)
    return {
        "intercept": float(logistic[1].intercept_[0]),
        "weights": dict(sorted(weights, key=lambda item: (-abs(item[1]), item[0]))),
    }


def fit_logistic(groups, training, train_y, dev, dev_labels, dev_batches):
    selection_started = perf_counter()
    names = tuple(name for group in groups for name in FEATURE_GROUPS[group])
    train_x = feature_rows(training, names)
    existing = hybrid_links(dev, dev_labels)
    variants = []
    for class_weight in (None, "balanced"):
        started = perf_counter()
        pipeline = make_pipeline(
            DictVectorizer(sparse=False), StandardScaler(),
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=SEED,
                               class_weight=class_weight),
        )
        pipeline.fit(train_x, train_y)
        fit_seconds = perf_counter() - started
        model = {"pipeline": pipeline, "features": names, "groups": groups}
        scores = predict_scores(dev_batches, model)
        threshold, trials = tune_threshold(dev, dev_batches, scores, existing)
        model["threshold"] = threshold
        recovered = recover_links(dev, dev_batches, scores, threshold, existing)
        metrics = evaluate_links(dev, dev_labels, recovered, existing_links=existing)
        report = {
            "class_weight": class_weight, "threshold": threshold, "fit_seconds": fit_seconds,
            "threshold_trials": trials, "metrics": metrics,
        }
        variants.append((model, report))
    model, selected = max(variants, key=lambda variant: (
        variant[1]["metrics"]["pair"]["f1"], variant[1]["metrics"]["pair"]["precision"],
    ))
    return model, {
        "groups": groups, **selected, "coefficients": coefficients(model),
        "class_weight_trials": [report for _, report in variants],
        "selection_seconds": perf_counter() - selection_started,
    }


def acronym_scores(records, labels):
    gold = {(i, j) for i, record in enumerate(records) for j, tag in enumerate(record["labels"]) if tag == "B-AC"}
    found = {(i, j) for i, sentence in enumerate(labels) for j, tag in enumerate(sentence) if tag == "B-AC"}
    tp = len(gold & found)
    return prf(tp, len(found) - tp, len(gold) - tp)


def tune_detector(records, annotations, choices):
    """Tune a shared cutoff as a development control."""
    trials = []
    for step in range(101):
        threshold = step / 100
        labels, _ = apply_detector(
            annotations["labels"], annotations["existing"], annotations["recovered"], choices, threshold,
        )
        trials.append({"threshold": threshold, **acronym_scores(records, labels)})
    best = max(trials, key=lambda trial: (trial["f1"], trial["precision"], trial["threshold"]))
    return best, trials


def tune_detector_cutoffs(records, annotations, choices, *, hybrid_labels=None):
    """Maximize dev acronym F1 over the applicable cutoff groups."""
    fixed, _ = apply_detector(
        annotations["labels"], annotations["existing"], annotations["recovered"], choices, 1.0,
    )
    fixed_scores = acronym_scores(records, fixed)
    fixed_tp, fixed_fp = fixed_scores["tp"], fixed_scores["fp"]
    gold_count = fixed_tp + fixed_scores["fn"]
    groups = EXPERTS if hybrid_labels is None else ("keep", "add")
    candidates = {group: [] for group in groups}
    original_labels = hybrid_labels if hybrid_labels is not None else [None] * len(records)
    for record, labels, protected, scores, original in zip(
        records, annotations["labels"], fixed, choices, original_labels, strict=True,
    ):
        for index, (expert, confidence) in scores.items():
            if protected[index] != "B-AC" and labels[index] in ("B-O", "B-AC"):
                group = detector_group(expert, original[index] if original is not None else None)
                candidates[group].append((confidence, record["labels"][index] == "B-AC"))

    trials = {}
    for expert, options in candidates.items():
        trials[expert] = []
        for step in range(101):
            cutoff = step / 100
            accepted = [is_gold for confidence, is_gold in options if confidence > cutoff]
            tp = sum(accepted)
            trials[expert].append((tp, len(accepted) - tp, cutoff))

    tp, fp = fixed_tp, fixed_fp
    # At the current F1 ratio, the contribution of each expert can be optimized
    # independently. Iterate until the resulting ratio stops improving.
    while True:
        denominator = gold_count + tp + fp
        selected = {
            expert: max(options, key=lambda row: (
                denominator * row[0] - tp * (row[0] + row[1]), -row[1], row[2],
            ))
            for expert, options in trials.items()
        }
        next_tp = fixed_tp + sum(row[0] for row in selected.values())
        next_fp = fixed_fp + sum(row[1] for row in selected.values())
        if next_tp * denominator == tp * (gold_count + next_tp + next_fp):
            cutoffs = {expert: row[2] for expert, row in selected.items()}
            return {"cutoffs": cutoffs, **prf(next_tp, next_fp, gold_count - next_tp)}
        tp, fp = next_tp, next_fp


def train_detector(train, dev, training, model, supporting_crfs, previous_detector=None):
    from rgcal_detector import fit_revision_gates, score_revision_gates

    started = perf_counter()
    experts = fit_detectors(train, training)
    annotations = annotate(dev, model)
    labels, marginals = model["crf"].predict_with_marginals(dev)
    extra = predict_supporting_crfs(dev, supporting_crfs)
    proposals = detector_candidates(dev, labels, marginals, extra_crfs=extra)
    choices = score_detectors(proposals, experts)
    shared, trials = tune_detector(dev, annotations, choices)
    by_detector = tune_detector_cutoffs(dev, annotations, choices)
    policies = {"detector_cutoffs": by_detector}
    if supporting_crfs:
        gates = fit_revision_gates(train, training)
        revisions = score_revision_gates(proposals, gates, choices)
        policies["revision_cutoffs"] = tune_detector_cutoffs(dev, annotations, revisions, hybrid_labels=labels)
    selected = max(policies, key=lambda name: (policies[name]["f1"], policies[name]["precision"]))
    best = policies[selected]
    marginal_choices = [
        {index: ("hybrid_crf", probabilities["B-AC"]) for index, probabilities in enumerate(sentence)}
        for sentence in marginals
    ]
    marginal_best, _ = tune_detector(dev, annotations, marginal_choices)
    support = Counter(source for batch in training for candidate in batch for source in candidate["sources"])
    report = {
        "training_occurrences": sum(map(len, training)), "expert_training_occurrences": dict(support),
        "selected_policy": selected, "selection_trials": policies, "previous_detector": previous_detector,
        "selected": best, "shared_cutoff": shared, "shared_cutoff_trials": trials,
        "hybrid_crf": acronym_scores(dev, labels),
        "hybrid_marginal_cutoff": marginal_best,
        "before_routing": acronym_scores(dev, annotations["labels"]),
        "fit_and_selection_seconds": perf_counter() - started,
    }
    print(f"Acronym selection: {selected} reached dev F1 {best['f1']:.4f} "
          f"with cutoffs {best['cutoffs']}", flush=True)
    detector = {"experts": experts, "cutoffs": best["cutoffs"], "crfs": supporting_crfs, "policy": selected}
    if selected == "revision_cutoffs":
        detector["gates"] = gates
    return detector, report


def train_rgcal(model_path, report_dir, cache_root, *, interactions=False, base_model=None, ensemble=False,
                train_path=None, dev_path=None):
    started = perf_counter()
    train, dev = training_splits(train_path, dev_path)
    train_hash = training_data_hash(train_path)
    dev_hash = hashlib.sha256(dev_path.read_bytes()).hexdigest() if dev_path is not None else None
    previous_detector = None
    previous_cache = None
    if base_model is not None:
        model = load_model(base_model)
        if (model["training_data_sha256"] != train_hash
                or model.get("development_data_sha256") != dev_hash):
            raise ValueError("the base model must use the same training and development data")
        crf = model["crf"]
        if crf.backend != "crfsuite" or crf.groups != HYBRID_GROUPS or crf.hparams != SAVED_CRF_SETTINGS:
            raise ValueError("the base model must use the bundled hybrid CRF configuration")
        if "detector" in model:
            previous_detector = acronym_scores(dev, annotate(dev, model)["labels"])
            previous_cache = cache_root / model["detector_training_fingerprint"]
        model.pop("detector", None)
    fingerprint = cache_key(train_path, dev_path)
    cache_dir = cache_root / fingerprint
    training, oof, folds = out_of_fold_candidates(train, cache_dir, previous_cache=previous_cache)
    extra_oof, supporting_crfs = {}, {}
    supporting_report = {"experts": {}}
    if ensemble:
        indices = fold_indices(train)
        extra_oof, supporting_crfs, supporting_report = fit_supporting_crfs(
            train, indices, supporting_cache_path(cache_root, indices, train_path), fit_crf=fit_crf, cached=cached,
        )
    detector_training = detector_candidates(train, *oof, extra_crfs=extra_oof)
    supporting_seconds = sum(
        report["oof_fit_seconds"] + report["full_fit_seconds"]
        for report in supporting_report["experts"].values()
    )
    if base_model is not None:
        model["detector"], detector_report = train_detector(
            train, dev, detector_training, model, supporting_crfs, previous_detector,
        )
        detector_report["supporting_crfs"] = supporting_report
        model["supporting_crf_times"] = {
            expert: report["full_fit_seconds"] for expert, report in supporting_report["experts"].items()
        }
        model["detector_training_fingerprint"] = fingerprint
        model["detector_fit_seconds"] = supporting_seconds + detector_report["fit_and_selection_seconds"]
        save_pickle(model, model_path)
        report_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "training_sentences": len(train), "dev_sentences": len(dev), "seed": SEED,
            "training_fingerprint": fingerprint, "linker_training_fingerprint": model["training_fingerprint"],
            "folds": folds, "detector": detector_report,
        }
        (report_dir / "detector-training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {model_path} and {report_dir / 'detector-training.json'}")
        return
    train_y = reference_labels(train, training)
    counts = Counter(train_y)
    if len(counts) != 2:
        raise ValueError("RGCAL needs both positive and negative training candidates")

    print("Fitting or loading the full hybrid CRF…", flush=True)
    crf, crf_fit_seconds = cached(cache_dir / "hybrid.pkl", lambda: fit_crf(train, HYBRID_GROUPS))

    def dev_candidates():
        labels, marginals = crf.predict_with_marginals(dev)
        return labels, candidate_features(dev, labels, marginals)

    dev_labels, dev_batches = cached(cache_dir / "dev-candidates.pkl", dev_candidates)
    configurations = {
        "Full RGCAL": BASE_GROUPS,
        **{f"Without {omitted}": tuple(group for group in BASE_GROUPS if group != omitted)
           for omitted in BASE_GROUPS},
    }
    if interactions:
        configurations["With interactions"] = (*BASE_GROUPS, "interaction")

    experiments = {}
    full_model = None
    for name, groups in configurations.items():
        fitted, experiments[name] = fit_logistic(groups, training, train_y, dev, dev_labels, dev_batches)
        if name == "Full RGCAL":
            full_model = fitted
        print(f"{name}: dev pair F1 {experiments[name]['metrics']['pair']['f1']:.3f}", flush=True)

    model = {
        "crf": crf, "crf_fit_seconds": crf_fit_seconds, "logistic": full_model,
        "training_fingerprint": fingerprint,
        "training_data_sha256": train_hash,
        "training_seconds": (
            sum(fold["fit_seconds"] + fold["features_seconds"] for fold in folds)
            + crf_fit_seconds + experiments["Full RGCAL"]["selection_seconds"]
        ),
        "software_versions": software_versions(),
    }
    if dev_hash is not None:
        model["development_data_sha256"] = dev_hash
    model["detector"], detector_report = train_detector(train, dev, detector_training, model, supporting_crfs)
    detector_report["supporting_crfs"] = supporting_report
    model["supporting_crf_times"] = {
        expert: report["full_fit_seconds"] for expert, report in supporting_report["experts"].items()
    }
    model["detector_training_fingerprint"] = fingerprint
    model["detector_fit_seconds"] = supporting_seconds + detector_report["fit_and_selection_seconds"]
    save_pickle(model, model_path)
    report = {
        "training_sentences": len(train), "dev_sentences": len(dev), "seed": SEED,
        "training_fingerprint": fingerprint, "software_versions": model["software_versions"],
        "training_candidates": {"positive": counts[1], "negative": counts[0]},
        "folds": folds, "final_crf_fit_seconds": crf_fit_seconds,
        "model_training_seconds": model["training_seconds"],
        "detector": detector_report,
        "experiments": experiments, "run_seconds": perf_counter() - started,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_table(
        ("Configuration", "Abbreviation F1", "Long form F1", "Pair F1", "Threshold"),
        ((name, *span_f1_values(result["metrics"]), result["threshold"])
         for name, result in experiments.items()),
        title="RGCAL development ablation", right=range(1, 5),
    ))
    print(f"Training candidates: {counts[1]:,} positive, {counts[0]:,} negative")
    print(f"Saved {model_path} and {report_dir / 'training.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-out", type=Path, default=MODEL_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--train", type=Path, help="explicit training JSONL")
    parser.add_argument("--dev", type=Path, help="explicit development JSONL")
    parser.add_argument("--interactions", action="store_true", help="also measure interactions on dev")
    parser.add_argument("--base-model", type=Path, help="fit only the detector using an existing RGCAL linker")
    parser.add_argument("--ensemble", action="store_true",
                        help="compare detector policies with additional plain and lexicon CRFs")
    args = parser.parse_args()
    if (args.train is None) != (args.dev is None):
        parser.error("--train and --dev must be supplied together")
    if args.base_model and args.interactions:
        parser.error("--interactions requires training the linker")
    train_rgcal(
        args.model_out, args.report_dir, args.cache_dir, interactions=args.interactions,
        base_model=args.base_model, ensemble=args.ensemble, train_path=args.train, dev_path=args.dev,
    )


if __name__ == "__main__":
    main()
