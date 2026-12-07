"""Cached plain and lexicon CRF evidence for RGCAL detector selection."""

from pathlib import Path

from features import PROPOSAL_GROUPS
from utils import reject_evaluation_overlap

EXPERT_GROUPS = {
    "plain_crf": PROPOSAL_GROUPS,
    "lexicon_crf": (*PROPOSAL_GROUPS, "csit"),
}
_CACHE_NAMES = {
    "plain_crf": "plain",
    "lexicon_crf": "lexicon",
}


def _fit_result(value):
    """Accept the ``(model, seconds)`` cache format used by train_rgcal."""
    if isinstance(value, tuple) and len(value) == 2:
        return value
    return value, None


def _validate_folds(folds, record_count):
    """Require each training record to serve as validation evidence once."""
    seen = set()
    for number, indices in enumerate(folds, start=1):
        if not indices:
            raise ValueError(f"fold {number} has no held-out records")
        for index in indices:
            if not isinstance(index, int) or not 0 <= index < record_count:
                raise ValueError(f"fold {number} has invalid record index {index!r}")
            if index in seen:
                raise ValueError(f"record {index} appears in more than one fold")
            seen.add(index)
    if seen != set(range(record_count)):
        missing = sorted(set(range(record_count)) - seen)
        raise ValueError(f"folds do not cover every training record (missing {missing})")


def _fold_predictions(train, indices, number, expert, groups, path, fit_crf, cached):
    """Train one expert outside a fold and cache only its validation output."""
    held_out = set(indices)
    fitting = [record for index, record in enumerate(train) if index not in held_out]
    validation = [train[index] for index in indices]
    reject_evaluation_overlap(fitting, validation, f"{expert} fold {number} training")

    def build():
        model, fit_seconds = _fit_result(fit_crf(fitting, groups))
        labels, marginals = model.predict_with_marginals(validation)
        return {
            "ids": [record["id"] for record in validation],
            "labels": labels,
            "marginals": marginals,
            "fit_seconds": fit_seconds,
        }

    prediction = cached(path, build)
    expected_ids = [record["id"] for record in validation]
    if prediction["ids"] != expected_ids:
        raise ValueError(f"cached {expert} fold {number} does not match the selected records")
    return prediction


def fit_supporting_crfs(train, folds, cache_dir, *, fit_crf, cached):
    """Fit cached plain/lexicon CRFs and return their out-of-fold evidence.

    ``folds`` contains original row indexes.  Its validation predictions are
    returned in the same order as ``train`` so detector training cannot use
    predictions from a CRF fitted on the evaluated sentence.
    """
    if not train:
        raise ValueError("supporting CRFs need at least one training record")
    _validate_folds(folds, len(train))
    cache_dir = Path(cache_dir)
    proposals = {}
    report = {"fold_count": len(folds), "experts": {}}

    for expert, groups in EXPERT_GROUPS.items():
        labels_by_sentence = [None] * len(train)
        marginals_by_sentence = [None] * len(train)
        fold_reports = []
        for number, indices in enumerate(folds, start=1):
            path = cache_dir / f"{_CACHE_NAMES[expert]}-fold-{number}.pkl"
            was_cached = path.is_file()
            prediction = _fold_predictions(
                train, indices, number, expert, groups, path, fit_crf, cached,
            )
            for index, labels, marginals in zip(
                indices, prediction["labels"], prediction["marginals"], strict=True,
            ):
                labels_by_sentence[index] = labels
                marginals_by_sentence[index] = marginals
            fold_reports.append({
                "fold": number,
                "validation_ids": prediction["ids"],
                "training_sentences": len(train) - len(indices),
                "fit_seconds": prediction.get("fit_seconds"),
                "cached": was_cached,
            })
        proposals[expert] = (labels_by_sentence, marginals_by_sentence)
        report["experts"][expert] = {
            "groups": list(groups),
            "folds": fold_reports,
            "oof_fit_seconds": sum(
                fold["fit_seconds"] or 0 for fold in fold_reports
            ),
        }

    full_models = {}
    for expert, groups in EXPERT_GROUPS.items():
        path = cache_dir / f"{_CACHE_NAMES[expert]}.pkl"
        was_cached = path.is_file()
        model, fit_seconds = _fit_result(cached(path, lambda groups=groups: fit_crf(train, groups)))
        full_models[expert] = model
        report["experts"][expert].update({
            "full_model_cache": str(path),
            "full_model_cached": was_cached,
            "full_fit_seconds": fit_seconds,
            "training_sentences": len(train),
        })
    return proposals, full_models, report


def predict_supporting_crfs(records, models):
    """Return ``expert -> (labels, marginals)`` for annotation-time routing."""
    return {
        expert: model.predict_with_marginals(records)
        for expert, model in models.items()
    }
