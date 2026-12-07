"""Compare abbreviation and definition extraction systems on a shared split."""

import argparse
import hashlib
import json
import sys
from itertools import count
from pathlib import Path
from pickle import UnpicklingError

import baseline
import regex_based
import rule_based
from crf_model import CRFModel, crfsuite_available
from evaluate import METRICS_BY_PROTOCOL, evaluate, score_values
from features import ALL_GROUPS, PROPOSAL_GROUPS
from pos import get_pos_tags
from rgcal import MODEL_PATH as RGCAL_PATH
from rgcal import annotate, link_strings
from rgcal import load_model as load_rgcal
from terminal_table import choose_dataset, format_table
from train_crf import DEFAULT_CRF_ARGS, add_crf_args, train_and_eval
from utils import (
    DATA_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    SAVED_CRF_FILENAMES,
    default_data_path,
    doc_key,
    load_jsonl,
    load_lexicon,
    reject_evaluation_overlap,
    split_records,
)

HYBRID_NAME = "CRF + Schwartz–Hearst features"
HYBRID_LABEL = "CRF + S&H features"
HYBRID_GROUPS = (*PROPOSAL_GROUPS, "rules")
SAVED_CRF_PATHS = {
    "CRF": MODEL_DIR / SAVED_CRF_FILENAMES["plain"],
    HYBRID_LABEL: MODEL_DIR / SAVED_CRF_FILENAMES["schwartz_hearst"],
    "CRF + Kaggle lexicon": MODEL_DIR / SAVED_CRF_FILENAMES["kaggle_lexicon"],
}
# Training data and settings used for the three saved CRFs.
SAVED_CRF_TRAINING_HASH = "44b73f14f0f780a2b2a1b0c7041325dc89185b3a76f994c3f42ef197ec900cd3"
SAVED_CRF_SETTINGS = {"c1": 0.2, "c2": 0.1, "max_iterations": 150}


def feature_groups(value):
    groups = tuple(group.strip() for group in value.split(","))
    if len(set(groups)) != len(groups) or set(groups) - set(ALL_GROUPS):
        raise argparse.ArgumentTypeError(f"expected unique comma-separated names from {ALL_GROUPS}")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Run without arguments to open the dataset menu.")
    parser.add_argument("--data", type=Path, default=default_data_path(),
                        help="training/development JSONL (defaults to the processed SDU data)")
    parser.add_argument("--extra-train", type=Path, action="append", default=[],
                        help="JSONL to append only to training after splitting (repeatable)")
    parser.add_argument("--test", type=Path,
                        help="held-out JSONL to score (loads saved CRFs for the bundled test when compatible)")
    parser.add_argument("--crf-groups", type=feature_groups, default=PROPOSAL_GROUPS,
                        help="comma-separated feature groups shared by the plain and lexicon CRFs")
    parser.add_argument("--hybrid-groups", type=feature_groups, default=HYBRID_GROUPS,
                        help="comma-separated feature groups for the hybrid CRF (must include rules)")
    parser.add_argument("--with-csit", action="store_true",
                        help="also compare a Schwartz–Hearst CRF with the Kaggle acronym lexicon")
    parser.add_argument("--with-rgcal", type=Path, nargs="?", const=RGCAL_PATH, action="append",
                        default=[], metavar="CHECKPOINT",
                        help="also score saved RGCAL (repeat for the boundary checkpoint)")
    parser.add_argument("--protocol", choices=METRICS_BY_PROTOCOL, default="bio",
                        help="gold label format for a prepared test dataset")
    metric_selection = parser.add_mutually_exclusive_group()
    metric_selection.add_argument("--pairs-only", action="store_true",
                                  help="report only definition-pair metrics")
    metric_selection.add_argument("--spans-only", action="store_true",
                                  help="report only abbreviation and long-form span metrics")
    parser.add_argument("--output", type=Path, help="write metrics and aligned predictions as JSON")
    add_crf_args(parser)
    parser.set_defaults(**dict.fromkeys(DEFAULT_CRF_ARGS))

    if not sys.argv[1:]:
        try:
            run_menu(parser)
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
        return

    args = parser.parse_args()
    try:
        run_comparison(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


def run_menu(parser):
    actions = {
        "1": "Compare on the bundled SDU development split",
        "2": "Split your dataset into training and development sets",
        "3": "Test on your dataset with bundled SDU training data",
        "4": "Choose separate training and test datasets",
        "0": "Exit",
    }
    menu = format_table(("Option", "Action"), actions.items(), title="NLP System Comparison", right=(0,))
    while True:
        print("\n" + menu)
        action = input("\nChoose an action: ").strip()
        if action == "0":
            return
        if action not in actions:
            print("Invalid action.")
            continue

        args = parser.parse_args([])
        if action in ("1", "3") and RGCAL_PATH.is_file():
            args.with_rgcal = [RGCAL_PATH]
        if action in ("2", "4"):
            args.data = choose_dataset(DATA_DIR, (".jsonl",), title="Select a training dataset")
            if args.data is None:
                continue
        if action in ("3", "4"):
            args.test = choose_dataset(DATA_DIR, (".jsonl",), title="Select a test dataset")
            if args.test is None:
                continue

        try:
            run_comparison(args, sdu_test_menu=action == "3")
        except (ValueError, OSError) as error:
            print(f"\nError: {error}")
        input("\nPress Enter to continue...")


def load_saved_crfs(args, configurations, *, reuse_saved_for_custom_test=False):
    """Load the matched set of three CRFs for a test with compatible training settings."""
    if (args.test is None
            or (not reuse_saved_for_custom_test and args.test.resolve() != (DATA_DIR / "held-out-cs.jsonl").resolve())
            or args.data.resolve() != (DATA_DIR / "SDU-train-data.partial.jsonl").resolve()
            or args.extra_train or len(configurations) != len(SAVED_CRF_PATHS)):
        return {}

    if (args.backend not in (None, "auto", "crfsuite")
            or args.c1 not in (None, SAVED_CRF_SETTINGS["c1"])
            or args.c2 not in (None, SAVED_CRF_SETTINGS["c2"])
            or args.max_iter not in (None, SAVED_CRF_SETTINGS["max_iterations"])):
        return {}

    training_bytes = args.data.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(training_bytes).hexdigest() != SAVED_CRF_TRAINING_HASH:
        print("The SDU training file has changed. Training the CRFs for this comparison.")
        return {}

    models = {}
    try:
        if not crfsuite_available():
            raise ValueError("CRFsuite is unavailable")
        for name, _, groups in configurations:
            model = CRFModel.load(SAVED_CRF_PATHS[name])
            if (not isinstance(model, CRFModel) or model.backend != "crfsuite"
                    or model.hparams != SAVED_CRF_SETTINGS or not model.use_pos
                    or model.propagation is not None):
                raise ValueError(f"{SAVED_CRF_PATHS[name].name} does not match the saved configuration")
            if model.groups != groups:
                return {}
            models[name] = model
        if get_pos_tags([], use_cache=False) is None:
            raise ValueError("the spaCy English model is unavailable")
    except (OSError, ValueError, EOFError, UnpicklingError, ImportError, AttributeError) as error:
        print(f"Can't use the saved CRFs ({error}). Training the CRFs for this comparison.")
        return {}
    return models


def save_test_report(test_path, contents):
    """Save a menu report to a new file without overwriting an earlier run."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for run_number in count(1):
        suffix = "" if run_number == 1 else f"-{run_number}"
        path = RESULTS_DIR / f"{test_path.stem}-comparison{suffix}.json"
        try:
            output = path.open("x", encoding="utf-8")
        except FileExistsError:
            continue
        try:
            with output:
                output.write(contents)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path


def load_comparison_rgcal(path, evaluation, *, held_out):
    """Load frozen RGCAL and check overlap with its training and tuning data."""
    from train_rgcal import sdu_splits, training_data_hash

    model = load_rgcal(path)
    if not isinstance(model, dict) or model.get("training_data_sha256") != training_data_hash():
        raise ValueError("RGCAL checkpoint and bundled SDU data differ. Retrain RGCAL with the bundled data.")
    train, dev = sdu_splits()
    if held_out:
        reject_evaluation_overlap(train + dev, evaluation, "RGCAL SDU train/dev")
    else:
        reject_evaluation_overlap(train, evaluation, "RGCAL SDU train")
    return model, len(train)


def evaluation_batches(records, size=500):
    """Bound inference batches while keeping each contiguous document together."""
    start = 0
    for end in range(size, len(records)):
        if end - start >= size and doc_key(records[end - 1]) != doc_key(records[end]):
            yield records[start:end]
            start = end
    yield records[start:]


def run_comparison(args, *, sdu_test_menu=False):
    if "rules" in args.crf_groups or "rules" not in args.hybrid_groups:
        raise ValueError("the rules feature group must appear only in --hybrid-groups")
    if args.test and args.test.resolve() == args.data.resolve():
        raise ValueError("training and test data must be separate files")
    external = args.protocol != "bio"
    if external and args.test is None:
        raise ValueError("--protocol requires a prepared --test file")
    metrics = METRICS_BY_PROTOCOL[args.protocol]
    if args.pairs_only:
        metrics = tuple((key, title) for key, title in metrics if key == "pair")
    elif args.spans_only:
        metrics = tuple((key, title) for key, title in metrics if key != "pair")
    if not metrics:
        raise ValueError("The selected protocol has no requested metrics")
    if args.output:
        input_paths = (args.data, args.test, *args.extra_train, *SAVED_CRF_PATHS.values(), *args.with_rgcal)
        output_path = args.output.resolve()
        if any(output_path == path.resolve()
               or (output_path.exists() and path.exists() and output_path.samefile(path))
               for path in input_paths if path is not None):
            raise ValueError("--output must be separate from dataset inputs and saved models")
    data = load_jsonl(args.data)
    if args.test:
        train, evaluation = data, load_jsonl(args.test)
        split_name = f"test ({args.test})"
    else:
        train, evaluation = split_records(data)
        split_name = "Dev"

    if args.test:
        reject_evaluation_overlap(train, evaluation, args.data)
    for path in args.extra_train:
        extra = load_jsonl(path)
        reject_evaluation_overlap(extra, evaluation, path)
        train.extend(extra)
        print(f"Added {len(extra):,} training sentences from {path}")

    if not train or not evaluation:
        raise ValueError("training and evaluation must each contain at least one sentence")

    rgcal_models = {}
    for rgcal_path in args.with_rgcal:
        rgcal_model, rgcal_train_size = load_comparison_rgcal(
            rgcal_path, evaluation, held_out=args.test is not None,
        )
        name = "RGCAL"
        if len(args.with_rgcal) > 1 and "boundary" in rgcal_model:
            name = "RGCAL + boundary correction"
        if name in rgcal_models:
            raise ValueError(f"Duplicate RGCAL variant: {rgcal_path}")
        rgcal_models[name] = rgcal_path, rgcal_model, rgcal_train_size

    print(format_table(
        ("Dataset", "Sentences"), [("Train", f"{len(train):,}"), (split_name, f"{len(evaluation):,}")],
        title="Comparison datasets", right=(1,), wrap=0,
    ), flush=True)
    lexicon = load_lexicon()
    predictions = {
        "Majority baseline": [baseline.majority_baseline(r["tokens"]) for r in evaluation],
        "Heuristic baseline": [baseline.rule_detector_baseline(r["tokens"], lexicon)
                               for r in evaluation],
        "Regex": regex_based.predict(evaluation),
        "S&H + propagation": rule_based.predict(evaluation),
    }
    systems = {
        name: evaluate(evaluation, labels, protocol=args.protocol)
        for name, labels in predictions.items()
    }

    crf_groups = tuple(group for group in args.crf_groups if group != "csit")
    hybrid_groups = tuple(group for group in args.hybrid_groups if group != "csit")
    configurations = [
        ("CRF", "CRF", crf_groups),
        (HYBRID_LABEL, HYBRID_NAME, hybrid_groups),
        ("CRF + Kaggle lexicon", "CRF + Kaggle lexicon", (*crf_groups, "csit")),
    ]
    if args.with_csit or "csit" in args.hybrid_groups:
        configurations.append(
            ("CRF + S&H + Kaggle lexicon", f"{HYBRID_NAME} + Kaggle lexicon", (*hybrid_groups, "csit")),
        )

    print()
    saved_models = load_saved_crfs(args, configurations, reuse_saved_for_custom_test=sdu_test_menu or external)
    if external and not saved_models:
        raise ValueError("External benchmarks require the three compatible saved CRF checkpoints")
    options = {name: value for name, value in vars(args).items() if name in DEFAULT_CRF_ARGS and value is not None}
    training_args = argparse.Namespace(**(DEFAULT_CRF_ARGS | options))
    propagation = "all" if args.protocol == "document-pairs" else None
    batches = list(evaluation_batches(evaluation)) if external else [evaluation]
    models = {}
    for name, log_name, groups in configurations:
        if saved_models:
            print(f"Using saved {log_name} ({SAVED_CRF_PATHS[name].name})…", flush=True)
            model = saved_models[name]
            labels = [tags for batch in batches for tags in model.predict(batch, propagation=propagation)]
            scores = evaluate(evaluation, labels, protocol=args.protocol)
        else:
            print(f"Training {log_name}…", flush=True)
            model, labels, scores = train_and_eval(train, evaluation, groups, training_args)
        models[name], predictions[name], systems[name] = model, labels, scores

    model_settings = {
        name: {"groups": model.groups, "backend": model.backend, "use_pos": model.use_pos, **model.hparams}
        for name, model in models.items()
    }
    if external and rgcal_models:
        rgcal_path, rgcal_model, rgcal_train_size = next(iter(rgcal_models.values()))
        name = "RGCAL’s embedded hybrid CRF"
        labels = [tags for batch in batches for tags in rgcal_model["crf"].predict(batch, propagation=propagation)]
        predictions[name] = labels
        systems[name] = evaluate(evaluation, labels, protocol=args.protocol)
        model_settings[name] = {"checkpoint": str(rgcal_path), "training_sentences": rgcal_train_size}

    rgcal_pairs = {}
    for name, (rgcal_path, rgcal_model, rgcal_train_size) in rgcal_models.items():
        print(f"Using saved RGCAL ({rgcal_path}, {rgcal_train_size:,} SDU training sentences)…", flush=True)
        labels, pairs = [], []
        for batch in batches:
            annotation = annotate(batch, rgcal_model, propagation=propagation)
            links = [retained + recovered
                     for retained, recovered in zip(annotation["existing"], annotation["recovered"], strict=True)]
            labels.extend(annotation["labels"])
            if args.protocol == "document-pairs":
                for record, sentence_links in zip(batch, links, strict=True):
                    tokens = record["tokens"]
                    pairs.append({(" ".join(tokens[slice(*short)]), " ".join(tokens[slice(*long)]))
                                  for short, long in sentence_links})
            else:
                pairs.extend(link_strings(batch, links))
        rgcal_pairs[name] = pairs
        predictions[name] = labels
        systems[name] = evaluate(evaluation, labels, predicted_pairs=pairs, protocol=args.protocol)
        model_settings[name] = {
            "checkpoint": str(rgcal_path),
            "training_sentences": rgcal_train_size,
            "boundary_correction": "boundary" in rgcal_model,
        }

    rows = []
    for name, scores in systems.items():
        cells = ["/".join(score_values(scores[key])) for key, _ in metrics]
        rows.append((name, *cells))
    print("\n" + format_table(
        ("System", *(label for _, label in metrics)), rows,
        title="System comparison (precision / recall / F1)", right=range(1, len(metrics) + 1), wrap=0,
    ))
    print("S&H refers to Schwartz–Hearst.")
    if any(key == "pair" for key, _ in metrics):
        print("Pair scores use explicit gold links when available. Baseline links are inferred from their labels.")
        if rgcal_pairs:
            print("RGCAL is scored on its selected links.")

    if args.output or sdu_test_menu:
        report = {
            "training_sentences": len(train),
            "evaluation_sentences": len(evaluation),
            "explicit_pair_sentences": sum("pairs" in record for record in evaluation),
            "models": model_settings,
            "scores": (
                {name: {key: scores[key] for key, _ in metrics} for name, scores in systems.items()}
                if args.pairs_only or args.spans_only else systems
            ),
            "predictions": [
                {"id": record["id"],
                 "labels": {name: labels[index] for name, labels in predictions.items()}}
                for index, record in enumerate(evaluation)
            ],
        }
        if external:
            report["protocol"] = args.protocol
        if rgcal_pairs:
            for index, row in enumerate(report["predictions"]):
                row["pairs"] = {name: sorted(pairs[index]) for name, pairs in rgcal_pairs.items()}
        contents = json.dumps(report, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(contents, encoding="utf-8")
        else:
            path = save_test_report(args.test, contents)
            print(f"\nSaved scores and predictions to {path}")


if __name__ == "__main__":
    main()
