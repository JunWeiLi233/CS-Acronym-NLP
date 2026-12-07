"""Compare RGCAL with the seven baselines and rule-first fallback."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import baseline
import regex_based
import rule_based
from compare_systems import HYBRID_LABEL
from evaluate import SPAN_METRICS, evaluate, score_values
from features import PROPOSAL_GROUPS
from rgcal import (
    MODEL_PATH,
    acronym_annotations,
    annotate,
    describe_link,
    document_pairs,
    evaluate_annotations,
    evaluate_links,
    load_model,
    reference_links,
    rule_first_links,
    sentence_offsets,
)
from terminal_table import format_table
from train_rgcal import (
    CACHE_DIR,
    REPORT_DIR,
    acronym_scores,
    cache_key,
    cached,
    fit_crf,
    gold_document_pairs,
    sdu_splits,
    training_data_hash,
)
from utils import (
    doc_key,
    load_jsonl,
    load_lexicon,
    reject_evaluation_overlap,
    save_jsonl,
    spans_from_labels,
)


def baseline_scores(train, records, model, cache_dir):
    """Run the original seven configurations on the same SDU training protocol."""
    lexicon = load_lexicon()
    rules = {
        "Majority baseline": lambda: [baseline.majority_baseline(r["tokens"]) for r in records],
        "Heuristic baseline": lambda: [
            baseline.rule_detector_baseline(r["tokens"], lexicon) for r in records
        ],
        "Regex": lambda: regex_based.predict(records),
        "S&H + propagation": lambda: rule_based.predict(records),
    }
    results = {}
    hybrid_labels = None
    for name, predict in rules.items():
        started = perf_counter()
        labels = predict()
        results[name] = {"inference_seconds": perf_counter() - started, "training_seconds": 0,
                         "metrics": evaluate(records, labels)}
    configurations = (
        ("CRF", "plain", PROPOSAL_GROUPS),
        (HYBRID_LABEL, "hybrid", model["crf"].groups),
        ("CRF + Kaggle lexicon", "lexicon", (*PROPOSAL_GROUPS, "csit")),
    )
    supporting = model.get("detector", {}).get("crfs", {})
    cache_experts = {"plain": "plain_crf", "lexicon": "lexicon_crf"}
    for name, cache_name, groups in configurations:
        if cache_name == "hybrid":
            crf, training_time = model["crf"], model["crf_fit_seconds"]
        elif cache_experts[cache_name] in supporting:
            expert = cache_experts[cache_name]
            crf, training_time = supporting[expert], model["supporting_crf_times"][expert]
        else:
            print(f"Fitting or loading {name}…", flush=True)
            crf, training_time = cached(
                cache_dir / f"{cache_name}.pkl", lambda groups=groups: fit_crf(train, groups),
            )
        started = perf_counter()
        labels = crf.predict(records)
        if cache_name == "hybrid":
            hybrid_labels = labels
        results[name] = {"inference_seconds": perf_counter() - started,
                         "training_seconds": training_time, "metrics": evaluate(records, labels)}
    return results, hybrid_labels


def candidate_recall(records, batches, references):
    pairs = [[candidate["pair"] for candidate in batch] for batch in batches]
    reachable = sum(len(set(sentence_pairs) & gold) for sentence_pairs, gold in zip(pairs, references))
    total = sum(map(len, references))
    document_gold = gold_document_pairs(records)
    candidate_gold = document_pairs(records, pairs) & document_gold
    return {
        "occurrence_links": {"found": reachable, "total": total,
                             "recall": reachable / total if total else 0.0},
        "document_pairs": {"found": len(candidate_gold), "total": len(document_gold),
                           "recall": len(candidate_gold) / len(document_gold) if document_gold else 0.0},
    }


def write_diagnostics(records, batches, scores, existing, recovered, threshold, references, output_dir, split):
    """Export every scored candidate, missed gold links, and counts for review."""
    candidates, misses = [], []
    stats = Counter()
    for record, batch, sentence_scores, retained, added, gold in zip(
        records, batches, scores, existing, recovered, references, strict=True,
    ):
        retained, added = set(retained), set(added)
        selected = retained | added
        text, offsets = sentence_offsets(record)
        tokens = record["tokens"]
        context = {"sentence_id": record["id"], "document_id": doc_key(record), "sentence": text}
        acronym_spans, long_spans = map(set, spans_from_labels(record["labels"]))
        undefined = acronym_spans - {pair[0] for pair in gold}
        stats["reference_acronyms_without_same_sentence_definition"] += len(undefined)
        stats["reference_undefined_acronyms_linked"] += sum(pair[0] in undefined for pair in selected)
        stats["acronyms_with_multiple_candidates"] += sum(
            count > 1 for count in Counter(candidate["pair"][0] for candidate in batch).values()
        )

        candidates_by_pair = {}
        for candidate, score in zip(batch, sentence_scores, strict=True):
            pair, sources, features = candidate["pair"], candidate["sources"], candidate["features"]
            if pair in retained:
                decision = "retained"
            elif pair in added:
                decision = "accepted"
            else:
                decision = "below_threshold" if score <= threshold else "span_conflict"
            is_gold = pair in gold
            analysis = []
            if features["character_alignment"] < 1:
                analysis.append("partial_character_alignment")
            if bool({"regex", "schwartz_hearst"}.intersection(sources)) != ("crf" in sources):
                analysis.append("rule_crf_disagreement")
            if pair[0] in undefined:
                analysis.append("reference_undefined_acronym")
            if not is_gold and pair[0] in acronym_spans and pair[1] in long_spans:
                analysis.append("unlinked_reference_spans")
            if any(ac == pair[0] and start <= pair[1][0] and pair[1][1] <= end
                   and pair[1] != (start, end) for ac, (start, end) in gold):
                analysis.append("truncated_definition")
            for label in analysis:
                stats[f"candidates_{label}"] += 1
                if decision == "accepted" and not is_gold:
                    stats[f"accepted_false_positives_{label}"] += 1
            if pair in selected:
                outcome = "correct" if is_gold else "incorrect"
                stats[f"{decision}_{outcome}_occurrences"] += 1
            row = {
                **context, **describe_link(tokens, offsets, pair), "reference_label": int(is_gold),
                "features": features, "probability": score, "supporting_extractors": sources,
                "decision": decision, "analysis": analysis,
            }
            candidates_by_pair[pair] = row
            candidates.append(row)

        for pair in sorted(gold.difference(selected)):
            row = candidates_by_pair.get(pair)
            stage = "classification" if row is not None else "candidate_generation"
            stats[f"missed_{stage}"] += 1
            misses.append({
                **context, **describe_link(tokens, offsets, pair), "reference_label": 1, "stage": stage,
                "decision": row["decision"] if row is not None else "candidate_missing",
                "probability": row["probability"] if row is not None else None,
            })
    save_jsonl(candidates, output_dir / f"{split}-candidates.jsonl")
    save_jsonl(misses, output_dir / f"{split}-missed-links.jsonl")
    return dict(stats)


def compare(model_path, output_dir, cache_root, test=None):
    train, dev = sdu_splits()
    records = dev if test is None else load_jsonl(test)
    split = "dev" if test is None else f"test-{test.stem}"
    if test is not None:
        reject_evaluation_overlap(train + dev, records, "SDU train/dev")
    if not records:
        raise ValueError("the evaluation set is empty")
    model = load_model(model_path)
    fingerprint = cache_key()
    if model["training_data_sha256"] != training_data_hash():
        raise ValueError("RGCAL model and current SDU data differ. Run src/train_rgcal.py first.")
    results, hybrid_labels = baseline_scores(train, records, model, cache_root / fingerprint)

    started = perf_counter()
    fallback = rule_first_links(records, hybrid_labels)
    results["Rule-first CRF fallback"] = {
        "inference_seconds": results[HYBRID_LABEL]["inference_seconds"] + perf_counter() - started,
        "training_seconds": model["crf_fit_seconds"],
        "metrics": evaluate_links(records, hybrid_labels, fallback),
    }

    started = perf_counter()
    annotation = annotate(records, model)
    batches, scores = annotation["candidates"], annotation["scores"]
    threshold = model["logistic"]["threshold"]
    existing, recovered = annotation["existing"], annotation["recovered"]
    original_existing = annotation["original_existing"]
    original_recovered = annotation["original_recovered"]
    inference_seconds = perf_counter() - started
    added_pairs = document_pairs(records, original_recovered) - document_pairs(records, original_existing)
    correct_additions = len(added_pairs & gold_document_pairs(records))
    results["RGCAL"] = {
        "inference_seconds": inference_seconds, "threshold": threshold,
        "training_seconds": (model["training_seconds"] + model.get("detector_fit_seconds", 0.0)
                             + model.get("boundary_fit_seconds", 0.0)),
        "metrics": evaluate_annotations(
            records, annotation["labels"],
            [[*retained, *new] for retained, new in zip(existing, recovered, strict=True)],
        ),
        "retained_hybrid_links": sum(map(len, existing)),
        "added_occurrence_links": sum(map(len, recovered)),
        "added_document_pairs": {"tp": correct_additions, "fp": len(added_pairs) - correct_additions},
    }
    if "boundary" in model:
        results["RGCAL"]["boundary_correction"] = {
            "threshold": model["boundary"]["threshold"],
            "edited_links": sum(map(len, annotation["boundary_changes"])),
        }
    if annotation["sources"] is not None:
        rows = list(acronym_annotations(records, annotation))
        save_jsonl(rows, output_dir / f"{split}-acronym-annotations.jsonl")
        results["RGCAL"]["acronym_detection"] = {
            "cutoffs": model["detector"].get("cutoffs"),
            "policy": model["detector"].get("policy", "detector_cutoffs"),
            "supporting_crfs": sorted(model["detector"].get("crfs", {})),
            "before_routing": acronym_scores(records, annotation["legacy_labels"]),
            "source_counts": dict(Counter(row["source"] for row in rows)),
            "training_fingerprint": model["detector_training_fingerprint"],
        }

    references = [reference_links(record) for record in records]
    errors = write_diagnostics(
        records, batches, scores, original_existing, original_recovered, threshold, references, output_dir, split,
    )
    report = {
        "split": split, "evaluation_sentences": len(records), "training_sentences": len(train),
        "explicit_pair_sentences": sum("pairs" in record for record in records),
        "model": str(model_path), "training_fingerprint": model["training_fingerprint"],
        "candidate_recall": candidate_recall(records, batches, references),
        "systems": results, "diagnostics": errors,
    }
    path = output_dir / f"{split}-comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n" + format_table(
        ("System", *(name for _, name in SPAN_METRICS), "Inference (s)"),
        ((name, *("/".join(score_values(system["metrics"][key])) for key, _ in SPAN_METRICS),
          f"{system['inference_seconds']:.3f}") for name, system in results.items()),
        title="System comparison (precision / recall / F1)", right=range(1, 5),
    ))
    print(f"Saved comparison and candidate diagnostics in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--test", type=Path, help="separate test JSONL; defaults to SDU development")
    args = parser.parse_args()
    try:
        compare(args.model, args.output_dir, args.cache_dir, args.test)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
