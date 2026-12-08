"""Prepare the public English MACRONYM splits for the CRFs."""

import argparse

from prepare_data import convert_record, load_records, tokenize
from utils import DATA_DIR, ROOT, load_jsonl, save_jsonl

RAW = ROOT / "data" / "raw" / "macronym"
SUBSETS = ("english/legal", "english/scientific")


def prepare_scientific():
    sdu = load_records(ROOT / "data" / "raw" / "SDU-train-data.json")
    macronym = load_records(RAW / "english/scientific/train.json")
    if sdu != macronym:
        raise ValueError("SDU and MACRONYM scientific training sources differ")

    records = load_jsonl(DATA_DIR / "SDU-train-data.partial.jsonl")
    unique = {}
    for record in records:
        sentence = tuple(token.casefold() for token in record["tokens"])
        first = unique.setdefault(sentence, record)
        if first["labels"] != record["labels"]:
            raise ValueError(f"Conflicting labels for duplicate records {first['id']} and {record['id']}")

    output = DATA_DIR / "sdu-macronym-scientific-train.jsonl"
    save_jsonl(unique.values(), output)
    print(f"{output.name}: {len(unique):,} records, {len(records) - len(unique):,} duplicates removed")


def prepare_english():
    sources = {
        (subset, split): load_records(RAW / subset / f"{split}.json")
        for subset in SUBSETS
        for split in ("train", "dev", "test")
    }
    evaluation_sentences = {
        tuple(token["text"].casefold() for token in tokenize(record["text"]))
        for (subset, split), records in sources.items()
        if split in ("dev", "test")
        for record in records
    }

    for split in ("train", "dev"):
        converted = []
        rejected = []
        for subset in SUBSETS:
            for index, record in enumerate(sources[subset, split]):
                record_id = f"macronym/{subset}/{split}/{record['ID']}"
                try:
                    if "acronyms" not in record or "long-forms" not in record:
                        raise ValueError("Missing span annotations")
                    row = convert_record({**record, "id": record_id}, index)
                    if not row["tokens"]:
                        raise ValueError("Sentence has no tokens")
                    sentence = tuple(token.casefold() for token in row["tokens"])
                    if split == "train" and sentence in evaluation_sentences:
                        raise ValueError("Sentence also appears in development or test")
                    converted.append(row)
                except ValueError as error:
                    rejected.append({"id": record_id, "error": str(error)})

        output = DATA_DIR / f"macronym-{split}.jsonl"
        save_jsonl(converted, output)
        save_jsonl(rejected, output.with_suffix(".errors.jsonl"))
        print(f"{output.name}: {len(converted):,} converted, {len(rejected):,} excluded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scientific-only", action="store_true",
                        help="write one deduplicated SDU and MACRONYM scientific training pool")
    args = parser.parse_args()
    if args.scientific_only:
        prepare_scientific()
    else:
        prepare_english()


if __name__ == "__main__":
    main()
