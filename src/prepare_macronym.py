"""Prepare the public English MACRONYM splits for the CRFs."""

from prepare_data import convert_record, load_records, tokenize
from utils import DATA_DIR, ROOT, save_jsonl

RAW = ROOT / "data" / "raw" / "macronym"
SUBSETS = ("english/legal", "english/scientific")


def main():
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


if __name__ == "__main__":
    main()
