"""Project AcX document annotations onto the project's sentence-level BIO labels."""

import argparse
import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from predict import to_records
from prepare_data import tokenize
from utils import (
    labels_from_spans,
    pair_string,
    reject_evaluation_overlap,
    save_jsonl,
    split_records,
)


def normalize(text):
    return unicodedata.normalize("NFKC", text)


def annotation_pairs(value):
    return [line.split(";", 1) for line in value.splitlines() if line.strip()]


def label_article(text, annotation):
    """Match acronym spellings and inline expansions to exact token windows."""
    document = f"acx:{annotation['WikiID']}"
    inline = annotation_pairs(annotation["In"])
    acronyms = sorted({short for short, _ in inline + annotation_pairs(annotation["Out"])})
    short_tokens = {
        tokens[0]["text"]
        for short in acronyms
        for tokens in [tokenize(normalize(short))]
        if len(tokens) == 1
    }
    expansions = defaultdict(set)
    for short, long_form in inline:
        tokens = tuple(token["text"].casefold() for token in tokenize(normalize(long_form)))
        if tokens:
            expansions[tokens].add(normalize(short))

    by_first_token = defaultdict(list)
    for tokens, short_forms in sorted(expansions.items(), key=lambda item: (-len(item[0]), item[0])):
        by_first_token[tokens[0]].append((tokens, short_forms))

    records = []
    for paragraph in re.split(r"\n[ \t]*\n", text):
        for record in to_records(paragraph, doc_id=document):
            record["id"] = f"{document}-{len(records)}"
            tokens = record["tokens"]
            spellings = [normalize(token) for token in tokens]
            folded = [token.casefold() for token in spellings]
            short_spans = [(index, index + 1) for index, token in enumerate(spellings) if token in short_tokens]
            occupied = {start for start, _ in short_spans}
            long_spans = []
            links = set()
            for start, token in enumerate(folded):
                for expansion, short_forms in by_first_token.get(token, ()):
                    end = start + len(expansion)
                    if expansion != tuple(folded[start:end]) or occupied.intersection(range(start, end)):
                        continue
                    span = start, end
                    long_spans.append(span)
                    occupied.update(range(start, end))
                    for short_span in short_spans:
                        if spellings[short_span[0]] in short_forms:
                            links.add(pair_string(tokens, (short_span, span)))
                    break
            record["labels"] = labels_from_spans(len(tokens), short_spans, long_spans)
            record["pairs"] = sorted(links)
            records.append(record)
    if not records:
        raise ValueError(f"No sentences found for {document}")
    records[0]["acronym_types"] = acronyms
    records[0]["acx_inline_pairs"] = inline
    return records


def sentence_key(record):
    return tuple(token.casefold() for token in record["tokens"])


def read_article(documents, row):
    # The upstream filenames use Wikipedia titles. Also accept copies named by ID.
    title = row["Title"].replace(" ", "_").replace("/", "\\")
    path = documents / f"{title}.txt"
    if not path.is_file():
        if not row["WikiID"].isdecimal():
            raise ValueError("AcX Wikipedia IDs must be numeric")
        path = documents / f"{row['WikiID']}.txt"
    return path.read_text(encoding="utf-8-sig")


def prepare(annotations, documents, output):
    with annotations.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if len({row["WikiID"] for row in rows}) != len(rows):
        raise ValueError("AcX Wikipedia IDs must be unique")
    records = [
        record
        for row in rows
        for record in label_article(read_article(documents, row), row)
    ]
    train, dev = split_records(records)
    dev_sentences = {sentence_key(record) for record in dev}
    filtered = [record for record in train if sentence_key(record) not in dev_sentences]
    reject_evaluation_overlap(filtered, dev, "AcX training")
    for name, split in (("train", filtered), ("dev", dev)):
        save_jsonl(split, output / f"{name}.jsonl")
        print(f"{name}: {len({row['doc_id'] for row in split})} articles, {len(split)} sentences")
    print(f"Removed {len(train) - len(filtered)} training sentences duplicated in development")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.annotations, args.documents, args.output_dir)


if __name__ == "__main__":
    main()
