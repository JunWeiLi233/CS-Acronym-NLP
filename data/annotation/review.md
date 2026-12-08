# Tester guide

## Answer key

The answer key covers 1,080 sentences from 150 published abstracts. We
reconciled Oscar Lin’s highlights with the earlier manually reviewed Codex
labels for the original 172 sentences. Codex directly annotated the remaining
908 sentences across two expansions without seeing project system predictions.
Those labels await human review.
The [raw annotations](../raw/held-out-cs.json) store the character spans.
The [prepared JSONL](../processed/held-out-cs.jsonl) is the input for scoring.
The [label sheet](held-out-cs-labels.csv) shows the source and labels for every
sentence. Empty label cells indicate an empty list of annotations.
The [annotated PDF](../../output/pdf/held-out-cs-labels.pdf) shows the labels
in each complete abstract.

Mark complete abbreviation tokens, including plural endings. The key excludes
model version identifiers and abbreviations embedded in hyphenated compounds.
Mark a whole hyphenated short form when the authors explicitly define it and
it fits in one token, as in `QC-NLI`.
Link a definition when both spans occur in the same sentence. For example,
FinGEAR is marked as an abbreviation, and its cross-sentence definition is
outside the pair evaluation. When the author states an unusual definition
explicitly, keep the phrase as printed.

## Run the test

From the repository root, install the dependencies and the spaCy English model
once, then open the comparison menu.

```bash
python3 -m pip install -r requirements.txt spacy
python3 -m spacy download en_core_web_sm
python3 src/compare_systems.py
```

1. Choose **3. Test on your dataset with bundled SDU training data**.
2. Select `held-out-cs.jsonl` by its menu number.
3. Open the JSON file printed at the end for scores and predictions from all seven systems.

Option **3** loads the three trained CRFs included in `models/`.

If you edit the raw annotations, run `python3 src/prepare_data.py`, choose
**Prepare dataset**, and select `held-out-cs.json` before scoring again.
