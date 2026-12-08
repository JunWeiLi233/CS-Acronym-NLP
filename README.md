# Abbreviation and Definition Extraction

Extracts pairs such as `NLP` → `natural language processing` from scientific
text. This NYU Fall 2026 NLP course project compares RGCAL with seven baselines.

## Quick start

Install the dependencies and the English spaCy model from the repository root.

```bash
python3 -m pip install -r requirements.txt spacy
python3 -m spacy download en_core_web_sm
```

To reproduce the [final held-out results](#final-held-out-results), open the
comparison menu and select **option 3**, then **`held-out-cs.jsonl`**.

```bash
python3 src/compare_systems.py
```

| Menu option | What it does |
| --- | --- |
| **1. Bundled SDU development split** | Trains the three CRFs on 2,956 sentences and scores all seven systems on 740 development sentences. |
| **2. Split your dataset** | Splits your processed data, trains on one split, and scores on the other. Sentences with the same `doc_id` stay together. |
| **3. Test with bundled SDU training data** | Uses the three saved CRFs to score all seven systems on the held-out CS dataset or your own labeled JSONL. |
| **4. Choose training and test datasets** | Fits on the selected training file and scores on the separate test file. |

Option 3 writes scores and predictions to `results/<dataset>-comparison.json`.
Repeat runs get numbered filenames. Options 1 and 3 also score RGCAL when its
saved checkpoint is available.

Run `python3 src/predict.py` to select a saved CRF, or pass `--model rules`
to run the rule-based predictor directly.

```bash
python3 src/predict.py --model rules --text "Natural language processing (NLP) is useful."
```

Use `--file document.txt` to read a text file or `--show-labels` to see token labels.

## RGCAL

Rule-Guided Confidence-Aware Linking (RGCAL) keeps the hybrid CRF’s links and
uses a classifier to score possible definitions for unlinked acronyms. At
other token positions, RGCAL selects among the hybrid CRF, Regex,
Schwartz–Hearst, and a capitalization heuristic. A prediction must exceed
the selected detector’s cutoff.

The default checkpoint, `models/rgcal.pkl`, can extend a linked definition
while preserving its acronym span.

![Figure 1. RGCAL architecture showing detector evidence, definition linking, acronym detection, and boundary correction](output/diagrams/rgcal-architecture.png)

[Editable SVG](output/diagrams/rgcal-architecture.svg) · [PDF](output/pdf/rgcal-architecture.pdf) · [PNG/PDF export script](output/diagrams/render_rgcal.py)

```bash
python3 src/predict.py --model rgcal --show-sources --text "Natural language processing (NLP) is useful."
python3 src/predict.py --model rgcal --file document.txt
```

Use the shared comparison to score RGCAL alongside the baselines. The report
stores RGCAL’s selected pairs so the shared evaluator can rescore them.
Pass a checkpoint path after `--with-rgcal` to evaluate a different saved model.

```bash
python3 src/compare_systems.py --test data/processed/held-out-cs.jsonl --with-rgcal \
  --output results/held-out-cs-rgcal-comparison.json
python3 src/evaluate.py --gold data/processed/held-out-cs.jsonl \
  --pred results/held-out-cs-rgcal-comparison.json --system RGCAL
```

Use `evaluate_rgcal.py` for candidate diagnostics and linker error analysis.

```bash
python3 src/train_rgcal.py --interactions --model-out models/rgcal-retrained.pkl --report-dir results/rgcal/retraining
python3 src/evaluate_rgcal.py
python3 src/evaluate_rgcal.py --test data/processed/held-out-cs.jsonl
```

Training tunes the link cutoff for pair F1 and the detector cutoffs for
acronym-span F1 on SDU development data. Use `--base-model models/rgcal.pkl`
to refit only the detector selector. The saved model uses scikit-learn 1.9.1
and spaCy’s English model 3.8.0. Load it with the same scikit-learn version or
train a checkpoint in your environment.

Training caches fold predictions, CRF marginals, and candidate features.
Evaluation writes scores, missed links, and annotations with detector choices
and character offsets under `results/rgcal/`.

## Use your own articles

1. Save one JSON file under `data/raw/` using the [format below](#write-annotations-as-json).
2. Run `python3 src/prepare_data.py`. Choose **Prepare dataset** and select the file.
   Check the error report if the tool produces a `.partial.jsonl` file.
3. Run `python3 src/compare_systems.py` and select the resulting JSONL under
   `data/processed/` using option **2**, **3**, or **4**.

### Write annotations as JSON

Use one record per sentence and a unique `id` for each record. Give all
sentences from one article the same `doc_id`.

```json
[
  {
    "id": "paper1-s01",
    "doc_id": "paper1",
    "text": "Natural language processing (NLP) is useful.",
    "acronyms": [[29, 32]],
    "long-forms": [[0, 27]],
    "pairs": [[0, 0]]
  }
]
```

Spans use zero-based `[start, end]` character offsets, with the end excluded.
Each pair is `[acronym span index, long-form span index]`. Use `[]` for an empty
field. For older files without a `pairs` field, the evaluator infers links from
the spans.

To evaluate the held-out abstracts, follow the
[tester guide](data/annotation/review.md).

## Train and use a CRF

To train a new model and use it from the command line, run these commands.

```bash
python3 src/train_crf.py
python3 src/predict.py --model crf --file document.txt
```

Training uses the bundled SDU split and saves the model to `models/crf.pkl`.
Use `--data` for a different processed JSONL, `--with-rules` for Schwartz–Hearst
features, or `--with-csit` for the CS & IT lexicon. Use `--model-out` to save a
variant separately and `--model-path` to load it for prediction.

## Systems

| System | How it works |
| --- | --- |
| Majority baseline | Marks every token as outside an abbreviation or long form. |
| Heuristic baseline | Guesses abbreviations from capitalization, punctuation, and an English word list. |
| Regex | Finds definitions by pattern, marks later mentions, and flags standalone acronyms by spelling. |
| Schwartz–Hearst + propagation | Matches abbreviation letters to an expansion and marks later mentions in the same document. |
| CRF | Learns token labels from spelling, context, and definition cues. |
| CRF + Schwartz–Hearst features | Gives the CRF extra clues from rule matches. |
| CRF + Kaggle lexicon | Adds a CS & IT acronym lookup to the plain CRF. |
| RGCAL | Scores missing links and selects a detector for each remaining acronym candidate. |

The labels are `B-AC` for abbreviations, `B-LF` and `I-LF` for the start and
continuation of a long form, and `B-O` for other tokens. Span scores require
exact token boundaries. Pair scores count each distinct abbreviation and
lowercased definition once per document. RGCAL supplies its selected links.
For baselines, the evaluator infers links from their labels.

Run `python3 src/compare_systems.py --with-csit` to include an eighth system
that combines Schwartz–Hearst and lexicon features.

## Datasets

| Dataset | Size | Use |
| --- | ---: | --- |
| [Main SDU](data/processed/SDU-train-data.partial.jsonl) | 3,696 sentences | Default training and development data |
| [Supplemental SDU](data/processed/SDU22-scientific-extra-training.partial.jsonl) | 455 sentences | Usable training examples from MACRONYM scientific English dev |
| [Synthetic CS & IT](data/processed/csit-synthetic-training.jsonl) | 348 sentences | Template-based training examples |
| [Held-out CS abstracts](data/processed/held-out-cs.jsonl) | 172 sentences | Test set from 24 abstracts with reconciled labels |
| AcX Computing Wikipedia | 163 articles | 1,614 document-level acronym types and 403 in-text definition pairs |
| MACRONYM scientific English dev | 497 sentences | Character offsets for acronyms and definitions in NLP papers |
| SciAI upstream train | 13,990 sentences | Token spans in scientific text after excluding 16 normalized text matches |
| SciAI final gold | 1,639 sentences | Token spans from the released final labels |
| Ab3P | 11,062 sentences | Human-annotated pairs from 1,250 documents |

Preprocessing rejected [284 main SDU records](data/processed/SDU-train-data.errors.json)
and [42 supplemental SDU records](data/processed/SDU22-scientific-extra-training.errors.json).

## Final held-out results

The test contains 172 sentences from 24 published abstracts. The
[answer key](data/processed/held-out-cs.jsonl) has 125 abbreviation spans and
31 same-sentence definition pairs. We reconciled Oscar Lin’s highlights with
the earlier manually reviewed Codex labels. The three saved CRFs were trained
on all 3,696 usable SDU sentences.

| System | Abbreviation F1 | Long-form F1 | Pair precision | Pair recall | Pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Heuristic baseline | 0.887 | 0.000 | 0.000 | 0.000 | 0.000 |
| Regex | 0.896 | **0.873** | 1.000 | 0.774 | **0.873** |
| Schwartz–Hearst + propagation | 0.767 | **0.873** | 1.000 | 0.774 | **0.873** |
| Plain CRF | 0.946 | 0.689 | 0.724 | 0.677 | 0.700 |
| CRF + Schwartz–Hearst features | 0.943 | 0.833 | 0.893 | 0.806 | 0.847 |
| CRF + Kaggle lexicon | **0.947** | 0.689 | 0.724 | 0.677 | 0.700 |

Regex and Schwartz–Hearst each found the same 24 correct pairs and made zero
false links. The hybrid recovered one additional pair, `S2ORC` → Semantic
Scholar Open Research Corpus, and made three false links. Its loss in
precision outweighed its gain in recall.

Run the held-out comparison from the command line.

```bash
python3 src/compare_systems.py --test data/processed/held-out-cs.jsonl \
  --output results/held-out-cs-comparison.json
```

## Dev results

Run the tuned comparison with CRFsuite and save the scores as JSON.

```bash
python3 src/compare_systems.py --backend crfsuite --c1 0.2 --c2 0.1 --output results/dev-comparison.json
```

Update the score tables and timeline after checking a run.
Add `--extra-train data/processed/SDU22-scientific-extra-training.partial.jsonl`
to test supplemental training on the same development split.

The tables use 2,956 training and 740 development sentences. The scorer
infers SDU’s reference pairs from the annotated spans. S&H means Schwartz–Hearst.

### F1 scores

| System | Abbreviation | Long form | Pair |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.000 | 0.000 | 0.000 |
| Heuristic baseline | 0.908 | 0.000 | 0.000 |
| Regex | 0.879 | 0.682 | 0.658 |
| S&H + propagation | 0.759 | 0.772 | 0.724 |
| CRF | 0.943 | 0.834 | 0.813 |
| CRF + S&H features | 0.943 | 0.845 | 0.823 |
| CRF + Kaggle lexicon | 0.941 | 0.831 | 0.810 |

<details>
<summary>Precision and recall</summary>

### Precision

| System | Abbreviation | Long form | Pair |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.000 | 0.000 | 0.000 |
| Heuristic baseline | 0.848 | 0.000 | 0.000 |
| Regex | 0.867 | 0.955 | 0.911 |
| S&H + propagation | 0.977 | 0.870 | 0.807 |
| CRF | 0.930 | 0.842 | 0.826 |
| CRF + S&H features | 0.935 | 0.852 | 0.835 |
| CRF + Kaggle lexicon | 0.928 | 0.840 | 0.824 |

### Recall

| System | Abbreviation | Long form | Pair |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.000 | 0.000 | 0.000 |
| Heuristic baseline | 0.976 | 0.000 | 0.000 |
| Regex | 0.892 | 0.530 | 0.515 |
| S&H + propagation | 0.621 | 0.694 | 0.656 |
| CRF | 0.955 | 0.827 | 0.800 |
| CRF + S&H features | 0.952 | 0.837 | 0.812 |
| CRF + Kaggle lexicon | 0.954 | 0.823 | 0.796 |

</details>

### Dev results timeline

| Recorded (UTC) | Leading system | Pair F1 | Training data | CRF settings |
| --- | --- | ---: | --- | --- |
| 2026-11-24 05:15:40 | CRF + S&H features | 0.817079 | [SDU train split](data/processed/SDU-train-data.partial.jsonl) (2,956) | `--backend crfsuite --c1 0.05 --c2 0.05 --max-iter 150` (POS on) |
| 2026-11-24 05:15:57 | CRF + S&H features | 0.823416 | [SDU train split](data/processed/SDU-train-data.partial.jsonl) (2,956) | `--backend crfsuite --c1 0.2 --c2 0.1 --max-iter 150` (POS on) |

Adding 455 supplemental SDU sentences changed pair F1 from 0.813 to 0.807 for
the plain CRF and from 0.823 to 0.821 for the hybrid.

## External benchmarks

The table reports micro F1. The three standalone CRFs used all 3,696 usable SDU
sentences for training. RGCAL used the 2,956-sentence SDU training split. All
checkpoints were frozen for evaluation.

AcX counts each acronym type and in-text pair once per document after case and
token normalization. MACRONYM uses exact character offsets for all 497
sentences, including records that did not fit the project’s training format.
SciAI uses exact token spans, including multi-token acronyms. AcX supplies the
gold links for pair F1.

The shared comparison and evaluator agreed across all three datasets. For the
six systems in the table that were tested earlier, all 36 F1 scores and their
underlying counts matched exactly. The RGCAL row uses the selected boundary
checkpoint.

| System | AcX acronym type | AcX pair | MACRONYM acronym | MACRONYM definition | SciAI acronym | SciAI definition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Heuristic baseline | 0.6974 | 0.0000 | 0.8826 | 0.0000 | 0.8825 | 0.0000 |
| Regex | 0.7198 | 0.5068 | 0.8434 | 0.6487 | 0.8790 | 0.8589 |
| Schwartz–Hearst + propagation | 0.2541 | **0.6418** | 0.7247 | 0.7404 | 0.6398 | 0.8824 |
| Plain CRF | 0.7345 | 0.4949 | **0.9082** | 0.8031 | 0.8916 | 0.8628 |
| CRF + Schwartz–Hearst features | 0.7351 | 0.5271 | 0.9048 | 0.8139 | 0.8915 | 0.8819 |
| CRF + Kaggle lexicon | 0.7337 | 0.4935 | 0.9058 | 0.8034 | 0.8922 | 0.8638 |
| RGCAL | **0.7376** | 0.5515 | 0.9022 | **0.8203** | **0.8928** | **0.8899** |

RGCAL led definition-span F1 on MACRONYM and SciAI. Schwartz–Hearst led pair
F1 on AcX.

On the separate SciAI final gold run, the hybrid reached 0.932 acronym F1 and
0.893 definition F1. On Ab3P, Schwartz–Hearst reached 0.826 pair F1.

## Authors

Junwei Li, Terence Li, Oscar Lin, and Sam Sutton.

## Sources

- **SDU and MACRONYM.** Veyseh et al. (2022). [Shared-task paper](https://ceur-ws.org/Vol-3164/paper31.pdf) ·
  [Corpus paper](https://aclanthology.org/2022.coling-1.292/) ·
  [Training file](https://github.com/amirveyseh/AAAI-22-SDU-shared-task-1-AE/blob/4a8f3b644c2824cf62e06907c8324fedc0941f24/data/english/scientific/train.json) ·
  [Development file](https://github.com/amirveyseh/AAAI-22-SDU-shared-task-1-AE/blob/4a8f3b644c2824cf62e06907c8324fedc0941f24/data/english/scientific/dev.json) ·
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Held-out abstracts.** ACL, EMNLP, and NAACL Findings 2025. [Source list](data/annotation/held-out-cs-sources.json) ·
  [Raw annotations](data/raw/held-out-cs.json).
- **AcX Computing Wikipedia.** [Corpus paper](https://www.vldb.org/pvldb/vol15/p2530-pereira.pdf) ·
  [Annotations](https://github.com/JoaoLMPereira/acx-acronym-expander/blob/ebf9ec2928b143cd415eced12f4e957a33440ef2/data/UsersWikipedia/complete_user_annotations.csv) ·
  [Article texts](https://github.com/JoaoLMPereira/acx-acronym-expander/tree/ebf9ec2928b143cd415eced12f4e957a33440ef2/data/UsersWikipedia/documents).
- **External benchmarks.** [SciAI (Veyseh et al., 2020)](https://aclanthology.org/2020.coling-main.292/) ·
  [SciAI training labels](https://github.com/amirveyseh/AAAI-21-SDU-shared-task-1-AI/blob/9e810512b98e1cf034e757d92136c7e64f840d0f/dataset/train.json) ·
  [Ab3P (Sohn et al., 2008)](https://doi.org/10.1186/1471-2105-9-402).
- **CS & IT acronyms.** Youxise (`youcmoulai`), 2024. [Bundled lexicon](data/lexicon/csit_acronyms.json) ·
  [Kaggle](https://www.kaggle.com/datasets/youcmoulai/cs-and-it-acronyms) ·
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **English word list.** Kevin Atkinson’s SCOWL. [Project copy](data/lexicon/english_words.txt) ·
  [Upstream dictionaries](https://wordlist.aspell.net/dicts/) · [License](data/lexicon/LICENSE-SCOWL.txt).
- **Project seed lexicon.** [Bundled JSON](data/lexicon/cs_abbreviations_training_lexicon.json) ·
  [Source papers](#source-papers-for-the-seed-lexicon).
- **Sequence labeling and CRFs.** [Lafferty et al. (2001)](https://www.cis.upenn.edu/~danroth/Teaching/CS598-05/Papers/crf.pdf) ·
  [Sha and Pereira (2003)](https://aclanthology.org/N03-1028/) ·
  [CoNLL-2000 chunking](https://aclanthology.org/W00-0726/) ·
  [Abbreviation BIO labels](https://aclanthology.org/2024.lrec-main.270/) ·
  [CRFsuite](https://www.chokkan.org/software/crfsuite/) · [Python bindings](https://github.com/scrapinghub/python-crfsuite).
- **Abbreviation extraction.** [Schwartz and Hearst (2003)](https://psb.stanford.edu/psb-online/proceedings/psb03/schwartz.pdf) ·
  [Kreuzthaler et al. (2016)](https://aclanthology.org/W16-4213/) ·
  [Vanopstal et al. (2010)](https://aclanthology.org/L10-1510/).
- **Part-of-speech tagging.** [spaCy](https://github.com/explosion/spaCy/blob/master/CITATION.cff) ·
  [Model card](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0) ·
  [OntoNotes 5.0](https://catalog.ldc.upenn.edu/LDC2013T19).

### Source papers for the seed lexicon

- [Dynamo](https://www.amazon.science/publications/dynamo-amazons-highly-available-key-value-store)
- [Distributed machine learning](https://www.engineering.org.cn/engi/EN/1159829003290862291)
- [The Google File System](https://research.google/pubs/the-google-file-system/)
