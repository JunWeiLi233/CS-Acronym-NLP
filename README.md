# Abbreviation and Definition Extraction

This NYU Fall 2026 NLP project finds abbreviations and their expansions in
scientific text, such as `NLP` → `natural language processing`.

## Quick start

From the repository root, install the dependencies and the English spaCy model.

```bash
python3 -m pip install -r requirements.txt spacy
python3 -m spacy download en_core_web_sm
```

Extract abbreviations from a passage with the rule-based predictor.

```bash
python3 src/predict.py --model rules --text "Natural language processing (NLP) is useful."
```

Use `--file document.txt` to read a text file or `--show-labels` to inspect
token labels. Run `python3 src/predict.py` to choose a bundled checkpoint.

## Held-out CS results

Both tables report micro F1 on the same 1,080 sentences from 150 CS
abstracts. The four baselines use the same rules in both evaluations.

### SDU + MACRONYM English scientific training

The learned systems used the deduplicated scientific pool. An 80/20 split
with seed 13 assigned 2,956 sentences to training and 739 to development.

| System | Abbreviation F1 | Long-form F1 | Definition-pair F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.0000 | 0.0000 | 0.0000 |
| Heuristic baseline | 0.8790 | 0.0000 | 0.0000 |
| Regex | 0.8683 | 0.8499 | 0.8472 |
| Schwartz–Hearst + propagation | 0.7962 | **0.9280** | **0.9277** |
| Plain CRF | 0.9231 | 0.7353 | 0.7308 |
| CRF + Schwartz–Hearst features | 0.9240 | 0.8782 | 0.8723 |
| CRF + Kaggle lexicon | 0.9231 | 0.7384 | 0.7323 |
| RGCAL | **0.9307** | 0.8857 | 0.8847 |

### AcX-only training

The learned systems used the AcX Computing Wikipedia split of 130 training
articles (4,915 sentences) and 33 development articles (1,468 sentences).

| System | Abbreviation F1 | Long-form F1 | Definition-pair F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.0000 | 0.0000 | 0.0000 |
| Heuristic baseline | 0.8790 | 0.0000 | 0.0000 |
| Regex | 0.8683 | 0.8499 | 0.8472 |
| Schwartz–Hearst + propagation | 0.7962 | **0.9280** | **0.9277** |
| Plain CRF | 0.8986 | 0.6786 | 0.6615 |
| CRF + Schwartz–Hearst features | 0.9013 | 0.8246 | 0.8028 |
| CRF + Kaggle lexicon | 0.8912 | 0.6785 | 0.6527 |
| RGCAL | **0.9092** | 0.9114 | 0.9021 |

RGCAL had the highest abbreviation F1 in both tables. Its definition-pair
F1 rose from 0.8847 with the scientific training pool to 0.9021 with AcX.
Schwartz–Hearst + propagation led on long-form and definition-pair F1 in
both evaluations.

Abbreviation and long-form F1 require exact span matches. Definition-pair F1
counts each distinct abbreviation and lowercased expansion once per
document. The evaluator uses RGCAL’s selected links and infers links from
the predicted labels for the other systems.

Both runs used the same CRFsuite settings for the standalone models
(`c1=0.2`, `c2=0.1`, 150 iterations, and POS features). RGCAL tuned its
linker, detector, and boundary cutoffs on each run’s development split.

### Test labels

The set contains 50 abstracts each from ACL, EMNLP, and NAACL Findings 2025,
with 880 abbreviation mentions and 249 annotated links. Oscar and Sam review the dataset.

<details>
<summary>Results on the original 24 abstracts</summary>

The original set covers 172 sentences, 125 abbreviation spans, and 31
definition pairs. The three saved CRFs used 3,696 SDU training sentences.

| System | Abbreviation F1 | Long-form F1 | Pair precision | Pair recall | Pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Heuristic baseline | 0.887 | 0.000 | 0.000 | 0.000 | 0.000 |
| Regex | 0.896 | **0.873** | 1.000 | 0.774 | **0.873** |
| Schwartz–Hearst + propagation | 0.767 | **0.873** | 1.000 | 0.774 | **0.873** |
| Plain CRF | 0.946 | 0.689 | 0.724 | 0.677 | 0.700 |
| CRF + Schwartz–Hearst features | 0.943 | 0.833 | 0.893 | 0.806 | 0.847 |
| CRF + Kaggle lexicon | **0.947** | 0.689 | 0.724 | 0.677 | 0.700 |

Regex and Schwartz–Hearst each found 24 correct pairs and made no false links.
The hybrid found the additional pair `S2ORC` → Semantic Scholar Open Research
Corpus and made three false links.

</details>

## RGCAL

Rule-Guided Confidence-Aware Linking starts with the hybrid CRF’s acronym
and definition links. A classifier scores candidate definitions for
unlinked acronyms. For remaining acronym candidates, the model applies
cutoffs to evidence from the hybrid CRF, regex, Schwartz–Hearst, and a
capitalization heuristic. The bundled checkpoint can also extend the
boundary of a linked definition.

![RGCAL architecture](output/diagrams/rgcal-architecture.png)

[Editable SVG](output/diagrams/rgcal-architecture.svg) · [PDF](output/pdf/rgcal-architecture.pdf) · [Export script](output/diagrams/render_rgcal.py)

The bundled `models/rgcal.pkl` uses scikit-learn 1.9.1 and the spaCy English
model 3.8.0. Install the matching versions to load it.

```bash
python3 -m pip install scikit-learn==1.9.1
python3 src/predict.py --model rgcal --file document.txt --show-sources
```

## Evaluate the bundled models

This command scores the bundled SDU checkpoints on the 150 held-out CS
abstracts and writes metrics and predictions to JSON.

```bash
python3 src/compare_systems.py --test data/processed/held-out-cs.jsonl --with-rgcal \
  --output results/held-out-cs-sdu-comparison.json
```

For the interactive menu, run `python3 src/compare_systems.py`.

| Option | Evaluation |
| --- | --- |
| 1 | Train on the bundled SDU training split and score its development split. |
| 2 | Split a prepared dataset for training and development, keeping each `doc_id` together. |
| 3 | Score a prepared test file with the bundled SDU models. |
| 4 | Train on one prepared dataset and score a separate test file. |

Option 3 writes numbered reports under `results/`. Options 1 and 3 include
bundled RGCAL when its checkpoint is available. Pass `--with-csit` to add a
CRF that uses both Schwartz–Hearst and Kaggle lexicon features.

<details>
<summary>Rescore RGCAL predictions or inspect candidate errors</summary>

```bash
python3 src/evaluate.py --gold data/processed/held-out-cs.jsonl \
  --pred results/held-out-cs-sdu-comparison.json --system RGCAL
python3 src/evaluate_rgcal.py --test data/processed/held-out-cs.jsonl
```

The diagnostic report records candidates, missed links, and selected
detectors under `results/rgcal/`.

</details>

## Use your own articles

Save the annotations as `data/raw/articles.json` and convert them to JSONL.
Then train the CRFs on SDU and score them on your articles.

```bash
python3 src/prepare_data.py --input data/raw/articles.json --output data/processed/articles.jsonl
python3 src/compare_systems.py --test data/processed/articles.jsonl
```

If preprocessing writes `articles.partial.jsonl`, check
`articles.errors.json` and pass the partial file to the comparison command.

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

The BIO labels are `B-AC` for abbreviation tokens, `B-LF` and `I-LF` for
the start and continuation of a long form, and `B-O` for other tokens.

## Datasets

| Dataset | Size | Use |
| --- | ---: | --- |
| [Main SDU](data/processed/SDU-train-data.partial.jsonl) | 3,696 sentences | Default training and development data |
| [MACRONYM English](data/raw/macronym/english) | 9,430 sentences | Complete public scientific and legal subsets |
| [Supplemental SDU](data/processed/SDU22-scientific-extra-training.partial.jsonl) | 455 sentences | Usable training examples from MACRONYM scientific English dev |
| [Synthetic CS & IT](data/processed/csit-synthetic-training.jsonl) | 348 sentences | Template-based training examples |
| [Held-out CS abstracts](data/processed/held-out-cs.jsonl) | 1,080 sentences | Test set from 150 abstracts with explicit acronym–definition links |
| AcX Computing Wikipedia | 163 articles | 1,614 document-level acronym types and 403 in-text definition pairs |
| MACRONYM scientific English dev | 497 sentences | Character offsets for acronyms and definitions in NLP papers |
| SciAI upstream train | 13,990 sentences | Token spans in scientific text after excluding 16 normalized text matches |
| SciAI final gold | 1,639 sentences | Token spans from the released final labels |
| Ab3P | 11,062 sentences | Human-annotated pairs from 1,250 documents |

Preprocessing rejected [284 main SDU records](data/processed/SDU-train-data.errors.json)
and [42 supplemental SDU records](data/processed/SDU22-scientific-extra-training.errors.json).

## Train models

### Standalone CRFs

```bash
python3 src/train_crf.py --model-out models/crf-retrained.pkl
python3 src/predict.py --model crf --model-path models/crf-retrained.pkl --file document.txt
```

The trainer defaults to the bundled SDU split. Pass `--data` to use another
processed JSONL, `--with-rules` to add Schwartz–Hearst features, or
`--with-csit` to add the CS & IT lexicon.

### RGCAL

```bash
python3 src/train_rgcal.py --model-out models/rgcal-retrained.pkl --report-dir results/rgcal/retraining
```

By default, RGCAL trains and tunes on the bundled SDU split. Pass
`--train` and `--dev` together for an explicit pair of processed JSONL
files. Use `--base-model` to refit the detector on the checkpoint’s
training and development data, or `--interactions` to test linker feature interactions.
Run `python3 src/train_boundaries.py --help` for boundary correction.

### Prepare one scientific training pool

The bundled SDU and MACRONYM English scientific training files contain the
same raw records. This command verifies that they match and writes one
scientific training pool to `data/processed/sdu-macronym-scientific-train.jsonl`.
It keeps one record per case-folded token sequence and checks that duplicate
records agree on their labels.

```bash
python3 src/prepare_macronym.py --scientific-only
```

The resulting pool contains 3,695 sentences. Use it as `--data` when
training the standalone CRFs. The official development splits and the
held-out CS test set are separate from this pool.

### Train on AcX Computing Wikipedia

Use the annotation CSV and article texts from the AcX release linked under
[Sources](#sources). Preparation matches annotated acronym spellings and
in-text definitions to tokens. It writes the project’s BIO labels and
explicit same-sentence pairs. The original article-level references are
kept for evaluation.

```bash
python3 src/prepare_acx.py --annotations complete_user_annotations.csv \
  --documents documents --output-dir data/processed/acx
```

The 80/20 split keeps articles intact and uses seed 13. It has 130 training
articles (4,915 sentences) and 33 development articles (1,468 sentences).
Preparation drops a training sentence if it also appears in development.
The projected BIO spans come from string matches to article-level
annotations and may miss or mislabel individual mentions.

Fit the standalone CRFs on AcX and score the development split.

```bash
python3 src/compare_systems.py --data data/processed/acx/train.jsonl \
  --test data/processed/acx/dev.jsonl --backend crfsuite --c1 0.2 --c2 0.1 \
  --output results/acx-projected-dev.json
```

For RGCAL, pass the AcX files as `--train` and `--dev` to both
`train_rgcal.py` and `train_boundaries.py`. Use separate checkpoint paths
for the AcX models.

[Held-out CS scores for AcX-only training](#acx-only-training)

### Train on MACRONYM English (scientific and legal)

The [public release](https://github.com/amirveyseh/AAAI-22-SDU-shared-task-1-AE/tree/4a8f3b644c2824cf62e06907c8324fedc0941f24/data/english)
provides 7,544 labeled training sentences, 942 labeled development sentences,
and 944 unlabeled test sentences across the scientific and legal domains.
The scientific training split is identical to the raw main SDU dataset.
Use the combined English training file in place of the bundled SDU file to
avoid counting those sentences twice.

```bash
python3 src/prepare_macronym.py
python3 src/compare_systems.py \
  --data data/processed/macronym-train.jsonl \
  --test data/processed/macronym-dev.jsonl \
  --output results/macronym-english-dev.json
```

The preparation script produces 6,378 training and 796 development records
in the project's BIO format. It logs incompatible annotations and excludes
training sentences that also occur in the public development or test inputs.
The command fits the standalone CRFs using the public training/development split.

## Development-set evaluation

Each table reports micro F1 on the 20% development split for its training
run. RGCAL used that split to tune its cutoffs.

### SDU + MACRONYM English scientific development set

The development set contains 739 sentences from the deduplicated
scientific training pool.

| System | Abbreviation F1 | Long-form F1 | Definition-pair F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.0000 | 0.0000 | 0.0000 |
| Heuristic baseline | 0.8927 | 0.0000 | 0.0000 |
| Regex | 0.8492 | 0.6757 | 0.6567 |
| Schwartz–Hearst + propagation | 0.7351 | 0.7654 | 0.7212 |
| Plain CRF | 0.9321 | 0.8389 | 0.8197 |
| CRF + Schwartz–Hearst features | 0.9324 | 0.8600 | 0.8336 |
| CRF + Kaggle lexicon | 0.9324 | 0.8380 | 0.8181 |
| RGCAL | **0.9405** | **0.8673** | **0.8427** |

### AcX development set

The development set contains 1,468 sentences from 33 Wikipedia articles.
The scores below use the projected BIO spans and explicit sentence pairs.
With the original article-level AcX annotations, RGCAL scored 0.7817
acronym-type F1 and 0.7013 inline-pair F1.

| System | Abbreviation F1 | Long-form F1 | Definition-pair F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.0000 | 0.0000 | 0.0000 |
| Heuristic baseline | 0.7785 | 0.0000 | 0.0000 |
| Regex | 0.8115 | 0.5333 | 0.6179 |
| Schwartz–Hearst + propagation | 0.3566 | 0.5990 | **0.7971** |
| Plain CRF | 0.8705 | 0.5149 | 0.6250 |
| CRF + Schwartz–Hearst features | 0.8663 | 0.5933 | 0.7218 |
| CRF + Kaggle lexicon | 0.8762 | 0.5149 | 0.5937 |
| RGCAL | **0.8885** | **0.6175** | 0.7571 |

## Earlier SDU-only development results

```bash
python3 src/compare_systems.py --backend crfsuite --c1 0.2 --c2 0.1 --output results/dev-comparison.json
```

The split contains 2,956 training and 740 development sentences. The
evaluator infers reference pairs from the annotated spans. S&H is short
for Schwartz–Hearst. Adding 455 supplemental sentences with `--extra-train`
changed pair F1 from 0.813 to 0.807 for the plain CRF and from 0.823 to
0.821 for the hybrid.

<details>
<summary>Development scores and tuning runs</summary>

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

### Dev results timeline

| Recorded (UTC) | Leading system | Pair F1 | Training data | CRF settings |
| --- | --- | ---: | --- | --- |
| 2026-11-24 05:15:40 | CRF + S&H features | 0.817079 | [SDU train split](data/processed/SDU-train-data.partial.jsonl) (2,956) | `--backend crfsuite --c1 0.05 --c2 0.05 --max-iter 150` (POS on) |
| 2026-11-24 05:15:57 | CRF + S&H features | 0.823416 | [SDU train split](data/processed/SDU-train-data.partial.jsonl) (2,956) | `--backend crfsuite --c1 0.2 --c2 0.1 --max-iter 150` (POS on) |

</details>

## External benchmarks

These are micro F1 scores from the bundled SDU checkpoints. The three
standalone CRFs trained on all 3,696 usable SDU sentences. RGCAL trained
on the 2,956-sentence split and used boundary correction.

AcX counts distinct acronym types and in-text pairs per document. MACRONYM
scores exact character spans on all 497 scientific development sentences.
SciAI scores exact token spans, including multi-token acronyms.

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

On the separate SciAI final gold run, the hybrid reached 0.932 abbreviation
F1 and 0.893 definition F1. On Ab3P, Schwartz–Hearst reached 0.826 pair F1.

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
