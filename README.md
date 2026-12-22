# Agent classifier: aligning and classifying a watch taxonomy

A set of numbered Python scripts that take a taxonomy used for regulatory and
technical watch ("veille"), clean it, find the entries that say the same thing,
group them by theme and by type of watch, and write the result to Excel
workbooks. The last script places a new article in the most likely theme and
type of watch.

Stage-by-stage details are in
[`docs/ANISML_TECHNICAL_DOCUMENTATION.md`](docs/ANISML_TECHNICAL_DOCUMENTATION.md).

## Install

Python 3.10 or later; the tests run on 3.12. A GPU is optional with the default
embedding model.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Linux, PyPI's default `torch` wheel brings several GB of CUDA libraries. For
a CPU-only machine, install the CPU build first:

```bash
pip install "torch>=2.4,<3" --index-url https://download.pytorch.org/whl/cpu
```

Two packages are used only if you add them: `faiss-cpu` (faster neighbour
search in step 03) and `squarify` (treemap in step 20, a pie chart otherwise).

## Input

A CSV or TSV file with one row per taxonomy entry, one column per level. If its
first line names the columns, say so in step 1, and list the columns that make
up an entry; the others (comments, flags) are left out:

```bash
python scripts/01_collect_normalize.py --sources data.csv \
  --header --columns TYPEDEVEILLE THEMATIQUE SECTION DOMAINE SOUSDOMAINE
```

An entry is then written with all its levels: `level 1 | level 2 | level 3`. Steps 19 and 21 need the
columns `TYPEDEVEILLE`, `DOMAINE` and `SOUSDOMAINE`; step 08 reads an `isMatch`
flag in the last column. Generated files go to `data/`, `models/` and `logs/`,
which git ignores.

## Steps, in order

Run them from the repository root. Each step reads files written by earlier
ones, and every path is an option (`--help` lists them).

| Step | Script | Reads | Writes |
| --- | --- | --- | --- |
| 1 | `01_collect_normalize.py` (command above) | source files | `data/taxo_raw.csv` |
| 2 | `02_vectorize.py` | 1 | `data/embeddings.npy`, `data/embeddings_meta.json` |
| 3 | `03_apply_rules.py` | 1, 2 | `data/merge_pairs.csv`, `logs/cot.log` |
| 4 | `05_evaluate.py` | 1, 3 | merge statistics, printed |
| 5 | `06_export.py` | 1, 3 | `data/taxonomy_aligned.csv` |
| 6 | `07_train_agent_classifier.py` | 1, 2, 3 | `models/agent_classifier.joblib` |
| 7 | `08_sort_data.py` | source file | `data/sorted_data.csv` |
| 8 | `10_group_compartments.py` | 1, 3 | `data/compartments.csv` |
| 9 | `13_classify_all_groups.py` | 1, 2, 3, 6 | `data/classifier_all_groups.csv` |
| 10 | `14_export_to_excel.py` | 8, 9 | `data/taxonomy_groups.xlsx` |
| 11 | `15_assign_records.py` | 1, 2, 6, 7 | `data/record_classification.xlsx` |
| 12 | `16_create_thematic_excel.py` | 1, 2 | `data/thematic_taxonomy.xlsx` |
| 13 | `17_customize_thematic_excel.py`, run twice | 12 | `data/thematic_taxonomy_custom.xlsx` |
| 14 | `18_visualize_themes.py` | 13 | `data/theme_distribution*.png` |
| 15 | `19_group_by_veille_type.py` | source file | `data/veille_types.xlsx` |
| 16 | `20_visualize_veille_types.py` | 15 | `data/veille_types_distribution*.png` |
| 17 | `21_classify_new_article.py --input article.txt` | 13, 15 | `data/article_classification.xlsx`, `.png` |

The first run of step 13 only writes `data/theme_mapping.csv`, a template you
can edit to rename themes, or to merge themes by giving them the same name; the
second run applies it. `data/reassignments.csv` moves single entries.

Outside that chain:

- `04_ppo_finetune.py` (experimental): fine-tunes a language model on the merge
  pairs. No other step uses its output, and its default model,
  `google/gemma-2b-it`, needs a Hugging Face account with access granted.
- `09_export_rules.py`: lists the rules of `.cursor/rules/sprint1.xml` in a CSV.
  Step 3 implements two of them, `dup-merge-5` and `sim-merge-1`.
- `11_topic_grouping.py --subject "..."` and `12_classify_group.py --subject "..."`:
  list the entries close to one topic, by embedding or with the classifier.

## Settings

| Setting | Option | Default |
| --- | --- | --- |
| Embedding model | `02 --model` | `miniLM` (`gemma` and `deepseek` also exist) |
| Batch size | `02 --batch-size` | 64 |
| Jaro-Winkler threshold for a merge | `03 --lexical-threshold` | 0.80 |
| Cosine threshold for a merge | `03 --embed-threshold` | 0.85 |
| Memory limit of the comparison | `03 --block-size` | whole matrix at once |
| Classifier threshold | `12`, `13 --prob-threshold` | 0.5 |
| Number of themes | `16 --n-themes` | 12 |

The embedding models are downloaded from Hugging Face on first use.

Steps 01 to 04 have a `--dry-run` option. The others always write their output.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The same command runs on every pull request (`.github/workflows/tests.yml`).

## Known limits

- `04_ppo_finetune.py` stops at its first training step: it calls trl 0.8 with
  a batch in a form that version refuses.
- Merges are not followed from one to the next: if entry C merges into B and B
  into A, step 10 shows two groups, B with C and A with B.
- `21_classify_new_article.py` loads the classifier of step 7 but scores
  articles by similarity only.
- There is no measured accuracy: the repository has no annotated reference set.

## Planned, not started

- Multilingual embedding models (LaBSE, XLM-R)
- Incremental taxonomy diffs and changelogs
- Active learning with a human-in-the-loop interface

## Contributing

Commits follow [Conventional Commits](https://www.conventionalcommits.org/).
No licence has been chosen yet.
