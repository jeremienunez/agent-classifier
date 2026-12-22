#!/usr/bin/env python3
"""run_pipeline.py — Run the numbered steps in order, from a taxonomy file to the Excel workbooks.

Usage:
    python scripts/run_pipeline.py --demo
    python scripts/run_pipeline.py --source data.csv --workdir data/run1 \
        --records articles.csv --title-col titre --article article.txt

Every file is written under --workdir. The first step that fails stops the run. Step 04 (PPO
fine-tuning) is not part of it, nor are 11 and 12, which answer a question about one subject.
"""
import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
DEMO_SCRIPT = ROOT / "examples" / "make_synthetic_corpus.py"
LEVELS = ["TYPEDEVEILLE", "THEMATIQUE", "SECTION", "DOMAINE", "SOUSDOMAINE"]
# --model value -> name of the same model for the steps that encode articles (15 and 21)
ARTICLE_MODELS = {"miniLM": "all-MiniLM-L6-v2", "hashing": "hashing"}
# The hashing encoder compares spelling, and neighbouring entries of the demo share most of theirs
DEMO_EMBED_THRESHOLD = 0.98
# With thousands of them, the classifier learns that nothing merges in so small a corpus
DEMO_NEG_SAMPLE = 100


def run(script: Path, *options) -> None:
    """Run one script as its own process, so that a step behaves as it does when started by hand."""
    print(f"\n=== {script.name} ===", flush=True)
    result = subprocess.run([sys.executable, str(script), *map(str, options)])
    if result.returncode != 0:
        sys.exit(f"[pipeline] {script.name} failed (exit code {result.returncode}), stopping.")


def run_step(name: str, *options) -> None:
    run(SCRIPTS_DIR / f"{name}.py", *options)


def run_pipeline(args) -> list:
    """Run the steps and return the workbooks they wrote."""
    out = args.workdir
    out.mkdir(parents=True, exist_ok=True)
    taxo, emb, merges = out / "taxo_raw.csv", out / "embeddings.npy", out / "merge_pairs.csv"
    classifier = out / "agent_classifier.joblib"
    encoder = ARTICLE_MODELS[args.model]

    run_step("01_collect_normalize", "--sources", args.source, "--header", "--columns", *args.columns, "--output", taxo)
    run_step("02_vectorize", "--input", taxo, "--model", args.model, "--output-dir", out)
    run_step("03_apply_rules", "--taxo", taxo, "--emb", emb, "--output", merges, "--log", out / "cot.log",
             "--block-size", args.block_size, "--lexical-threshold", args.lexical_threshold,
             "--embed-threshold", args.embed_threshold)
    run_step("05_evaluate", "--taxo", taxo, "--merges", merges)
    run_step("06_export", "--taxo", taxo, "--merges", merges, "--output", out / "taxonomy_aligned.csv")

    # Groups of similar entries
    run_step("07_train_agent_classifier", "--taxo", taxo, "--emb", emb, "--merges", merges,
             "--neg-sample", args.neg_sample, "--model-out", classifier)
    run_step("08_sort_data", "--input", args.source, "--output", out / "sorted_data.csv")
    run_step("09_export_rules", "--xml", ROOT / ".cursor/rules/sprint1.xml", "--output", out / "rules_summary.csv")
    run_step("10_group_compartments", "--taxo", taxo, "--merges", merges, "--output", out / "compartments.csv")
    run_step("13_classify_all_groups", "--taxo", taxo, "--emb", emb, "--merges", merges, "--model", classifier,
             "--output", out / "classifier_all_groups.csv")
    workbooks = [out / "taxonomy_groups.xlsx"]
    run_step("14_export_to_excel", "--compartments", out / "compartments.csv",
             "--classifier_groups", out / "classifier_all_groups.csv", "--output", workbooks[0])

    # Themes and types of watch
    themes, custom_themes, veille = out / "thematic_taxonomy.xlsx", out / "thematic_taxonomy_custom.xlsx", out / "veille_types.xlsx"
    mapping = out / "theme_mapping.csv"
    run_step("16_create_thematic_excel", "--taxo", taxo, "--emb", emb, "--n-themes", args.n_themes, "--output", themes)
    customize = ["17_customize_thematic_excel", "--input", themes, "--theme-mapping", mapping,
                 "--reassignments", out / "reassignments.csv", "--output", custom_themes]
    if not mapping.exists():
        run_step(*customize)  # first run: only writes the template the user can edit
    run_step(*customize)
    run_step("18_visualize_themes", "--input", custom_themes, "--output", out / "theme_distribution.png")
    run_step("19_group_by_veille_type", "--input", args.source, "--output", veille)
    run_step("20_visualize_veille_types", "--input", veille, "--output", out / "veille_types_distribution.png")
    workbooks += [custom_themes, veille]

    # Articles
    if args.records:
        workbooks.append(out / "record_classification.xlsx")
        run_step("15_assign_records", "--records", args.records, "--title-col", args.title_col, "--taxo", taxo,
                 "--taxo-emb", emb, "--model", classifier, "--emb-model", encoder, "--output", workbooks[-1])
    if args.article:
        workbooks.append(out / "article_classification.xlsx")
        run_step("21_classify_new_article", "--input", args.article, "--thematic-excel", custom_themes,
                 "--veille-excel", veille, "--emb-model", encoder, "--classifier", classifier,
                 "--output", workbooks[-1], "--viz", out / "article_classification.png")
    return workbooks


def main():
    parser = argparse.ArgumentParser(description="Run the whole pipeline, from a taxonomy file to the Excel workbooks.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Taxonomy CSV/TSV whose first line names the columns.")
    source.add_argument("--demo", action="store_true", help="Use a small invented corpus and an encoder that needs no download.")
    parser.add_argument("--workdir", type=Path, help="Where every file is written (default: data/pipeline, or data/demo).")
    parser.add_argument("--columns", nargs="+", default=LEVELS, help="Columns that make up an entry, from the widest level to the narrowest.")
    parser.add_argument("--records", type=Path, help="CSV of article titles to assign to the taxonomy (step 15, skipped without it).")
    parser.add_argument("--title-col", default="0", help="Name or index of the title column in --records.")
    parser.add_argument("--article", type=Path, help="Text file of one article to classify (step 21, skipped without it).")
    parser.add_argument("--model", choices=list(ARTICLE_MODELS), help="Encoder (default: miniLM, or hashing with --demo).")
    parser.add_argument("--n-themes", type=int, help="Number of themes (default: 12, or 6 with --demo).")
    parser.add_argument("--block-size", type=int, default=256, help="Rows compared at a time in step 03.")
    parser.add_argument("--lexical-threshold", type=float, default=0.80, help="Minimum Jaro-Winkler similarity for a merge.")
    parser.add_argument("--embed-threshold", type=float, help=f"Minimum cosine similarity for a merge (default: 0.85, or {DEMO_EMBED_THRESHOLD} with --demo).")
    parser.add_argument("--neg-sample", type=int, help=f"Negative examples for the classifier of step 07 (default: 10000, or {DEMO_NEG_SAMPLE} with --demo).")
    args = parser.parse_args()

    if args.demo:
        if args.records or args.article:
            parser.error("--demo brings its own articles: leave out --records and --article")
        args.workdir = args.workdir or Path("data/demo")
        args.model = args.model or "hashing"
        args.n_themes = args.n_themes or 6
        args.embed_threshold = args.embed_threshold or DEMO_EMBED_THRESHOLD
        args.neg_sample = args.neg_sample or DEMO_NEG_SAMPLE
        demo_dir = args.workdir / "source"
        run(DEMO_SCRIPT, "--output-dir", demo_dir)
        args.source = demo_dir / "corpus_synthetique.tsv"
        args.records, args.title_col = demo_dir / "articles_synthetiques.csv", "titre"
        args.article = demo_dir / "article_synthetique.txt"
    args.workdir = args.workdir or Path("data/pipeline")
    args.model = args.model or "miniLM"
    args.n_themes = args.n_themes or 12
    args.embed_threshold = args.embed_threshold or 0.85
    args.neg_sample = args.neg_sample or 10000
    for path in filter(None, (args.source, args.records, args.article)):
        if not path.is_file():
            parser.error(f"file not found: {path}")

    workbooks = run_pipeline(args)
    print("\n[pipeline] done. Workbooks:")
    for path in workbooks:
        print(f"  {path}")
    if not args.records:
        print("[pipeline] step 15 skipped: no --records")
    if not args.article:
        print("[pipeline] step 21 skipped: no --article")


if __name__ == "__main__":
    main()
