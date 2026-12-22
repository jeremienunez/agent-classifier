"""The whole pipeline on the invented corpus, started the way a user starts it."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from encoders import HashingEncoder

from .conftest import ROOT

VELO = "Exemple vélo (atelier)"


def start(*args, cwd):
    return subprocess.run([sys.executable, str(ROOT / "scripts/run_pipeline.py"), *map(str, args)],
                          cwd=cwd, capture_output=True, text=True, encoding="utf-8")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    cwd = tmp_path_factory.mktemp("demo")
    result = start("--demo", cwd=cwd)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    return cwd / "data/demo"


def test_only_the_repeated_entries_are_merged(demo):
    entries = (demo / "taxo_raw.csv").read_text().splitlines()
    assert len(entries) == 54  # 27 entries, each typed twice
    pairs = pd.read_csv(demo / "merge_pairs.csv")
    assert sorted(zip(pairs["target_id"], pairs["source_id"])) == [(i, i + 27) for i in range(27)]
    assert (demo / "taxonomy_aligned.csv").read_text().splitlines() == entries[:27]


def test_every_entry_is_in_exactly_one_theme(demo):
    book = pd.read_excel(demo / "thematic_taxonomy_custom.xlsx", sheet_name=None)
    summary = book.pop("Summary")
    assert len(book) == len(summary) == 6
    assert sorted(i for df in book.values() for i in df["label_id"]) == list(range(54))


def test_groups_and_types_reach_their_workbooks(demo):
    groups = pd.read_excel(demo / "taxonomy_groups.xlsx", sheet_name=None)
    assert set(groups) == {"Compartments", "ClassifierGroups"}
    assert len(groups["Compartments"]) == 54
    members = groups["ClassifierGroups"].groupby("seed_id")["member_id"].agg(set)
    for compartment, group in groups["Compartments"].groupby("canonical_id"):
        assert set(group["member_id"]) <= members[compartment]
    types = pd.read_excel(demo / "veille_types.xlsx", sheet_name=None)["Summary"].set_index("Type")
    assert types["Count"].sum() == 54 and VELO in types.index
    assert types["QSE"].to_dict() == {
        VELO: "No", "Exemple jardin (potager)": "No", "Exemple bibliothèque (lecture)": "Yes"}


def test_articles_get_the_expected_type(demo):
    from common import normalize

    records = pd.read_excel(demo / "record_classification.xlsx")
    assert len(records) == 9
    for row in records.itertuples():
        assert row.assigned_taxo_label.startswith(normalize(row.type_attendu)), row.titre
    article = pd.read_excel(demo / "article_classification.xlsx").iloc[0]
    assert article["best_veille_type"] == VELO
    assert "frein" in article["best_theme"].lower()


def test_a_second_run_gives_the_same_result(demo, tmp_path):
    assert start("--demo", "--workdir", tmp_path / "again", cwd=tmp_path).returncode == 0
    for name in ("merge_pairs.csv", "classifier_all_groups.csv", "theme_mapping.csv"):
        assert (tmp_path / "again" / name).read_bytes() == (demo / name).read_bytes()


def test_a_failing_step_stops_the_run(tmp_path):
    (tmp_path / "source.csv").write_text("A,B\n1,2\n")
    result = start("--source", "source.csv", "--model", "hashing", cwd=tmp_path)
    assert result.returncode != 0
    assert "01_collect_normalize.py failed" in result.stderr
    assert "=== 02_vectorize.py ===" not in result.stdout


def test_a_missing_file_is_reported_before_anything_runs(tmp_path):
    result = start("--source", "absent.csv", cwd=tmp_path)
    assert result.returncode == 2 and "file not found: absent.csv" in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_hashing_encoder():
    vectors = HashingEncoder().encode(["Étrier de frein", "etrier de frein", "semis de tomates", ""])
    assert np.allclose(vectors[0], vectors[1])
    assert np.allclose(np.linalg.norm(vectors, axis=1), [1, 1, 1, 0])
    assert vectors[0] @ vectors[2] < 0.3
