"""Steps 01 to 15: every step has to talk about the same entries, with the same labels and the same similarity."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from .conftest import load_script

ROWS = [
    ["velo", "freins", "disque"],
    ["velo", "freins", "disques"],
    ["velo", "roues", ""],
    ["jardin", "semis", "tomates"],
    ["jardin", "semis", "tomates"],
]
LABELS = [
    "velo | freins | disque",
    "velo | freins | disques",
    "velo | roues",
    "jardin | semis | tomates",
    "jardin | semis | tomates",
]
VECTORS = [[1, 0, 0], [0.99, 0.14, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]]


@pytest.fixture
def workdir(tmp_path):
    pd.DataFrame(ROWS).to_csv(tmp_path / "taxo.csv", index=False, header=False)
    np.save(tmp_path / "emb.npy", np.array(VECTORS, dtype=np.float32))
    (tmp_path / "merges.csv").write_text("source_id,target_id\n1,0\n4,3\n")
    features = [[0.3, 0.0], [0.4, 0.1], [0.5, 0.2], [0.95, 0.95], [0.98, 0.99], [1.0, 1.0]]
    joblib.dump(LogisticRegression(C=100).fit(features, [0, 0, 0, 1, 1, 1]), tmp_path / "clf.joblib")
    return tmp_path


def test_collect_leaves_out_the_header_and_unwanted_columns(run_script, tmp_path):
    (tmp_path / "source.csv").write_text("TYPE,THEME,COMMENTAIRE\nVélo,Freins,à ignorer\n", encoding="utf-8")
    run_script("01_collect_normalize", "--sources", "source.csv", "--output", "t.csv",
               "--header", "--columns", "TYPE", "THEME")
    assert (tmp_path / "t.csv").read_text().splitlines() == ["velo,freins"]


def test_collect_names_the_missing_column(run_script, tmp_path):
    (tmp_path / "source.csv").write_text("TYPE,THEME\na,b\n")
    with pytest.raises(ValueError, match="SECTION"):
        run_script("01_collect_normalize", "--sources", "source.csv", "--header", "--columns", "TYPE", "SECTION")


def apply_rules(run_script, workdir, *options):
    run_script("03_apply_rules", "--taxo", "taxo.csv", "--emb", "emb.npy", *options)
    return pd.read_csv(workdir / "data/merge_pairs.csv").values.tolist()


@pytest.mark.parametrize("block_size", [None, 2])
def test_an_exact_duplicate_gives_one_merge_pair(run_script, workdir, block_size):
    options = ["--block-size", block_size] if block_size else []
    assert apply_rules(run_script, workdir, *options) == [[1, 0], [4, 3]]


def test_filter_keeps_the_row_numbers_of_the_taxonomy(run_script, workdir):
    assert apply_rules(run_script, workdir, "--filter", "jardin") == [[4, 3]]
    assert "src=4 tgt=3" in (workdir / "logs/cot.log").read_text()


def test_filter_accepts_embeddings_made_with_the_same_filter(run_script, workdir):
    np.save(workdir / "emb.npy", np.array(VECTORS[3:], dtype=np.float32))
    assert apply_rules(run_script, workdir, "--filter", "jardin") == [[4, 3]]


def test_export_keeps_codes_and_words_that_look_like_missing_values(run_script, tmp_path):
    (tmp_path / "taxo.csv").write_text("01,null\n02,n/a\n02,n/a\n")
    (tmp_path / "merges.csv").write_text("source_id,target_id\n2,1\n")
    run_script("06_export", "--taxo", "taxo.csv", "--merges", "merges.csv", "--output", "aligned.csv")
    assert (tmp_path / "aligned.csv").read_text().splitlines() == ["01,null", "02,n/a"]


def test_merge_pairs_are_never_used_as_negative_examples():
    train = load_script("07_train_agent_classifier")
    positives = [(1, 0), (4, 3)]
    negatives = train.sample_negative_pairs(5, positives, 1000)
    assert len(negatives) == len(set(negatives)) == 8
    assert not set(negatives) & {(0, 1), (3, 4)}
    assert negatives == train.sample_negative_pairs(5, positives, 1000)
    assert len(train.sample_negative_pairs(5, positives, 3)) == 3


def test_training_is_reproducible(run_script, tmp_path):
    rng = np.random.default_rng(0)
    base = rng.normal(size=(12, 6))
    labels = [f"{w} {i}" for i, w in enumerate(["frein", "semis", "livre", "pneu"] * 3)]
    pd.DataFrame([[x] for x in labels for _ in (0, 1)]).to_csv(tmp_path / "taxo.csv", index=False, header=False)
    np.save(tmp_path / "emb.npy", np.repeat(base, 2, axis=0))
    pd.DataFrame({"source_id": range(1, 24, 2), "target_id": range(0, 24, 2)}).to_csv(tmp_path / "m.csv", index=False)
    coefficients = []
    for name in ("a", "b"):
        run_script("07_train_agent_classifier", "--taxo", "taxo.csv", "--emb", "emb.npy", "--merges", "m.csv",
                   "--neg-sample", 50, "--model-out", f"{name}.joblib")
        coefficients.append(joblib.load(tmp_path / f"{name}.joblib").coef_.tolist())
    assert coefficients[0] == coefficients[1]


@pytest.mark.parametrize("text, expected", [
    ('{"isMatch": true}', True),
    ("{\n  isMatch: true,\n  comment: x\n}", True),
    ('{"isMatch": true, "comment": "a "quoted" word"}', True),
    ("{isMatch: false}", False),
    (None, False),
])
def test_is_match(text, expected):
    assert load_script("08_sort_data").extract_is_match(text) is expected


def test_compartments_show_whole_labels(run_script, workdir):
    run_script("10_group_compartments", "--taxo", "taxo.csv", "--merges", "merges.csv")
    out = pd.read_csv(workdir / "data/compartments.csv")
    assert out["member_label"].tolist() == [LABELS[0], LABELS[1], LABELS[3], LABELS[4]]


@pytest.mark.parametrize("subject, seed", [("Vélo | Roues", 2), ("semis", 3)])
def test_a_subject_is_an_entry_or_one_of_its_levels(run_script, workdir, subject, seed):
    run_script("11_topic_grouping", "--taxo", "taxo.csv", "--emb", "emb.npy", "--subject", subject)
    out = pd.read_csv(workdir / "data/topic_group.csv")
    assert seed in out["member_id"].tolist()
    assert out["member_label"].tolist() == [LABELS[i] for i in out["member_id"]]


def test_classifier_groups_compare_whole_labels(run_script, workdir):
    run_script("13_classify_all_groups", "--taxo", "taxo.csv", "--emb", "emb.npy", "--merges", "merges.csv",
               "--model", "clf.joblib")
    out = pd.read_csv(workdir / "data/classifier_all_groups.csv")
    assert sorted(zip(out["seed_id"], out["member_id"])) == [(0, 0), (0, 1), (3, 3), (3, 4)]
    # 'velo | roues' shares its first level with the seed, which is not enough to group them
    assert out["member_label"].tolist()[:1] == [LABELS[0]]

    run_script("12_classify_group", "--taxo", "taxo.csv", "--emb", "emb.npy", "--model", "clf.joblib",
               "--subject", LABELS[0])
    assert sorted(pd.read_csv(workdir / "data/classifier_group.csv")["member_id"]) == [0, 1]


def test_no_group_gives_an_empty_file(run_script, workdir):
    (workdir / "merges.csv").write_text("source_id,target_id\n")
    run_script("13_classify_all_groups", "--taxo", "taxo.csv", "--emb", "emb.npy", "--merges", "merges.csv",
               "--model", "clf.joblib")
    out = pd.read_csv(workdir / "data/classifier_all_groups.csv")
    assert out.empty and "seed_label" in out.columns


def test_records_are_compared_in_normalized_form(run_script, workdir, monkeypatch):
    assign = load_script("15_assign_records")
    seen = []

    class SameVector:
        def __init__(self, name):
            pass

        def encode(self, texts, **kwargs):
            seen.extend(texts)
            return np.full((len(texts), 3), 1.0)

    monkeypatch.setattr(assign, "SentenceTransformer", SameVector)
    (workdir / "records.csv").write_text("titre,source\nJARDIN | SEMIS | TOMATES,x\nVélo | Roues,y\n", encoding="utf-8")
    run_script("15_assign_records", "--records", "records.csv", "--title-col", "titre", "--taxo", "taxo.csv",
               "--taxo-emb", "emb.npy", "--model", "clf.joblib", module=assign)
    out = pd.read_excel(workdir / "data/record_classification.xlsx")
    assert out["assigned_taxo_label"].tolist() == [LABELS[3], LABELS[2]]
    assert out["source"].tolist() == ["x", "y"]
    assert seen == ["jardin | semis | tomates", "velo | roues"]
