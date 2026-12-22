"""Paths and thresholds given on the command line are the ones used."""

import json

import numpy as np
import pandas as pd
import torch

from .conftest import load_script


def write_taxonomy(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, header=False)


def test_vectorize_uses_output_dir_and_batch_size(run_script, tmp_path, monkeypatch):
    write_taxonomy(tmp_path / "taxo.csv", [["velo", "freins"], ["velo", "pneus"]])
    vectorize = load_script("02_vectorize")
    seen = {}

    def fake_loader(device, batch_size):
        seen["batch_size"] = batch_size
        return lambda texts: torch.ones((len(texts), 3))

    monkeypatch.setitem(vectorize._MODEL_REGISTRY, "miniLM", fake_loader)
    run_script("02_vectorize", "--input", "taxo.csv", "--output-dir", "out/run1", "--batch-size", 7, module=vectorize)

    assert seen["batch_size"] == 7
    assert np.load(tmp_path / "out/run1/embeddings.npy").shape == (2, 3)
    assert json.loads((tmp_path / "out/run1/embeddings_meta.json").read_text())["input"] == "taxo.csv"
    assert not (tmp_path / "data").exists()


def test_apply_rules_uses_output_log_and_thresholds(run_script, tmp_path):
    write_taxonomy(tmp_path / "taxo.csv", [["frein a disque"], ["frein a disques"], ["semis de tomates"]])
    np.save(tmp_path / "emb.npy", np.array([[1.0, 0.0], [0.9, 0.436], [0.0, 1.0]], dtype=np.float32))
    common = ["--taxo", "taxo.csv", "--emb", "emb.npy", "--log", "journal/regles.log"]

    run_script("03_apply_rules", *common, "--output", "out/default.csv")
    run_script("03_apply_rules", *common, "--output", "out/strict.csv", "--embed-threshold", 0.95)
    run_script("03_apply_rules", *common, "--output", "out/lexical.csv", "--lexical-threshold", 0.999)

    assert pd.read_csv(tmp_path / "out/default.csv").values.tolist() == [[1, 0]]
    assert pd.read_csv(tmp_path / "out/strict.csv").empty
    assert pd.read_csv(tmp_path / "out/lexical.csv").empty
    assert "rule=sim-merge-1 src=1 tgt=0" in (tmp_path / "journal/regles.log").read_text(encoding="utf-8")
    assert not (tmp_path / "data").exists() and not (tmp_path / "logs").exists()


def test_export_and_compartments_create_their_output_dir(run_script, tmp_path):
    write_taxonomy(tmp_path / "taxo.csv", [["a"], ["a"], ["b"]])
    (tmp_path / "merges.csv").write_text("source_id,target_id\n1,0\n")
    run_script("06_export", "--taxo", "taxo.csv", "--merges", "merges.csv", "--output", "x/aligned.csv")
    run_script("10_group_compartments", "--taxo", "taxo.csv", "--merges", "merges.csv", "--output", "y/comp.csv")
    assert (tmp_path / "x/aligned.csv").read_text().split() == ["a", "b"]
    assert pd.read_csv(tmp_path / "y/comp.csv")["member_id"].tolist() == [0, 1]
