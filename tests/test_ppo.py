"""Step 04 with a tiny random model built on the spot: it shows that training runs, not that it learns."""

import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from .conftest import load_script


@pytest.fixture
def workdir(tmp_path):
    words = "Should be merged into Answer Yes No or velo frein roue jardin semis ' ? . |".split()
    vocab = {word: i for i, word in enumerate(["<eos>", "<unk>", *words])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>", unk_token="<unk>",
                            model_max_length=64).save_pretrained(tmp_path / "tiny")
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=len(vocab), n_positions=128, n_embd=16, n_layer=1, n_head=2,
                        bos_token_id=0, eos_token_id=0)
    GPT2LMHeadModel(config).save_pretrained(tmp_path / "tiny")
    pd.DataFrame([["velo", "frein"], ["velo", "frein"], ["velo", "roue"], ["jardin", "semis"], ["jardin", "semis"]]
                 ).to_csv(tmp_path / "taxo.csv", index=False, header=False)
    (tmp_path / "merges.csv").write_text("source_id,target_id\n1,0\n4,3\n")
    return tmp_path


def test_examples_hold_as_many_pairs_to_keep_apart_as_to_merge():
    ppo = load_script("04_ppo_finetune")
    examples = ppo.build_examples(["a", "a", "b", "c", "c"], [(1, 0), (4, 3)])
    assert sorted(merge for _, merge in examples) == [False, False, True, True]
    assert "'c' be merged into 'c'" in " ".join(prompt for prompt, merge in examples if merge)
    assert all(ppo.compute_reward(answer, merge) == reward for answer, merge, reward in [
        ("Yes.", True, 1.0), ("No", True, -1.0), ("yes", False, -1.0), ("no", False, 1.0)])


def test_training_runs_then_resumes(run_script, workdir, caplog):
    caplog.set_level("INFO")
    options = ["--model", "tiny", "--taxo", "taxo.csv", "--merges", "merges.csv", "--batch-size", 2,
               "--output-dir", "out", "--log", "ppo.log"]
    before = torch.load(_checkpoint(run_script, workdir, options, epochs=1))
    after = torch.load(_checkpoint(run_script, workdir, options, epochs=2, resume=True))
    assert (before["epoch"], after["epoch"]) == (0, 1)
    weights = [checkpoint["model"]["pretrained_model"] for checkpoint in (before, after)]
    assert any(not torch.equal(weights[0][name], weights[1][name]) for name in weights[0])
    assert "Resuming PPO from epoch 1" in caplog.text
    assert (workdir / "out/config.json").is_file()


def _checkpoint(run_script, workdir, options, epochs, resume=False):
    extra = ["--resume-from", "out/checkpoints/checkpoint_epoch_0.pt"] if resume else []
    run_script("04_ppo_finetune", *options, "--epochs", epochs, *extra)
    return workdir / f"out/checkpoints/checkpoint_epoch_{epochs - 1}.pt"


def test_a_batch_larger_than_the_data_is_refused(run_script, workdir):
    with pytest.raises(ValueError, match="lower --batch-size"):
        run_script("04_ppo_finetune", "--model", "tiny", "--taxo", "taxo.csv", "--merges", "merges.csv",
                   "--batch-size", 16, "--log", "ppo.log")
