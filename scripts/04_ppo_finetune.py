# AI-Assisted (2025-04-18): initial PPO fine-tuning script for taxonomy merge preferences.
# Review focus: device management, reward design, logging.

"""04_ppo_finetune.py — Fine-tune LLM via PPO on taxonomy merge preferences.

This script reads:
  - `data/taxo_raw.csv`: original taxonomy labels.
  - `data/merge_pairs.csv`: merge pairs (source_id, target_id).
It creates a PPO training dataset where the model learns to prefer correct merges over negative samples.

Usage:
    python scripts/04_ppo_finetune.py \
      --model google/gemma-2b-it \
      --batch-size 4 \
      --learning-rate 1e-5 \
      --epochs 3 \
      --output-dir models/ppo_finetuned \
      [--dry-run]

Experimental: the reward only checks whether the answer starts with "yes" or not. No other step
uses the fine-tuned model.
"""

import argparse
import logging
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead

from common import load_labels, sample_negative_pairs


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_merge_pairs(path: Path) -> List[Tuple[int, int]]:
    """Load merge pairs (source_id, target_id) for positive examples."""
    df = pd.read_csv(path)
    return list(zip(df.source_id.astype(int), df.target_id.astype(int)))


def build_examples(labels: List[str], merge_pairs: List[Tuple[int, int]], seed: int = 42) -> List[Tuple[str, bool]]:
    """Return shuffled (prompt, should merge) examples: the merge pairs and as many pairs that must not merge."""
    negatives = sample_negative_pairs(len(labels), merge_pairs, len(merge_pairs), seed)
    examples = [
        (f"Should '{labels[src]}' be merged into '{labels[tgt]}'? Answer 'Yes' or 'No'.", merge)
        for pairs, merge in ((merge_pairs, True), (negatives, False))
        for src, tgt in pairs
    ]
    random.Random(seed).shuffle(examples)
    return examples


def compute_reward(response: str, is_positive: bool) -> float:
    """Compute reward based on model response and expected outcome."""
    resp = response.strip().lower()
    correct = resp.startswith("yes")
    return 1.0 if (correct and is_positive) or (not correct and not is_positive) else -1.0


def model_weights(model) -> dict:
    """Weights of a value-head model, by part: trl's own state_dict() cannot be loaded back into the model."""
    return {"pretrained_model": model.pretrained_model.state_dict(), "v_head": model.v_head.state_dict()}


def load_model_weights(model, weights: dict) -> None:
    model.pretrained_model.load_state_dict(weights["pretrained_model"])
    model.v_head.load_state_dict(weights["v_head"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune LLM via PPO on taxonomy merge preferences.")
    parser.add_argument("--model", default="google/gemma-2b-it", help="HuggingFace model name.")
    parser.add_argument("--taxo", type=Path, default=Path("data/taxo_raw.csv"), help="Normalised taxonomy CSV.")
    parser.add_argument("--merges", type=Path, default=Path("data/merge_pairs.csv"), help="Merge pairs CSV.")
    parser.add_argument("--log", type=Path, default=Path("logs/ppo_finetuning.log"), help="Training log file.")
    parser.add_argument("--batch-size", type=int, default=4, help="PPO batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="PPO learning rate.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--max-new-tokens", type=int, default=8, help="Length of the generated answers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", type=Path, default=Path("models/ppo_finetuned"), help="Where to save the fine-tuned model.")
    parser.add_argument("--dry-run", action="store_true", help="Print settings and exit.")
    parser.add_argument("--resume-from", type=str, help="Path to PPO checkpoint to resume training from.")
    args = parser.parse_args()

    if args.dry_run:
        print(vars(args))
        return

    # Prepare checkpoint resume
    start_epoch = 0

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Logging
    log_path = args.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Starting PPO fine-tuning on device={device}")

    # Load tokenizer and models with value heads required by PPO
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # answers are generated after the prompt

    base_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )

    base_model.config.pad_token_id = tokenizer.pad_token_id

    # PPO setup
    ppo_config = PPOConfig(
        model_name=args.model,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        ppo_epochs=1,
        mini_batch_size=args.batch_size
    )
    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=base_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
    )

    # Resume training from checkpoint if provided
    if args.resume_from:
        checkpoint = torch.load(args.resume_from, map_location=device)
        load_model_weights(base_model, checkpoint["model"])
        load_model_weights(ref_model, checkpoint["ref_model"])
        ppo_trainer.optimizer.load_state_dict(checkpoint["optimizer"])  # type: ignore
        start_epoch = checkpoint["epoch"] + 1  # type: ignore
        logging.getLogger(__name__).info(f"Resuming PPO from epoch {start_epoch}")

    # Data loading
    examples = build_examples(load_labels(args.taxo), load_merge_pairs(args.merges), args.seed)
    steps = len(examples) // args.batch_size  # PPOTrainer.step only takes full batches
    if steps == 0:
        raise ValueError(f"{len(examples)} examples are not enough for one batch of {args.batch_size}: lower --batch-size.")

    # Ensure models on correct device
    base_model.to(device)
    ref_model.to(device)

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        logger.info(f"Epoch {epoch+1}/{args.epochs}")
        for step in range(steps):
            batch = examples[step * args.batch_size : (step + 1) * args.batch_size]
            # trl takes one 1-D tensor per prompt and pads them itself
            queries = [
                tokenizer(prompt, truncation=True, return_tensors="pt").input_ids[0].to(device) for prompt, _ in batch
            ]
            answers = ppo_trainer.generate(
                queries,
                batch_size=args.batch_size,
                return_prompt=False,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
            responses = tokenizer.batch_decode(answers, skip_special_tokens=True)
            rewards = [compute_reward(resp, is_positive=merge) for resp, (_, merge) in zip(responses, batch)]

            # PPO optimization step
            stats = ppo_trainer.step(queries, answers, [torch.tensor(reward, device=device) for reward in rewards])
            logger.info(
                f"Step {epoch * steps + step}: reward mean={sum(rewards)/len(rewards):.3f}, "
                f"loss={float(stats['ppo/loss/total']):.4f}"
            )

        # Save checkpoint after each epoch
        ckpt_dir = args.output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save({
            "epoch": epoch,
            "model": model_weights(base_model),
            "ref_model": model_weights(ref_model),
            "optimizer": ppo_trainer.optimizer.state_dict(),
        }, ckpt_path)
        logger.info(f"Saved PPO checkpoint to {ckpt_path}")

    # Save
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info(f"PPO fine-tuning complete. Model saved to {args.output_dir}")


if __name__ == "__main__":
    main() 