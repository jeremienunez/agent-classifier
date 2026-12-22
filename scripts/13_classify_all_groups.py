#!/usr/bin/env python3
# AI-Assisted (2025-04-18): Group taxonomy labels for all canonical seeds using the agent classifier.

"""13_classify_all_groups.py — For each canonical group seed, use the trained classifier to group taxonomy labels and output a combined CSV."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm

from common import load_labels, merge_probabilities, unit_vectors


def main():
    parser = argparse.ArgumentParser(description="Group taxonomy labels for all canonical seeds using classifier.")
    parser.add_argument("--taxo", default="data/taxo_raw.csv", help="Path to taxonomy CSV (raw labels).")
    parser.add_argument("--emb", default="data/embeddings.npy", help="Path to embeddings numpy file.")
    parser.add_argument("--merges", default="data/merge_pairs.csv", help="Path to merge pairs CSV (source->target).")
    parser.add_argument("--model", default="models/agent_classifier.joblib", help="Path to trained classifier model.")
    parser.add_argument("--prob-threshold", type=float, default=0.5, help="Probability threshold for inclusion.")
    parser.add_argument("--output", default="data/classifier_all_groups.csv", help="Path to write combined groups CSV.")
    args = parser.parse_args()

    # Load taxonomy and embeddings
    labels = load_labels(args.taxo)
    embs = np.load(args.emb)

    # Load merge pairs to identify unique seeds (targets)
    df_merges = pd.read_csv(args.merges)
    seeds = sorted(df_merges['target_id'].unique().tolist())

    # Prepare classifier model
    clf = joblib.load(args.model)

    # Normalize embeddings for cosine
    embs_norm = unit_vectors(embs)

    rows = []
    # Iterate over each canonical seed with a progress bar
    for seed_idx in tqdm(seeds, desc="Processing seeds"):
        seed_label = labels[seed_idx]
        # Print current seed group being processed for visibility
        print(f"[classifier_all_groups] Processing seed_id={seed_idx}, seed_label='{seed_label}'")
        # Compute features and predictions for all labels at once
        probs, lexical, cosine = merge_probabilities(clf, seed_label, embs_norm[seed_idx], labels, embs_norm)
        for idx in np.where(probs >= args.prob_threshold)[0]:
            rows.append({
                'seed_id': seed_idx,
                'seed_label': seed_label,
                'member_id': idx,
                'member_label': labels[idx],
                'lexical_similarity': lexical[idx],
                'cosine_similarity': cosine[idx],
                'merge_probability': probs[idx]
            })

    # Create DataFrame and sort by seed and probability
    df_out = pd.DataFrame(rows, columns=[
        'seed_id', 'seed_label', 'member_id', 'member_label',
        'lexical_similarity', 'cosine_similarity', 'merge_probability'
    ])
    df_out = df_out.sort_values(by=['seed_id', 'merge_probability'], ascending=[True, False])

    # Ensure output dir exists
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save CSV
    df_out.to_csv(out_path, index=False)
    print(f"[classifier_all_groups] wrote {len(df_out)} grouped labels across {len(seeds)} seeds to {out_path}")


if __name__ == '__main__':
    main() 