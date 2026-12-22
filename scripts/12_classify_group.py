#!/usr/bin/env python3
# AI-Assisted (2025-04-18): Group taxonomy labels around a seed subject using the agent classifier.

"""12_classify_group.py — Use trained classifier to group taxonomy labels by merge probability with a seed subject."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from common import find_subject, jw_sim, load_labels, merge_probabilities, normalize, unit_vectors


def main():
    parser = argparse.ArgumentParser(description="Group taxonomy labels by classifier around a seed subject.")
    parser.add_argument("--taxo", default="data/taxo_raw.csv", help="Path to taxonomy CSV (raw labels).")
    parser.add_argument("--emb", default="data/embeddings.npy", help="Path to embeddings numpy file.")
    parser.add_argument("--model", default="models/agent_classifier.joblib", help="Path to trained classifier model.")
    parser.add_argument("--subject", required=True, help="Seed taxonomy label to group around.")
    parser.add_argument("--output", default="data/classifier_group.csv", help="Path to write grouped CSV.")
    parser.add_argument("--prob-threshold", type=float, default=0.5, help="Probability threshold for inclusion.")
    args = parser.parse_args()

    # Load data
    labels = load_labels(args.taxo)
    embs = np.load(args.emb)

    seed_idx = find_subject(args.subject, labels)
    if seed_idx is None:
        # fallback: find label with highest lexical similarity
        sims = [jw_sim(normalize(args.subject), normalize(lbl)) for lbl in labels]
        seed_idx = int(np.argmax(sims))
        best = labels[seed_idx]
        print(f"Warning: exact match not found. Using closest label '{best}' (JW={sims[seed_idx]:.3f}) as seed.")

    # Prepare classifier
    clf = joblib.load(args.model)

    # Compute features and predictions for all labels at once
    embs_norm = unit_vectors(embs)
    probs, lexical, cosine = merge_probabilities(clf, labels[seed_idx], embs_norm[seed_idx], labels, embs_norm)
    rows = [
        {
            'seed_id': seed_idx,
            'seed_label': labels[seed_idx],
            'member_id': idx,
            'member_label': lbl,
            'lexical_similarity': lexical[idx],
            'cosine_similarity': cosine[idx],
            'merge_probability': probs[idx],
            'include': bool(probs[idx] >= args.prob_threshold)
        }
        for idx, lbl in enumerate(labels)
    ]

    df_out = pd.DataFrame(rows)
    # Filter included
    df_incl = df_out[df_out['include']].sort_values(by='merge_probability', ascending=False)

    # Ensure output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_incl.to_csv(out_path, index=False)
    print(f"[classifier_group] wrote {len(df_incl)} labels grouped around '{labels[seed_idx]}' to {out_path}")

if __name__ == '__main__':
    main() 