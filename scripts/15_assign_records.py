#!/usr/bin/env python3
# AI-Assisted (2025-04-18): Assign each record title to taxonomy labels using the agent classifier and embeddings.

"""15_assign_records.py — For each record title, compute features against taxonomy labels and assign the best match using the trained classifier. Export results to Excel."""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from tqdm import tqdm

from common import load_labels, merge_probabilities, normalize, unit_vectors
from encoders import load_encoder


# Add utility to sniff delimiter
def sniff_sep(file_path: str) -> str:
    """Detect delimiter by comparing tab and comma counts in the header line."""
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        header = f.readline()
    return '\t' if header.count('\t') > header.count(',') else ','


def main():
    parser = argparse.ArgumentParser(description="Assign each record to a taxonomy label.")
    parser.add_argument("--records", default="data/sorted_data.csv", help="Path to CSV of records with titles.")
    parser.add_argument("--title-col", default=0, help="Index or name of the title column in records CSV.")
    parser.add_argument("--taxo", default="data/taxo_raw.csv", help="Path to taxonomy CSV (labels).")
    parser.add_argument("--taxo-emb", default="data/embeddings.npy", help="Path to taxonomy embeddings numpy file.")
    parser.add_argument("--model", default="models/agent_classifier.joblib", help="Path to trained classifier model.")
    parser.add_argument("--emb-model", default="all-MiniLM-L6-v2", help="SentenceTransformer model for record embeddings, or 'hashing'. Must be the one used in step 02.")
    parser.add_argument("--output", default="data/record_classification.xlsx", help="Output Excel file path.")
    args = parser.parse_args()

    # Detect delimiter and load records
    sep = sniff_sep(args.records)
    df_rec = pd.read_csv(args.records, sep=sep, dtype=str, engine='python')
    # Determine title series
    if isinstance(args.title_col, str) and args.title_col in df_rec.columns:
        titles = df_rec[args.title_col].astype(str).tolist()
    else:
        idx = int(args.title_col)
        titles = df_rec.iloc[:, idx].astype(str).tolist()

    # Load taxonomy labels and embeddings
    taxo_labels = load_labels(args.taxo)
    taxo_norm = unit_vectors(np.load(args.taxo_emb))

    # Load classifier
    clf = joblib.load(args.model)

    # Taxonomy labels are normalized, so titles are compared in the same form
    norm_titles = [normalize(title) for title in titles]

    # Compute record embeddings
    model = load_encoder(args.emb_model)
    rec_norm = unit_vectors(model.encode(norm_titles, show_progress_bar=True, convert_to_numpy=True))

    # Iterate and assign
    results = []
    for i, title in enumerate(tqdm(norm_titles, desc="Classifying records")):
        probs, _, _ = merge_probabilities(clf, title, rec_norm[i], taxo_labels, taxo_norm)
        best_j = int(np.argmax(probs))
        best_prob = float(probs[best_j])
        # Append result
        results.append({
            **df_rec.iloc[i].to_dict(),
            'assigned_taxo_id': best_j,
            'assigned_taxo_label': taxo_labels[best_j],
            'merge_probability': best_prob
        })

    # Create DataFrame
    df_out = pd.DataFrame(results)

    # Export to Excel
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        df_out.to_excel(writer, sheet_name='RecordClassification', index=False)

    print(f"[assign_records] wrote classification for {len(df_out)} records to {out_path}")

if __name__ == '__main__':
    main() 