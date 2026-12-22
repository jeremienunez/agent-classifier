#!/usr/bin/env python3
# AI-Assisted (2025-04-18): Customize thematic Excel workbook.

"""17_customize_thematic_excel.py — Customize the automatically generated thematic Excel with better names and manual reassignments."""
import argparse
import pandas as pd
from pathlib import Path

from common import SUMMARY_SHEET, sheet_name


def customize_themes(sheets, theme_mapping, reassignments):
    """Return {theme: entries} after renaming the themes, then moving the reassigned entries.

    *sheets* holds one table (label_id, label, theme) per original theme. Themes given the same new
    name are merged. A reassignment names the original theme of the entry and where it has to go.
    """
    entries = pd.concat(sheets, ignore_index=True)
    original_theme = entries['theme']
    entries['theme'] = original_theme.map(lambda name: theme_mapping.get(name, name))

    for row in reassignments.itertuples(index=False):
        selected = (entries['label_id'] == row.label_id) & (original_theme == row.old_theme)
        if not selected.any():
            print(f"[customize_thematic] Warning: entry {row.label_id} is not in theme '{row.old_theme}', reassignment ignored.")
            continue
        entries.loc[selected, 'theme'] = theme_mapping.get(row.new_theme, row.new_theme)

    return {
        theme: group.sort_values('label').reset_index(drop=True)
        for theme, group in entries.groupby('theme', sort=False)
    }


def main():
    parser = argparse.ArgumentParser(description="Customize thematic Excel workbook.")
    parser.add_argument(
        "--input", default="data/thematic_taxonomy.xlsx",
        help="Path to the input thematic Excel workbook."
    )
    parser.add_argument(
        "--theme-mapping", default="data/theme_mapping.csv",
        help="Path to CSV with old_theme,new_theme mapping for renaming."
    )
    parser.add_argument(
        "--reassignments", default="data/reassignments.csv",
        help="Path to CSV with label_id,old_theme,new_theme for manual reassignments."
    )
    parser.add_argument(
        "--output", default="data/thematic_taxonomy_custom.xlsx",
        help="Path to output customized Excel workbook."
    )
    args = parser.parse_args()

    # Check if mapping file exists, create template if not
    mapping_path = Path(args.theme_mapping)
    if not mapping_path.exists():
        print(f"[customize_thematic] Creating template theme mapping file: {mapping_path}")
        
        # Load Excel to get current theme names
        xls = pd.ExcelFile(args.input)
        summary = pd.read_excel(xls, 'Summary')
        themes = summary['Theme'].tolist()
        
        # Create mapping template (old_name -> suggested_new_name)
        mapping_df = pd.DataFrame({
            'old_theme': themes,
            'new_theme': themes  # Start with same names, user can edit
        })
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        mapping_df.to_csv(mapping_path, index=False)
        print(f"[customize_thematic] Please edit {mapping_path} to define your preferred theme names.")
        print(f"[customize_thematic] Then run this script again.")
        return

    # Check if reassignment file exists, create template if not
    reassign_path = Path(args.reassignments)
    if not reassign_path.exists():
        print(f"[customize_thematic] Creating template reassignments file: {reassign_path}")
        
        # Create empty reassignment template
        reassign_df = pd.DataFrame(columns=['label_id', 'label', 'old_theme', 'new_theme'])
        reassign_path.parent.mkdir(parents=True, exist_ok=True)
        reassign_df.to_csv(reassign_path, index=False)
        print(f"[customize_thematic] If needed, edit {reassign_path} to manually reassign specific entries.")
        print(f"[customize_thematic] Format: label_id,label,old_theme,new_theme")
        print(f"[customize_thematic] Then run this script again.")
        
    # Load mapping and reassignment files
    mapping_df = pd.read_csv(mapping_path, dtype=str)
    mapping_df['new_theme'] = mapping_df['new_theme'].fillna(mapping_df['old_theme'])
    theme_mapping = dict(zip(mapping_df['old_theme'], mapping_df['new_theme']))
    reassign_df = pd.read_csv(reassign_path)

    # Load the theme sheets
    xls = pd.ExcelFile(args.input)
    sheets = [pd.read_excel(xls, name) for name in xls.sheet_names if name != SUMMARY_SHEET]
    themes = customize_themes(sheets, theme_mapping, reassign_df)

    # Create a new Excel file with renamed sheets and reassigned entries
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    used_sheets = set()
    sheet_names = {theme: sheet_name(theme, used_sheets) for theme in themes}
    summary_df = pd.DataFrame([
        {
            'Theme': theme,
            'Count': len(df),
            'Examples': ', '.join(df['label'].head(3).astype(str)),
            'Sheet': sheet_names[theme]
        }
        for theme, df in themes.items()
    ])

    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        summary_df.to_excel(writer, sheet_name=SUMMARY_SHEET, index=False)
        for theme, df in themes.items():
            df.to_excel(writer, sheet_name=sheet_names[theme], index=False)

    print(f"[customize_thematic] Successfully customized thematic Excel at {output_path}")
    renamed = sum(old != new for old, new in theme_mapping.items())
    print(f"[customize_thematic] Applied {renamed} theme name changes")
    print(f"[customize_thematic] Read {len(reassign_df)} manual reassignments")

if __name__ == '__main__':
    main() 