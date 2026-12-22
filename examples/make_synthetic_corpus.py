#!/usr/bin/env python3
"""make_synthetic_corpus.py — Write a small invented corpus to try the pipeline on.

Everything here is made up for the demonstration: no entry, title or article comes from a real
source. Each type of watch starts with "Exemple" so that the files cannot be taken for real data.

Files written:
  corpus_synthetique.tsv     taxonomy, one row per entry, every entry typed twice
  articles_synthetiques.csv  article titles, with the type of watch each one should get
  article_synthetique.txt    one short article, about bicycle brakes
"""
import argparse
import csv
from pathlib import Path

COLUMNS = ["TYPEDEVEILLE", "THEMATIQUE", "SECTION", "DOMAINE", "SOUSDOMAINE", "ENRICHISSEMENT"]

# type of watch -> theme -> section -> field -> subfields
TAXONOMY = {
    "Exemple vélo (atelier)": {
        "Freinage du vélo": {
            "Entretien des freins": {
                "Freins à disque": ["Plaquettes de frein", "Purge du liquide de frein", "Étrier de frein"],
                "Freins sur jante": ["Patins de frein", "Câble de frein", "Levier de frein"],
            },
        },
        "Roues du vélo": {
            "Montage des roues": {
                "Pneus de vélo": ["Pression des pneus", "Crevaison et chambre à air"],
                "Rayons de roue": ["Tension des rayons", "Dévoilage de la roue"],
            },
        },
    },
    "Exemple jardin (potager)": {
        "Semis du potager": {
            "Calendrier des semis": {
                "Semis de printemps": ["Semis de tomates", "Semis de carottes", "Semis de salades"],
                "Semis d'automne": ["Semis de fèves", "Semis d'épinards"],
            },
        },
        "Arrosage du jardin": {
            "Économie d'eau au jardin": {
                "Récupération de pluie": ["Cuve de pluie", "Gouttière du jardin"],
                "Paillage du jardin": ["Paillage de paille", "Paillage de feuilles"],
            },
        },
    },
    "Exemple bibliothèque (lecture)": {
        "Prêt de livres": {
            "Règles du prêt": {
                "Durée du prêt": ["Prolongation du prêt", "Retard de retour des livres"],
                "Inscription des lecteurs": ["Carte de lecteur", "Lecteurs de moins de douze ans"],
            },
        },
        "Conservation des livres": {
            "Réparation des livres": {
                "Reliure des livres": ["Couture de la reliure", "Colle de reliure"],
                "Sécurité des rayonnages": ["Charge des étagères de livres", "Fixation des étagères de livres"],
            },
        },
    },
}

# The corpus plays two taxonomies put together: the second one repeats every entry, in capitals or
# with one of these spellings. The pipeline has to find these pairs and no other.
SPELLING_VARIANTS = {
    "Purge du liquide de frein": "Purge du liquide de freins",
    "Patins de frein": "Patin de frein",
    "Semis de carottes": "Semis de carotte",
    "Cuve de pluie": "Cuves de pluie",
    "Prolongation du prêt": "Prolongations du prêt",
    "Colle de reliure": "Colles de reliure",
}

ARTICLES = [
    ("Changer les plaquettes de frein à disque de son vélo", "Exemple vélo (atelier)"),
    ("Quelle pression pour les pneus de vélo en hiver ?", "Exemple vélo (atelier)"),
    ("Régler la tension des rayons d'une roue de vélo", "Exemple vélo (atelier)"),
    ("Réussir ses semis de tomates au printemps", "Exemple jardin (potager)"),
    ("Installer une cuve de pluie au jardin", "Exemple jardin (potager)"),
    ("Paillage de feuilles : garder l'eau au jardin", "Exemple jardin (potager)"),
    ("Livres rendus en retard : prolongation du prêt", "Exemple bibliothèque (lecture)"),
    ("Refaire la couture de la reliure d'un livre ancien", "Exemple bibliothèque (lecture)"),
    ("Une carte de lecteur dès l'inscription", "Exemple bibliothèque (lecture)"),
]

ARTICLE = """Texte inventé pour la démonstration.
Les freins à disque du vélo demandent un entretien régulier. Les plaquettes de frein s'usent et se
remplacent en quelques minutes. La purge du liquide de frein se fait une fois par an. Un étrier de
frein mal centré frotte contre le disque.
"""


def taxonomy_rows():
    rows = [
        [veille, theme, section, field, subfield]
        for veille, themes in TAXONOMY.items()
        for theme, sections in themes.items()
        for section, fields in sections.items()
        for field, subfields in fields.items()
        for subfield in subfields
    ]
    return rows + [row[:-1] + [SPELLING_VARIANTS.get(row[-1], row[-1].upper())] for row in rows]


def write_corpus(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "corpus_synthetique.tsv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(COLUMNS)
        for i, row in enumerate(taxonomy_rows()):
            is_match = "true" if i % 2 else "false"
            writer.writerow(row + [f'{{isMatch: {is_match}, comment: "donnée synthétique"}}'])
    with open(directory / "articles_synthetiques.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["titre", "type_attendu"])
        writer.writerows(ARTICLES)
    (directory / "article_synthetique.txt").write_text(ARTICLE, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Write a small synthetic corpus to try the pipeline on.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo/source"), help="Where to write the files.")
    args = parser.parse_args()
    write_corpus(args.output_dir)
    print(f"[synthetic_corpus] wrote {len(taxonomy_rows())} invented entries and {len(ARTICLES)} titles to {args.output_dir}")


if __name__ == "__main__":
    main()
