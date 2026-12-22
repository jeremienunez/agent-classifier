"""Steps 16 to 21: no entry may be lost between the taxonomy and the Excel workbooks."""

import numpy as np
import pandas as pd
import pytest

from common import sheet_name, unique_name

from .conftest import load_script


def read_book(path):
    return pd.read_excel(path, sheet_name=None)


def test_sheet_names_are_valid_and_distinct():
    used = set()
    long_title = "Sécurité (des) systèmes d'information / volet"
    names = [sheet_name(t, used) for t in (long_title + " A", long_title + " B", "Summary", "Vélo", "VÉLO", "?!")]
    assert len({n.lower() for n in names}) == len(names)
    assert all(0 < len(n) <= 31 for n in names)
    assert "summary" not in {n.lower() for n in names}
    assert unique_name("a", ["a", "a (2)"]) == "a (3)"


def test_two_themes_with_the_same_words_both_reach_the_workbook(run_script, tmp_path):
    labels = ["velo freins"] * 4 + ["jardin semis"] * 3
    pd.DataFrame([[x] for x in labels]).to_csv(tmp_path / "taxo.csv", index=False, header=False)
    # Two distant groups of the same label: k-means separates them, their keywords are identical
    np.save(tmp_path / "emb.npy", np.array([[0, 0]] * 2 + [[50, 0]] * 2 + [[0, 50]] * 3, dtype=np.float32))
    run_script("16_create_thematic_excel", "--taxo", "taxo.csv", "--emb", "emb.npy", "--n-themes", 3)
    book = read_book(tmp_path / "data/thematic_taxonomy.xlsx")
    summary = book.pop("Summary")
    assert summary["Count"].sum() == 7 and summary["Theme"].is_unique
    assert sorted(i for df in book.values() for i in df["label_id"]) == list(range(7))


@pytest.fixture
def themes(tmp_path):
    with pd.ExcelWriter(tmp_path / "themes.xlsx") as writer:
        pd.DataFrame({"Theme": ["Freins / velo", "Pneus / velo", "Semis"], "Count": [2, 1, 1]}).to_excel(
            writer, sheet_name="Summary", index=False)
        pd.DataFrame({"label_id": [0, 1], "label": ["a", "b"], "theme": "Freins / velo"}).to_excel(
            writer, sheet_name="Freins  velo", index=False)
        pd.DataFrame({"label_id": [2], "label": ["c"], "theme": "Pneus / velo"}).to_excel(
            writer, sheet_name="Pneus  velo", index=False)
        pd.DataFrame({"label_id": [3], "label": ["d"], "theme": "Semis"}).to_excel(
            writer, sheet_name="Semis", index=False)
    return tmp_path


def customize(run_script, workdir, mapping, reassignments=""):
    (workdir / "mapping.csv").write_text("old_theme,new_theme\n" + mapping)
    (workdir / "reassign.csv").write_text("label_id,label,old_theme,new_theme\n" + reassignments)
    run_script("17_customize_thematic_excel", "--input", "themes.xlsx", "--theme-mapping", "mapping.csv",
               "--reassignments", "reassign.csv", "--output", "custom.xlsx")
    book = read_book(workdir / "custom.xlsx")
    summary = book.pop("Summary").set_index("Theme")["Count"].to_dict()
    content = {df["theme"].iloc[0]: df["label_id"].tolist() for df in book.values()}
    assert summary == {theme: len(ids) for theme, ids in content.items()}
    return content


def test_themes_given_the_same_name_are_merged(run_script, themes):
    content = customize(run_script, themes, "Freins / velo,Velo\nPneus / velo,Velo\nSemis,Jardin\n")
    assert content == {"Velo": [0, 1, 2], "Jardin": [3]}


def test_an_entry_moves_to_an_existing_or_a_new_theme(run_script, themes):
    content = customize(run_script, themes, "Semis,Jardin\n",
                        "1,b,Freins / velo,Semis\n2,c,Pneus / velo,Atelier\n")
    assert content == {"Freins / velo": [0], "Jardin": [1, 3], "Atelier": [2]}


def test_a_reassignment_that_matches_nothing_is_reported(run_script, themes, capsys):
    content = customize(run_script, themes, "", "99,z,Semis,Atelier\n")
    assert content == {"Freins / velo": [0, 1], "Pneus / velo": [2], "Semis": [3]}
    assert "entry 99 is not in theme 'Semis'" in capsys.readouterr().out


LONG = "Réglementation du matériel roulant de type"


@pytest.fixture
def veille_book(run_script, tmp_path):
    pd.DataFrame({
        "TYPEDEVEILLE": [LONG + " vélo", LONG + " vélo", LONG + " remorque", None],
        "DOMAINE": ["Freinage", "Éclairage", "Attelage", "Divers"],
        "SOUSDOMAINE": ["Disques et plaquettes", "Feux avant", "Barre de traction", "Sécurité"],
    }).to_csv(tmp_path / "source.csv", index=False)
    run_script("19_group_by_veille_type", "--input", "source.csv", "--output", "veille.xlsx")
    return tmp_path / "veille.xlsx"


def test_long_or_missing_types_each_get_their_sheet(veille_book):
    book = read_book(veille_book)
    summary = book.pop("Summary").set_index("Type")
    assert summary["Count"].to_dict() == {LONG + " vélo": 2, LONG + " remorque": 1, "Unknown": 1}
    assert summary["QSE"].to_dict() == {LONG + " vélo": "No", LONG + " remorque": "No", "Unknown": "Yes"}
    assert set(book) == set(summary["Sheet"])
    assert book[summary["Sheet"][LONG + " remorque"]]["DOMAINE"].tolist() == ["Attelage"]


def test_a_new_article_gets_the_full_name_of_its_theme_and_type(run_script, veille_book, themes, monkeypatch):
    classify = load_script("21_classify_new_article")

    class LettersEncoder:
        def __init__(self, name):
            pass

        def encode(self, texts, **kwargs):
            return np.array([[t.lower().count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts], dtype=float)

    monkeypatch.setattr(classify, "SentenceTransformer", LettersEncoder)
    run_script("21_classify_new_article", "--text", "Une barre de traction pour attelage de remorque.",
               "--thematic-excel", "themes.xlsx", "--veille-excel", "veille.xlsx", "--output", "out/a.xlsx",
               "--viz", "out/a.png", module=classify)
    book = read_book(themes / "out/a.xlsx")
    assert set(book["Theme_Scores"]["theme"]) == {"Freins / velo", "Pneus / velo", "Semis"}
    assert set(book["Veille_Scores"]["veille_type"]) == {LONG + " vélo", LONG + " remorque", "Unknown"}
    assert book["Results"]["best_veille_type"].tolist() == [LONG + " remorque"]
    assert (themes / "out/a.png").stat().st_size > 0
