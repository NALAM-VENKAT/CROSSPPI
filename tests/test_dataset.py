"""Sanity checks on the bundled PPB-Affinity spreadsheet and the amino-acid encoding."""

import pandas as pd
import pytest

from data.protein_dataset import char_to_one_hot

SHEET = "data/PPB-Affinity-Modified(pkd).xlsx"
REQUIRED = ["Complex ID", "PDB", "Ligand Chains", "Receptor Chains", "KD(M)"]
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYX")


@pytest.fixture(scope="module")
def sheet():
    return pd.read_excel(SHEET)


def test_required_columns_are_present(sheet):
    assert set(REQUIRED) <= set(sheet.columns)


def test_dataset_size(sheet):
    assert len(sheet) == 6436
    assert sheet["Complex ID"].is_unique


def test_no_missing_values_in_used_columns(sheet):
    assert not sheet[REQUIRED].isna().any().any()


def test_sequences_use_the_expected_alphabet(sheet):
    """Known irregularities, kept visible here: ten 4CPA rows use the residue code Z
    (the encoder maps it to X) and one PDBbind row has the text "Not Found" instead of a
    sequence (ESM-2 cannot tokenise it, so contact_map.py skips it)."""
    irregular = []
    for column in ("Ligand Chains", "Receptor Chains"):
        for index, sequence in sheet[column].astype(str).items():
            if not set(sequence) <= AMINO_ACIDS:
                irregular.append((index, column, sequence))
    texts = [seq for _, _, seq in irregular if seq == "Not Found"]
    z_codes = [seq for _, _, seq in irregular if seq != "Not Found"]
    assert len(texts) == 2  # ligand and receptor of the same row
    assert len(z_codes) == 10 and all(set(seq) - AMINO_ACIDS == {"Z"} for seq in z_codes)
    assert len({index for index, _, _ in irregular}) == 11


def test_many_rows_share_a_pdb_entry(sheet):
    """Rows are not independent: SKEMPI contributes many point mutants of the same complex.
    A random row-level split therefore puts near-duplicates on both sides (see README)."""
    assert sheet["PDB"].nunique() == 1600
    assert sheet.groupby("PDB").size().max() > 50


def test_target_column_holds_pkd_values(sheet):
    # The column is called KD(M) but stores pKD = -log10(KD).
    pkd = sheet["KD(M)"].astype(float)
    assert 1 < pkd.min() and pkd.max() < 16
    assert 7 < pkd.mean() < 8.5


def test_char_to_one_hot_maps_unknowns_to_x():
    assert char_to_one_hot("A") == [0]
    assert char_to_one_hot("Y") == [19]
    assert char_to_one_hot("Z") == [20]
