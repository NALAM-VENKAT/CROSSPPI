"""End-to-end check of the preprocessing pipeline with ESM-2 stubbed out.

contact_map.py and embedding.py are run as scripts on a few real rows of the spreadsheet,
then ``Protein_dataset`` builds the training data from what they wrote. This verifies that the
three pieces agree on file names, folders and shapes, and that ``--chain`` works.
"""

import os
import runpy
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHEET = os.path.join(ROOT, "data", "PPB-Affinity-Modified(pkd).xlsx")


class FakeAlphabet:
    def get_batch_converter(self):
        def convert(batch):
            (_, sequence), = batch
            # BOS + residues + EOS, like the real converter.
            return None, None, torch.zeros(1, len(sequence) + 2, dtype=torch.long)
        return convert


class FakeESM:
    """Returns deterministic outputs of the right shapes for any tokenised sequence."""

    def eval(self):
        return self

    def to(self, _device):
        return self

    def __call__(self, tokens, repr_layers=(12,), return_contacts=False):
        length = tokens.shape[1] - 2
        generator = torch.Generator().manual_seed(length)
        out = {"representations": {12: torch.randn(1, length + 2, 480, generator=generator)}}
        if return_contacts:
            contacts = torch.rand(length, length, generator=generator)
            out["contacts"] = ((contacts + contacts.T) / 2).unsqueeze(0)
        return out


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A scratch repository root holding five short complexes from the real spreadsheet."""
    sheet = pd.read_excel(SHEET)
    short = sheet[(sheet["Ligand Chains"].str.len().between(10, 40))
                  & (sheet["Receptor Chains"].str.len().between(10, 40))
                  & sheet["Ligand Chains"].str.fullmatch(r"[A-Z]+")
                  & sheet["Receptor Chains"].str.fullmatch(r"[A-Z]+")].head(5)
    assert len(short) == 5
    (tmp_path / "data").mkdir()
    short.to_excel(tmp_path / "data" / "PPB-Affinity-Modified(pkd).xlsx", index=False)

    stub = types.ModuleType("esm")
    stub.pretrained = types.SimpleNamespace(esm2_t12_35M_UR50D=lambda: (FakeESM(), FakeAlphabet()))
    monkeypatch.setitem(sys.modules, "esm", stub)
    monkeypatch.chdir(tmp_path)
    return tmp_path, short


def run_script(name, *args):
    argv = [name] + list(args)
    old = sys.argv
    sys.argv = argv
    try:
        runpy.run_path(os.path.join(ROOT, name), run_name="__main__")
    finally:
        sys.argv = old


def count(path):
    return len(os.listdir(path)) if os.path.isdir(path) else 0


def test_default_run_produces_inputs_for_both_chains(workspace):
    root, short = workspace
    run_script("contact_map.py")
    run_script("embedding.py")
    for folder in ("contact_maps_ligands", "contact_maps_receptor", "embeddings_ligands", "embeddings_receptor"):
        assert count(root / "data" / folder) == 5, folder


def test_chain_option_limits_the_run(workspace):
    root, _ = workspace
    run_script("contact_map.py", "--chain", "receptor")
    run_script("embedding.py", "--chain", "ligands")
    assert count(root / "data" / "contact_maps_receptor") == 5
    assert count(root / "data" / "contact_maps_ligands") == 0
    assert count(root / "data" / "embeddings_ligands") == 5
    assert count(root / "data" / "embeddings_receptor") == 0


def test_training_dataset_builds_from_the_generated_files(workspace):
    _, short = workspace
    run_script("contact_map.py")
    run_script("embedding.py")

    sys.path.insert(0, ROOT)
    from data.protein_dataset import Protein_dataset

    ligands = Protein_dataset("ligands")
    receptors = Protein_dataset("receptor")
    assert len(ligands) == len(receptors) == 5

    for index, (_, row) in enumerate(short.iterrows()):
        for dataset, column in ((ligands, "Ligand Chains"), (receptors, "Receptor Chains")):
            item = dataset[index]
            length = len(row[column])
            assert item.protein_len == length
            assert item.x.shape == (length, 1)
            assert item.emb.shape == (length, 480)
            assert float(item.y) == pytest.approx(float(row["KD(M)"]), abs=1e-5)
            edges = item.edge_index
            if edges.numel():
                assert int(edges.max()) < length
                assert not (edges[0] == edges[1]).any()  # no self loops
    # Contact maps are symmetrised, so every edge has its reverse.
    edges = ligands[0].edge_index.t().tolist()
    assert all([b, a] in edges for a, b in edges)
