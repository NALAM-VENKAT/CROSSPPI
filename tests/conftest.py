"""Shared test setup.

The scripts in this repository use paths relative to the repository root
(``save/...``, ``data/...``), so the tests run from there and put it on ``sys.path``.
Tests never download ESM-2: protein graphs are built synthetically instead.
"""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.data import Batch, Data  # noqa: E402

ESM_DIM = 480  # per-residue embedding size of esm2_t12_35M_UR50D


def make_protein(length, seed=0, edge_prob=0.05):
    """A synthetic protein graph with the same fields the real pipeline produces."""
    generator = torch.Generator().manual_seed(seed)
    residues = torch.randint(0, 21, (length, 1), generator=generator).float()
    adjacency = (torch.rand(length, length, generator=generator) < edge_prob)
    adjacency = adjacency | adjacency.T
    adjacency.fill_diagonal_(False)
    edge_index = adjacency.nonzero().t().contiguous()
    embedding = torch.randn(length, ESM_DIM, generator=generator)
    return Data(x=residues, edge_index=edge_index, emb=embedding, protein_len=length)


@pytest.fixture
def protein_pair():
    """A ligand and a receptor of different lengths, each as a batch of one."""
    return (
        Batch.from_data_list([make_protein(37, seed=1)]),
        Batch.from_data_list([make_protein(52, seed=2)]),
    )


@pytest.fixture(scope="session")
def server_module():
    """predict_server.py loads both checkpoints when it is imported."""
    pytest.importorskip("flask")
    pytest.importorskip("flask_cors")
    import importlib

    return importlib.import_module("predict_server")
