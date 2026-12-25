"""Shape and behaviour checks for the two model modules, on synthetic proteins."""

import pytest
import torch
from torch_geometric.data import Batch

from model import Protein_feature_extraction, cross_attention
from tests.conftest import make_protein

HIDDEN = 128
CPU = torch.device("cpu")


def test_feature_extraction_shapes_for_a_batch_with_padding():
    batch = Batch.from_data_list([make_protein(30, seed=1), make_protein(45, seed=2)])
    extractor = Protein_feature_extraction(HIDDEN).eval()
    with torch.no_grad():
        seq, graph, mask_seq, mask_graph, seq_pooled, graph_pooled = extractor(batch, CPU)

    longest = 45
    assert seq.shape == (2, longest, HIDDEN)
    assert graph.shape == (2, longest, HIDDEN)
    assert mask_seq.shape == mask_graph.shape == (2, longest)
    assert seq_pooled.shape == graph_pooled.shape == (2, HIDDEN)
    # The shorter protein is padded: 30 real residues, 15 masked.
    assert mask_seq[0].sum().item() == 30
    assert mask_seq[1].sum().item() == 45


def test_feature_extraction_handles_a_graph_with_no_edges():
    protein = make_protein(20, seed=3, edge_prob=0.0)
    assert protein.edge_index.numel() == 0
    extractor = Protein_feature_extraction(HIDDEN).eval()
    with torch.no_grad():
        outputs = extractor(Batch.from_data_list([protein]), CPU)
    assert all(torch.isfinite(t).all() for t in outputs)


def test_cross_attention_returns_one_output_per_layer(protein_pair):
    ligand, receptor = protein_pair
    extractor_l = Protein_feature_extraction(HIDDEN).eval()
    extractor_r = Protein_feature_extraction(HIDDEN).eval()
    fusion = cross_attention(HIDDEN).eval()
    with torch.no_grad():
        l_seq, l_graph, l_ms, l_mg, _, _ = extractor_l(ligand, CPU)
        r_seq, r_graph, r_ms, r_mg, _, _ = extractor_r(receptor, CPU)
        layers, _ = fusion([l_seq, l_graph, r_seq, r_graph], [l_ms, l_mg, r_ms, r_mg], CPU)

    assert len(layers) == 4  # four cross-fusion layers
    out_ligand, out_receptor = layers[-1]
    # Sequence and graph tokens are concatenated, so each side has 2 * longest-protein-length tokens.
    assert out_ligand.shape == (1, 2 * 37, HIDDEN)
    assert out_receptor.shape == (1, 2 * 52, HIDDEN)
    assert torch.isfinite(out_ligand).all() and torch.isfinite(out_receptor).all()


def _alone_and_batched():
    short = make_protein(25, seed=5)
    long_ = make_protein(60, seed=6)
    extractor = Protein_feature_extraction(HIDDEN).eval()
    with torch.no_grad():
        alone = extractor(Batch.from_data_list([short]), CPU)
        together = extractor(Batch.from_data_list([short, long_]), CPU)
    return alone, together


def test_graph_embedding_does_not_depend_on_batch_padding():
    alone, together = _alone_and_batched()
    # Output index 5 is the graph-level embedding (global mean pool over real residues only).
    assert torch.allclose(alone[5][0], together[5][0], atol=1e-5)


def test_sequence_embedding_is_averaged_over_padded_length():
    """Documents current behaviour: the pooled sequence embedding divides by the padded length.

    ``emb_seq = (out * mask).mean(dim=1)`` averages over the longest protein in the batch, not
    over each protein's own residue count, so a protein batched with a longer one is scaled by
    ``len / max_len``. Training uses batch size 2 and the prediction server uses batches of one,
    so the two see this scale differently. Changing it would change every saved prediction and
    require retraining; if you do change it, update this test and the README limitations.
    """
    alone, together = _alone_and_batched()
    ratio = together[4][0] / alone[4][0]
    assert torch.allclose(ratio, torch.full_like(ratio, 25 / 60), atol=1e-3)


def test_hidden_size_must_divide_by_attention_heads():
    with pytest.raises(ValueError):
        cross_attention(130)  # 4 heads do not divide 130
