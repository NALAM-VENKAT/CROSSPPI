"""Tests for predict_server.py using the real checkpoints and the real spreadsheet.

Only ESM-2 is replaced (with a synthetic protein graph), so these tests need no model download.
"""

import numpy as np
import pytest

from tests.conftest import make_protein


@pytest.fixture
def client(server_module):
    server_module.app.config["TESTING"] = True
    return server_module.app.test_client()


# ------------------------------------------------------------------ checkpoints


def test_both_checkpoints_load_into_the_model_architecture(server_module):
    # load_state_dict(strict) runs at import: a changed layer size would fail here.
    assert len(server_module.models) == 2
    assert all(not m.training for m in server_module.models)


def test_health_reports_loaded_models(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ok"
    assert body["models_loaded"] == 2


# ------------------------------------------------------------------ interpretation


@pytest.mark.parametrize(
    "pkd, label",
    [
        (4.99, "Weak / No Binding"),
        (5.0, "Moderate Binder"),
        (6.99, "Moderate Binder"),
        (7.0, "Strong Binder"),
        (8.99, "Strong Binder"),
        (9.0, "Very Strong Binder"),
        (12.0, "Very Strong Binder"),
    ],
)
def test_interpret_pkd_thresholds(server_module, pkd, label):
    assert server_module.interpret_pkd(pkd)["label"] == label


def test_interpret_pkd_converts_to_molar(server_module):
    assert float(server_module.interpret_pkd(9.0)["kd_molar"]) == pytest.approx(1e-9)
    assert float(server_module.interpret_pkd(6.0)["kd_molar"]) == pytest.approx(1e-6)


def test_unknown_residues_map_to_x(server_module):
    assert server_module.seq_to_nodes("AC?") == [[0], [1], [20]]


# ------------------------------------------------------------------ /predict validation


@pytest.mark.parametrize(
    "payload, fragment",
    [
        ({}, "Ligand sequence is required"),
        ({"ligand_seq": "ACDE"}, "Receptor sequence is required"),
        ({"ligand_seq": "ACD1", "receptor_seq": "ACDE"}, "invalid characters: 1"),
        ({"ligand_seq": "ACDE", "receptor_seq": "AC-B"}, "invalid characters: -, B"),
    ],
)
def test_predict_rejects_bad_input(client, payload, fragment):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert fragment in response.get_json()["error"]


def test_predict_normalises_case_and_whitespace(client, server_module, monkeypatch):
    seen = []

    def fake_graph(sequence):
        seen.append(sequence)
        return make_protein(len(sequence), seed=len(sequence))

    monkeypatch.setattr(server_module, "build_graph_data", fake_graph)
    response = client.post("/predict", json={"ligand_seq": " acdefghik ", "receptor_seq": "lmnpqrstvwy\n"})
    assert response.status_code == 200
    assert seen == ["ACDEFGHIK", "LMNPQRSTVWY"]


# ------------------------------------------------------------------ /predict end to end


def test_predict_end_to_end_with_real_checkpoints(client, server_module, monkeypatch):
    monkeypatch.setattr(server_module, "build_graph_data", lambda s: make_protein(len(s), seed=len(s)))
    payload = {"ligand_seq": "ACDEFGHIKLMNPQRSTVWY" * 2, "receptor_seq": "MKTAYIAKQR" * 4}

    first = client.post("/predict", json=payload)
    assert first.status_code == 200
    body = first.get_json()
    assert body["num_models"] == 2
    assert body["ligand_len"] == 40 and body["receptor_len"] == 40
    assert np.isfinite(body["pkd"]) and body["pkd_std"] >= 0
    assert body["interpretation"] in {
        "Very Strong Binder", "Strong Binder", "Moderate Binder", "Weak / No Binding",
    }

    # Inference is deterministic (dropout is off in eval mode).
    second = client.post("/predict", json=payload).get_json()
    assert second["pkd"] == body["pkd"]


def test_predict_truncates_to_400_residues(client, server_module, monkeypatch):
    lengths = []

    def fake_graph(sequence):
        graph = make_protein(min(len(sequence), server_module.MAX_SEQ_LEN), seed=1)
        lengths.append(graph.protein_len)
        return graph

    monkeypatch.setattr(server_module, "build_graph_data", fake_graph)
    response = client.post("/predict", json={"ligand_seq": "A" * 500, "receptor_seq": "G" * 30})
    assert response.status_code == 200
    # The reported length is the submitted length; the model input is capped at MAX_SEQ_LEN.
    assert response.get_json()["ligand_len"] == 500
    assert lengths[0] == server_module.MAX_SEQ_LEN


def test_predict_reports_server_errors_as_json(client, server_module, monkeypatch):
    def boom(_):
        raise RuntimeError("esm unavailable")

    monkeypatch.setattr(server_module, "build_graph_data", boom)
    response = client.post("/predict", json={"ligand_seq": "ACDE", "receptor_seq": "ACDE"})
    assert response.status_code == 500
    assert "esm unavailable" in response.get_json()["error"]


# ------------------------------------------------------------------ /dataset


def test_dataset_endpoint_serves_every_complex(client):
    response = client.get("/dataset")
    assert response.status_code == 200
    body = response.get_json()
    assert body["total"] == len(body["entries"]) == 6436
    first = body["entries"][0]
    assert {"id", "ligand_seq", "receptor_seq", "exp_pkd", "interpretation"} <= set(first)
    assert len(first["ligand_seq"]) <= 400 and len(first["receptor_seq"]) <= 400
