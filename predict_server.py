"""
CrossPPI Prediction Server
Flask REST API — loads both trained checkpoints and averages predictions.

Usage:
    python predict_server.py

Then open website/index.html in your browser and use the Predict section.
"""

import os
import sys
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, request, jsonify
from flask_cors import CORS
from torch_geometric.data import Data, Batch

# ─── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# ─── Import model modules ───────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Protein_feature_extraction, cross_attention

# ─── Config ────────────────────────────────────────────────────────────────────
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HIDDEN_DIM  = 128
CHECKPOINTS = [
    'save/model_cv_(updated)2_1_1.pth',
    'save/model_cv_(updated)2_2_1.pth',
]
MAX_SEQ_LEN = 400   # Must match training (embedding.py uses max_length=400)

VALID_AAS = set('ACDEFGHIKLMNPQRSTVWYX')

# ─── pKD interpretation ─────────────────────────────────────────────────────────
def interpret_pkd(pkd: float) -> dict:
    """Return human-readable binding interpretation for a pKD value."""
    if pkd >= 9:
        label, color = "Very Strong Binder", "#15803d"
        desc = f"Extremely tight binding (Kd ≈ {10**(-pkd)*1e9:.2f} nM) — therapeutically very relevant"
    elif pkd >= 7:
        label, color = "Strong Binder", "#1d4ed8"
        desc = f"High-affinity interaction (Kd ≈ {10**(-pkd)*1e9:.2f} nM) — likely biologically significant"
    elif pkd >= 5:
        label, color = "Moderate Binder", "#d97706"
        desc = f"Moderate affinity (Kd ≈ {10**(-pkd)*1e6:.2f} µM) — may be functionally relevant"
    else:
        label, color = "Weak / No Binding", "#dc2626"
        desc = f"Low affinity (Kd ≈ {10**(-pkd)*1e3:.2f} mM) — interaction unlikely to be functionally significant"
    kd_m = 10 ** (-pkd)
    return {"label": label, "color": color, "description": desc, "kd_molar": f"{kd_m:.2e}"}

# ─── Model definition ────────────────────────────────────────────────────────
class PPI(nn.Module):
    def __init__(self):
        super().__init__()
        self.ligand_graph_model   = Protein_feature_extraction(HIDDEN_DIM)
        self.receptor_graph_model = Protein_feature_extraction(HIDDEN_DIM)
        self.cross_attention      = cross_attention(HIDDEN_DIM)

        self.line1 = nn.Linear(HIDDEN_DIM * 2, 1024)
        self.line2 = nn.Linear(1024, 512)
        self.line3 = nn.Linear(512, 1)
        self.dropout = nn.Dropout(0.15)

        self.ligand1   = nn.Linear(HIDDEN_DIM, HIDDEN_DIM * 4)
        self.receptor1 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM * 4)
        self.ligand2   = nn.Linear(HIDDEN_DIM * 4, HIDDEN_DIM)
        self.receptor2 = nn.Linear(HIDDEN_DIM * 4, HIDDEN_DIM)
        self.relu = nn.GELU()

    def forward(self, ligand_batch, receptor_batch):
        l_seq, l_graph, l_mask_seq, l_mask_graph, l_seq_final, l_graph_final = \
            self.ligand_graph_model(ligand_batch, DEVICE)
        r_seq, r_graph, r_mask_seq, r_mask_graph, r_seq_final, r_graph_final = \
            self.receptor_graph_model(receptor_batch, DEVICE)

        context_layer, _ = self.cross_attention(
            [l_seq, l_graph, r_seq, r_graph],
            [l_mask_seq, l_mask_graph, r_mask_seq, r_mask_graph],
            DEVICE
        )

        out_l = context_layer[-1][0]
        out_r = context_layer[-1][1]

        l_mask = torch.cat((l_mask_seq, l_mask_graph), dim=1)
        r_mask = torch.cat((r_mask_seq, r_mask_graph), dim=1)

        l_cross = ((out_l * l_mask.unsqueeze(2)).mean(1) + l_seq_final) / 2
        l_cross2 = ((out_l * l_mask.unsqueeze(2)).mean(1) + l_graph_final) / 2
        l_cross  = (l_cross + l_cross2) / 2
        l_cross  = self.ligand2(self.dropout(self.relu(self.ligand1(l_cross))))

        r_cross  = ((out_r * r_mask.unsqueeze(2)).mean(1) + r_seq_final) / 2
        r_cross2 = ((out_r * r_mask.unsqueeze(2)).mean(1) + r_graph_final) / 2
        r_cross  = (r_cross + r_cross2) / 2
        r_cross  = self.receptor2(self.dropout(self.relu(self.receptor1(r_cross))))

        out = torch.cat((l_cross, r_cross), 1)
        out = self.dropout(self.relu(self.line1(out)))
        out = self.dropout(self.relu(self.line2(out)))
        return self.line3(out)

# ─── Amino acid encoding ──────────────────────────────────────────────────────
AA_MAP = {
    'A':0,'C':1,'D':2,'E':3,'F':4,'G':5,'H':6,'I':7,'K':8,'L':9,
    'M':10,'N':11,'P':12,'Q':13,'R':14,'S':15,'T':16,'V':17,'W':18,'Y':19,'X':20
}

def seq_to_nodes(sequence: str):
    return [[AA_MAP.get(c, 20)] for c in sequence]

# ─── ESM-2 loading (lazy, singleton) ─────────────────────────────────────────
_esm_model     = None
_esm_alphabet  = None
_batch_conv    = None

def get_esm():
    global _esm_model, _esm_alphabet, _batch_conv
    if _esm_model is None:
        logger.info("Loading ESM-2 model (esm2_t12_35M_UR50D) — this is fast (~35M params) …")
        import esm
        _esm_model, _esm_alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        _esm_model.eval().to(DEVICE)
        _batch_conv = _esm_alphabet.get_batch_converter()
        logger.info("ESM-2 loaded ✓")
    return _esm_model, _esm_alphabet, _batch_conv

def esm_embed_and_contacts(sequence: str):
    """Return (embedding [L, 480], contact_map [L, L]) for a sequence."""
    model, alphabet, converter = get_esm()
    data = [("protein", sequence)]
    _, _, tokens = converter(data)
    tokens = tokens.to(DEVICE)
    with torch.no_grad():
        out = model(tokens, repr_layers=[12], return_contacts=True)
    emb     = out["representations"][12][0, 1:len(sequence)+1].cpu().numpy()  # strip BOS/EOS
    contacts= out["contacts"][0].cpu().numpy()
    return emb, contacts

def build_graph_data(sequence: str) -> Data:
    sequence = sequence[:MAX_SEQ_LEN]
    emb, contact_map = esm_embed_and_contacts(sequence)
    L = len(sequence)

    binary = (contact_map > 0.5).astype(np.int32)
    edges  = np.argwhere(binary == 1)

    x          = torch.tensor(seq_to_nodes(sequence), dtype=torch.float32)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if len(edges) > 0 \
                 else torch.empty((2, 0), dtype=torch.long)
    protein_emb = torch.tensor(emb, dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, emb=protein_emb, protein_len=L)

# ─── Load CrossPPI models ─────────────────────────────────────────────────────
logger.info(f"Using device: {DEVICE}")
models = []
for ckpt in CHECKPOINTS:
    if not os.path.exists(ckpt):
        logger.warning(f"Checkpoint not found: {ckpt} — skipping")
        continue
    m = PPI().to(DEVICE)
    state = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    m.load_state_dict(state)
    m.eval()
    models.append(m)
    logger.info(f"Loaded checkpoint: {ckpt} ✓")

if not models:
    logger.error("No checkpoints loaded. Place model files in save/ and restart.")

# ─── Flask app ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "models_loaded": len(models), "device": str(DEVICE)})

@app.route('/dataset', methods=['GET'])
def get_dataset():
    """Return all entries from PPB-Affinity dataset for the selector UI."""
    excel_path = 'data/PPB-Affinity-Modified(pkd).xlsx'
    try:
        import pandas as pd
        df = pd.read_excel(excel_path)
        entries = []
        for _, row in df.iterrows():
            try:
                cid    = str(row['Complex ID'])
                ligand = str(row['Ligand Chains']).strip().upper()[:400]
                recept = str(row['Receptor Chains']).strip().upper()[:400]
                pkd_raw = float(row['KD(M)'])
                interp = interpret_pkd(pkd_raw)
                entries.append({
                    'id':           cid,
                    'ligand_seq':   ligand,
                    'receptor_seq': recept,
                    'ligand_len':   len(ligand),
                    'receptor_len': len(recept),
                    'exp_pkd':      round(pkd_raw, 4),
                    'exp_kd_molar': interp['kd_molar'],
                    'interpretation': interp['label'],
                    'color':        interp['color'],
                })
            except Exception:
                continue
        return jsonify({'entries': entries, 'total': len(entries)})
    except ImportError:
        return jsonify({'error': 'pandas not available in this Python environment. Run the server from the CrossPPI conda environment.'}), 503
    except FileNotFoundError:
        return jsonify({'error': f'Dataset file not found: {excel_path}'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    ligand_seq   = data.get('ligand_seq', '').strip().upper()
    receptor_seq = data.get('receptor_seq', '').strip().upper()

    # Validate
    errors = []
    if not ligand_seq:
        errors.append("Ligand sequence is required.")
    elif not all(c in VALID_AAS for c in ligand_seq):
        bad = set(ligand_seq) - VALID_AAS
        errors.append(f"Ligand sequence contains invalid characters: {', '.join(sorted(bad))}")
    if not receptor_seq:
        errors.append("Receptor sequence is required.")
    elif not all(c in VALID_AAS for c in receptor_seq):
        bad = set(receptor_seq) - VALID_AAS
        errors.append(f"Receptor sequence contains invalid characters: {', '.join(sorted(bad))}")
    if errors:
        return jsonify({"error": " | ".join(errors)}), 400

    if not models:
        return jsonify({"error": "No model checkpoints loaded on server."}), 503

    try:
        logger.info(f"Processing — ligand: {len(ligand_seq)} aa, receptor: {len(receptor_seq)} aa")

        # Build graph data
        logger.info("Generating ESM-2 embeddings and contact maps …")
        ligand_data   = build_graph_data(ligand_seq)
        receptor_data = build_graph_data(receptor_seq)

        # Batch (size 1)
        lig_batch = Batch.from_data_list([ligand_data]).to(DEVICE)
        rec_batch = Batch.from_data_list([receptor_data]).to(DEVICE)

        # Ensemble prediction
        preds = []
        with torch.no_grad():
            for model in models:
                out = model(lig_batch, rec_batch)
                preds.append(out.item())

        pkd = float(np.mean(preds))
        std = float(np.std(preds)) if len(preds) > 1 else 0.0
        interp = interpret_pkd(pkd)

        logger.info(f"Prediction: pKD={pkd:.4f} ± {std:.4f}")
        return jsonify({
            "pkd":            round(pkd, 4),
            "pkd_std":        round(std, 4),
            "kd_molar":       interp["kd_molar"],
            "interpretation": interp["label"],
            "color":          interp["color"],
            "description":    interp["description"],
            "ligand_len":     len(ligand_seq),
            "receptor_len":   len(receptor_seq),
            "num_models":     len(preds),
        })

    except Exception as e:
        logger.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    logger.info("Starting CrossPPI prediction server on http://localhost:5000")
    logger.info("Keep this terminal open while using the website.")
    app.run(host='0.0.0.0', port=5000, debug=False)
