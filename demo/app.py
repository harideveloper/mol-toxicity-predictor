"""
Gradio demo — Molecular Toxicity Predictor.
"""
import logging
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import numpy as np
import requests
import torch
import torch.nn as nn
import gradio as gr
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

HF_REPO   = "Hari5115/molecular-toxicity-predictor"
MODEL_DIR = Path("model_output")
RADIUS, N_BITS, DROPOUT = 2, 2048, 0.3
THRESHOLD = 0.4   # flag task as potentially active

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)

TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

TASK_DESC = {
    "NR-AR":        "Androgen receptor",
    "NR-AR-LBD":    "Androgen receptor LBD",
    "NR-AhR":       "Aryl hydrocarbon receptor",
    "NR-Aromatase": "Aromatase enzyme",
    "NR-ER":        "Estrogen receptor α",
    "NR-ER-LBD":    "Estrogen receptor LBD",
    "NR-PPAR-gamma":"PPAR gamma",
    "SR-ARE":       "Antioxidant response",
    "SR-ATAD5":     "Genotoxicity (ATAD5)",
    "SR-HSE":       "Heat shock response",
    "SR-MMP":       "Mitochondrial toxicity",
    "SR-p53":       "p53 / DNA damage",
}

EXAMPLES = [
    "bisphenol A", "atrazine", "aspirin", "caffeine",
    "tamoxifen", "genistein", "acetaminophen", "ibuprofen",
]

CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
.wrap { max-width: 740px; margin: 0 auto; padding: 24px 16px; }
.title { font-size: 22px; font-weight: 600; margin-bottom: 4px; }
.subtitle { font-size: 14px; color: #555; margin-bottom: 20px; }
.input-row { display: flex; gap: 10px; align-items: flex-end; margin-bottom: 12px; }
.input-row input { flex: 1; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 20px; }
.chip button {
    background: #f5f5f5; border: 1px solid #ddd;
    border-radius: 16px; padding: 4px 12px;
    font-size: 13px; color: #333; cursor: pointer;
    transition: background 0.15s;
}
.chip button:hover { background: #e8e8e8; }
.results { min-height: 80px; margin: 16px 0; }
.footer { font-size: 12px; color: #999; margin-top: 24px; }
footer { display: none; }
#component-0 { padding: 0 !important; }
"""


class ToxMLP(nn.Module):
    def __init__(self, n_inputs=2048, n_outputs=12, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1024, 512),      nn.BatchNorm1d(512),  nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, n_outputs),
        )

    def forward(self, x):
        return self.net(x)


def load_model():
    model_path = MODEL_DIR / "best_model.pt"
    if not model_path.exists():
        model_path = hf_hub_download(HF_REPO, "best_model.pt")
    model = ToxMLP(dropout=DROPOUT)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    log.info("Model loaded — %d tasks", len(TASKS))
    return model


MODEL = load_model()


def name_to_smiles(name: str) -> tuple:
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{quote(name)}/property/IsomericSMILES/JSON"
    )
    log.info("PubChem lookup: %s", name)
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "molecular-toxicity-predictor/1.0"})
        if r.status_code == 404:
            return None, f"'{name}' not found on PubChem"
        if r.status_code != 200:
            return None, f"PubChem returned HTTP {r.status_code}"
        props = r.json()["PropertyTable"]["Properties"][0]
        smiles = next((v for k, v in props.items() if k != "CID" and isinstance(v, str)), None)
        if not smiles:
            return None, "No SMILES in PubChem response"
        log.info("Resolved: %s -> %s", name, smiles)
        return smiles, ""
    except Exception as e:
        log.error("PubChem error: %s", e)
        return None, f"{type(e).__name__}: {e}"


def smiles_to_fp(smi: str) -> Optional[np.ndarray]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return np.array(_FP_GEN.GetFingerprint(mol), dtype=np.float32)


def run_inference(fp: np.ndarray):
    with torch.no_grad():
        logits = MODEL(torch.tensor(fp).unsqueeze(0))
        probs  = torch.sigmoid(logits).squeeze().numpy()
    return [(TASKS[i], float(probs[i])) for i in range(len(TASKS))]


def risk_color(p: float) -> str:
    if p >= 0.6:
        return "#c0392b"   # red — likely active
    if p >= 0.4:
        return "#e67e22"   # orange — possible
    return "#27ae60"       # green — unlikely


def build_html(results, warnings=""):
    rows = ""
    active = [(t, p) for t, p in results if p >= THRESHOLD]

    if not active:
        summary = (
            "<p style='color:#27ae60; font-weight:500; margin-bottom:12px'>"
            "No significant toxicity signals detected above threshold.</p>"
        )
    else:
        summary = (
            f"<p style='color:#c0392b; font-weight:500; margin-bottom:12px'>"
            f"{len(active)} assay{'s' if len(active)>1 else ''} flagged as potentially active.</p>"
        )

    for task, prob in sorted(results, key=lambda x: -x[1]):
        desc  = TASK_DESC.get(task, "")
        color = risk_color(prob)
        bar_w = int(prob * 120)
        rows += (
            f"<div style='display:flex; align-items:center; gap:10px; "
            f"padding:5px 0; border-bottom:1px solid #f0f0f0;'>"
            f"<span style='width:110px; font-size:13px; font-weight:500; color:#333'>{task}</span>"
            f"<span style='width:160px; font-size:12px; color:#666'>{desc}</span>"
            f"<div style='background:#eee; border-radius:4px; width:120px; height:10px;'>"
            f"<div style='background:{color}; width:{bar_w}px; height:10px; border-radius:4px;'></div></div>"
            f"<span style='font-size:13px; color:{color}; font-weight:500; width:40px'>{prob:.0%}</span>"
            f"</div>"
        )

    legend = (
        "<div style='font-size:11px; color:#999; margin-top:10px; display:flex; gap:16px;'>"
        "<span><span style='color:#c0392b'>■</span> ≥60% likely active</span>"
        "<span><span style='color:#e67e22'>■</span> 40-60% possible</span>"
        "<span><span style='color:#27ae60'>■</span> &lt;40% unlikely</span>"
        "</div>"
    )

    return warnings + summary + f"<div style='margin-top:8px'>{rows}</div>" + legend


def predict(molecule_name: str, smiles_override: str):
    smiles = (smiles_override or "").strip() or None
    warnings = ""

    if not smiles:
        name = molecule_name.strip()
        if not name:
            return "<p style='color:#888'>Enter a molecule name above.</p>", ""
        smiles, err = name_to_smiles(name)
        if not smiles:
            return (
                f"<p style='color:#c0392b; font-size:14px'>"
                f"Could not find <strong>{name}</strong>. {err}<br>"
                f"<span style='font-weight:400'>Try a chemical name: aspirin, caffeine, bisphenol A...</span></p>",
                ""
            )

    if "." in smiles:
        warnings += (
            "<p style='color:#b45309; font-size:13px; margin-bottom:8px'>"
            "Ionic or multi-component compound detected. Predictions may be unreliable.</p>"
        )

    fp = smiles_to_fp(smiles)
    if fp is None:
        return f"<p style='color:#c0392b'>Could not parse SMILES: {smiles}</p>", ""

    results = run_inference(fp)
    log.info("Result for '%s': %s active tasks", molecule_name,
             sum(1 for _, p in results if p >= THRESHOLD))
    return build_html(results, warnings), smiles


with gr.Blocks(title="Molecular Toxicity Predictor", css=CSS) as demo:
    with gr.Column(elem_classes="wrap"):
        gr.HTML("<div class='title'>Molecular Toxicity Predictor</div>")
        gr.HTML(
            "<div class='subtitle'>"
            "Enter a molecule name to screen it across 12 toxicity assays (Tox21 panel). "
            "Use chemical names — aspirin, caffeine, bisphenol A, atrazine, etc."
            "</div>"
        )

        with gr.Row(elem_classes="input-row"):
            name_input = gr.Textbox(
                placeholder="e.g. aspirin, caffeine, bisphenol A...",
                label="",
                show_label=False,
                scale=5,
            )
            predict_btn = gr.Button("Predict", variant="primary", scale=1, min_width=100)

        gr.HTML("<div style='font-size:12px; color:#888; margin-bottom:6px'>Try an example:</div>")
        with gr.Row(elem_classes="chips"):
            example_btns = [gr.Button(e, elem_classes="chip", size="sm") for e in EXAMPLES]

        results_out = gr.HTML(elem_classes="results")

        with gr.Accordion("Advanced: paste SMILES directly", open=False):
            smiles_input = gr.Textbox(
                label="SMILES string",
                placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O",
            )
            smiles_out = gr.Textbox(label="Resolved SMILES", interactive=False)

        gr.HTML(
            "<div class='footer'>"
            "Model trained on <a href='https://tox21.gov' target='_blank'>Tox21</a> dataset "
            "via <a href='https://huggingface.co/datasets/scikit-fingerprints/MoleculeNet_Tox21' target='_blank'>HuggingFace</a>. "
            "SMILES resolved via <a href='https://pubchem.ncbi.nlm.nih.gov' target='_blank'>PubChem</a>. "
            "For research use only — not a substitute for professional toxicological assessment."
            "</div>"
        )

    predict_btn.click(predict, inputs=[name_input, smiles_input], outputs=[results_out, smiles_out])
    name_input.submit(predict, inputs=[name_input, smiles_input], outputs=[results_out, smiles_out])

    for btn, example in zip(example_btns, EXAMPLES):
        btn.click(
            fn=lambda e=example: e,
            inputs=[],
            outputs=[name_input],
        ).then(
            fn=predict,
            inputs=[name_input, smiles_input],
            outputs=[results_out, smiles_out],
        )

if __name__ == "__main__":
    demo.launch()
