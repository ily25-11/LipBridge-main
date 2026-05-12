"""
=============================================================
  LIPBRIDGE — Évaluation complète du Transformer ASL
=============================================================
  Génère :
    1. Matrice de confusion
    2. Précision / Rappel / F1-score par lettre
    3. Courbe Loss / Accuracy (depuis asl_training_log.json)

  Usage :
      python evaluate_asl.py

  Output :
      confusion_matrix.png
      classification_report.png
      training_curves.png
=============================================================
"""

import numpy as np
import torch
import torch.nn as nn
import json
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score
)
import seaborn as sns

# ============================================================
# CONFIGURATION
# ============================================================
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ASL_MODEL_PATH = "asl_transformer.pth"
LOG_PATH       = "asl_training_log.json"
SAMPLES_EVAL   = 500   # échantillons par lettre pour l'évaluation

# ============================================================
# ASL POSES
# ============================================================
ASL_POSES = {
    "A": [
        (0.50,0.80),(0.45,0.60),(0.40,0.45),(0.38,0.35),(0.36,0.28),
        (0.55,0.55),(0.52,0.38),(0.50,0.28),(0.48,0.22),
        (0.62,0.53),(0.60,0.36),(0.58,0.26),(0.57,0.20),
        (0.68,0.55),(0.67,0.40),(0.66,0.30),(0.65,0.24),
        (0.73,0.60),(0.74,0.48),(0.74,0.38),(0.73,0.30),
    ],
    "B": [
        (0.50,0.80),(0.40,0.60),(0.38,0.42),(0.36,0.30),(0.35,0.20),
        (0.52,0.55),(0.51,0.30),(0.51,0.15),(0.51,0.05),
        (0.58,0.53),(0.57,0.28),(0.57,0.13),(0.57,0.03),
        (0.64,0.55),(0.63,0.30),(0.63,0.15),(0.63,0.05),
        (0.70,0.58),(0.70,0.35),(0.70,0.20),(0.70,0.10),
    ],
    "C": [
        (0.50,0.80),(0.42,0.62),(0.38,0.48),(0.35,0.38),(0.32,0.30),
        (0.55,0.55),(0.50,0.38),(0.47,0.28),(0.45,0.20),
        (0.62,0.52),(0.58,0.35),(0.55,0.25),(0.53,0.18),
        (0.68,0.55),(0.65,0.40),(0.63,0.30),(0.62,0.23),
        (0.73,0.62),(0.72,0.50),(0.71,0.40),(0.70,0.33),
    ],
    "D": [
        (0.50,0.80),(0.42,0.62),(0.40,0.48),(0.45,0.40),(0.48,0.35),
        (0.53,0.55),(0.52,0.30),(0.52,0.15),(0.52,0.05),
        (0.60,0.53),(0.58,0.40),(0.55,0.35),(0.53,0.32),
        (0.66,0.57),(0.64,0.45),(0.62,0.40),(0.61,0.37),
        (0.71,0.62),(0.70,0.52),(0.69,0.45),(0.68,0.40),
    ],
    "E": [
        (0.50,0.80),(0.43,0.62),(0.40,0.50),(0.42,0.42),(0.44,0.38),
        (0.53,0.57),(0.52,0.45),(0.51,0.40),(0.50,0.37),
        (0.59,0.55),(0.58,0.43),(0.57,0.38),(0.56,0.35),
        (0.65,0.57),(0.64,0.46),(0.63,0.41),(0.62,0.38),
        (0.70,0.62),(0.69,0.53),(0.68,0.47),(0.67,0.43),
    ],
    "F": [
        (0.50,0.80),(0.44,0.62),(0.46,0.50),(0.50,0.44),(0.53,0.40),
        (0.53,0.57),(0.55,0.42),(0.56,0.35),(0.57,0.30),
        (0.60,0.53),(0.59,0.28),(0.59,0.13),(0.59,0.03),
        (0.66,0.55),(0.65,0.30),(0.65,0.15),(0.65,0.05),
        (0.71,0.60),(0.71,0.37),(0.71,0.22),(0.71,0.12),
    ],
    "G": [
        (0.50,0.80),(0.45,0.65),(0.42,0.52),(0.40,0.42),(0.38,0.35),
        (0.53,0.58),(0.45,0.50),(0.38,0.48),(0.32,0.46),
        (0.60,0.57),(0.55,0.45),(0.52,0.42),(0.50,0.40),
        (0.66,0.60),(0.63,0.50),(0.61,0.47),(0.60,0.45),
        (0.71,0.65),(0.69,0.57),(0.68,0.52),(0.67,0.48),
    ],
    "H": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.45,0.48),(0.38,0.45),(0.32,0.43),
        (0.59,0.55),(0.51,0.45),(0.44,0.42),(0.38,0.40),
        (0.65,0.58),(0.63,0.47),(0.61,0.44),(0.60,0.42),
        (0.70,0.63),(0.69,0.55),(0.68,0.50),(0.67,0.46),
    ],
    "I": [
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.53,0.42),
        (0.53,0.58),(0.52,0.47),(0.51,0.42),(0.50,0.39),
        (0.59,0.56),(0.58,0.45),(0.57,0.40),(0.56,0.37),
        (0.65,0.58),(0.64,0.47),(0.63,0.42),(0.62,0.39),
        (0.70,0.62),(0.70,0.38),(0.70,0.20),(0.70,0.08),
    ],
    "J": [
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.53,0.42),
        (0.53,0.58),(0.52,0.47),(0.51,0.42),(0.50,0.39),
        (0.59,0.56),(0.58,0.45),(0.57,0.40),(0.56,0.37),
        (0.65,0.60),(0.64,0.49),(0.63,0.44),(0.62,0.41),
        (0.72,0.60),(0.74,0.42),(0.76,0.25),(0.78,0.10),
    ],
    "K": [
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.54,0.38),
        (0.53,0.57),(0.50,0.32),(0.48,0.17),(0.46,0.05),
        (0.59,0.55),(0.61,0.30),(0.63,0.15),(0.65,0.05),
        (0.65,0.60),(0.64,0.50),(0.63,0.45),(0.62,0.42),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "L": [
        (0.50,0.80),(0.40,0.63),(0.32,0.52),(0.25,0.45),(0.18,0.40),
        (0.53,0.57),(0.52,0.32),(0.52,0.17),(0.52,0.07),
        (0.60,0.57),(0.59,0.45),(0.58,0.40),(0.57,0.37),
        (0.66,0.60),(0.65,0.49),(0.64,0.44),(0.63,0.41),
        (0.71,0.65),(0.70,0.56),(0.69,0.50),(0.68,0.46),
    ],
    "M": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.43,0.42),(0.45,0.37),
        (0.53,0.58),(0.52,0.48),(0.51,0.43),(0.50,0.40),
        (0.59,0.56),(0.58,0.46),(0.57,0.41),(0.56,0.38),
        (0.65,0.58),(0.64,0.48),(0.63,0.43),(0.62,0.40),
        (0.70,0.62),(0.69,0.52),(0.68,0.46),(0.67,0.42),
    ],
    "N": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.43,0.42),(0.45,0.37),
        (0.53,0.58),(0.52,0.46),(0.51,0.41),(0.50,0.38),
        (0.59,0.56),(0.58,0.44),(0.57,0.39),(0.56,0.36),
        (0.65,0.60),(0.64,0.50),(0.63,0.45),(0.62,0.42),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "O": [
        (0.50,0.80),(0.44,0.63),(0.42,0.52),(0.46,0.45),(0.50,0.42),
        (0.53,0.57),(0.52,0.42),(0.51,0.35),(0.50,0.42),
        (0.59,0.55),(0.58,0.40),(0.57,0.33),(0.56,0.40),
        (0.65,0.57),(0.64,0.43),(0.63,0.37),(0.62,0.43),
        (0.70,0.62),(0.69,0.50),(0.68,0.43),(0.67,0.50),
    ],
    "P": [
        (0.50,0.80),(0.44,0.63),(0.41,0.52),(0.39,0.42),(0.38,0.35),
        (0.53,0.57),(0.48,0.42),(0.43,0.55),(0.40,0.65),
        (0.59,0.55),(0.57,0.28),(0.57,0.13),(0.57,0.03),
        (0.65,0.58),(0.64,0.46),(0.63,0.41),(0.62,0.38),
        (0.70,0.63),(0.69,0.53),(0.68,0.47),(0.67,0.43),
    ],
    "Q": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.43,0.42),(0.45,0.37),
        (0.53,0.58),(0.52,0.46),(0.51,0.41),(0.50,0.38),
        (0.59,0.56),(0.58,0.44),(0.57,0.39),(0.56,0.36),
        (0.65,0.58),(0.64,0.46),(0.63,0.41),(0.62,0.38),
        (0.70,0.62),(0.70,0.40),(0.70,0.25),(0.70,0.15),
    ],
    "R": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.52,0.32),(0.52,0.17),(0.52,0.07),
        (0.59,0.55),(0.56,0.30),(0.54,0.15),(0.52,0.05),
        (0.65,0.60),(0.64,0.50),(0.63,0.45),(0.62,0.42),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "S": [
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.48),(0.53,0.45),
        (0.53,0.58),(0.52,0.47),(0.51,0.42),(0.50,0.39),
        (0.59,0.56),(0.58,0.45),(0.57,0.40),(0.56,0.37),
        (0.65,0.58),(0.64,0.47),(0.63,0.42),(0.62,0.39),
        (0.70,0.62),(0.69,0.52),(0.68,0.46),(0.67,0.42),
    ],
    "T": [
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.53,0.42),
        (0.53,0.58),(0.52,0.46),(0.51,0.41),(0.50,0.38),
        (0.59,0.57),(0.58,0.46),(0.57,0.41),(0.56,0.38),
        (0.65,0.59),(0.64,0.48),(0.63,0.43),(0.62,0.40),
        (0.70,0.63),(0.69,0.53),(0.68,0.48),(0.67,0.44),
    ],
    "U": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.52,0.32),(0.52,0.17),(0.52,0.07),
        (0.59,0.55),(0.58,0.30),(0.58,0.15),(0.58,0.05),
        (0.65,0.60),(0.64,0.50),(0.63,0.45),(0.62,0.42),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "V": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.49,0.30),(0.46,0.15),(0.44,0.05),
        (0.59,0.55),(0.62,0.30),(0.64,0.15),(0.66,0.05),
        (0.65,0.60),(0.64,0.50),(0.63,0.45),(0.62,0.42),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "W": [
        (0.50,0.80),(0.44,0.63),(0.41,0.50),(0.39,0.40),(0.38,0.33),
        (0.53,0.57),(0.49,0.30),(0.47,0.15),(0.46,0.05),
        (0.59,0.55),(0.59,0.28),(0.59,0.13),(0.59,0.03),
        (0.65,0.57),(0.67,0.30),(0.68,0.15),(0.69,0.05),
        (0.70,0.64),(0.69,0.55),(0.68,0.50),(0.67,0.47),
    ],
    "X": [
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.53,0.42),
        (0.53,0.57),(0.52,0.38),(0.55,0.25),(0.52,0.18),
        (0.59,0.56),(0.58,0.45),(0.57,0.40),(0.56,0.37),
        (0.65,0.58),(0.64,0.47),(0.63,0.42),(0.62,0.39),
        (0.70,0.62),(0.69,0.52),(0.68,0.46),(0.67,0.42),
    ],
    "Y": [
        (0.50,0.80),(0.40,0.63),(0.33,0.53),(0.27,0.46),(0.22,0.41),
        (0.53,0.58),(0.52,0.47),(0.51,0.42),(0.50,0.39),
        (0.59,0.57),(0.58,0.46),(0.57,0.41),(0.56,0.38),
        (0.65,0.59),(0.64,0.48),(0.63,0.43),(0.62,0.40),
        (0.70,0.62),(0.70,0.40),(0.70,0.25),(0.70,0.15),
    ],
    "Z": [
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.53,0.42),
        (0.53,0.57),(0.48,0.35),(0.44,0.18),(0.40,0.05),
        (0.59,0.56),(0.58,0.45),(0.57,0.40),(0.56,0.37),
        (0.65,0.58),(0.64,0.47),(0.63,0.42),(0.62,0.39),
        (0.70,0.62),(0.69,0.52),(0.68,0.46),(0.67,0.42),
    ],
}

LETTERS      = sorted(ASL_POSES.keys())
LABEL_TO_IDX = {l: i for i, l in enumerate(LETTERS)}
IDX_TO_LABEL = {i: l for l, i in LABEL_TO_IDX.items()}


# ============================================================
# TRANSFORMER — même architecture que train_asl_transformer.py
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=21, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class ASLTransformer(nn.Module):
    def __init__(self, n_landmarks=21, n_coords=2, d_model=128,
                 n_heads=8, n_layers=4, d_ff=256, n_classes=26, dropout=0.2):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(n_coords, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU()
        )
        self.pos_encoding = PositionalEncoding(d_model, max_len=n_landmarks, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, norm=nn.LayerNorm(d_model)
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes)
        )

    def forward(self, x):
        x = self.input_projection(x)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)


# ============================================================
# FONCTIONS
# ============================================================
def normalize_landmarks(landmarks):
    pts = np.array(landmarks, dtype=np.float32)
    wrist = pts[0]
    pts = pts - wrist
    max_dist = np.max(np.linalg.norm(pts, axis=1)) + 1e-8
    return pts / max_dist


def augment_pose(landmarks, n_samples):
    samples = []
    base = normalize_landmarks(landmarks)
    for _ in range(n_samples):
        pts = base.copy()
        pts += np.random.normal(0, 0.015, pts.shape).astype(np.float32)
        angle = np.random.uniform(-25, 25)
        rad = np.radians(angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        x_new = pts[:, 0] * cos_a - pts[:, 1] * sin_a
        y_new = pts[:, 0] * sin_a + pts[:, 1] * cos_a
        pts[:, 0] = x_new
        pts[:, 1] = y_new
        pts *= np.random.uniform(0.85, 1.15)
        if np.random.random() > 0.5:
            pts[:, 0] = -pts[:, 0]
        samples.append(pts)
    return samples


def generate_eval_dataset():
    """Génère un dataset d'évaluation frais (non vu pendant l'entraînement)"""
    all_X, all_y = [], []
    for letter in LETTERS:
        samples = augment_pose(ASL_POSES[letter], SAMPLES_EVAL)
        all_X.extend(samples)
        all_y.extend([LABEL_TO_IDX[letter]] * SAMPLES_EVAL)
    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.int64)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


def load_model():
    checkpoint = torch.load(ASL_MODEL_PATH, map_location=DEVICE)
    cfg = checkpoint["config"]
    model = ASLTransformer(
        n_landmarks=cfg["n_landmarks"], n_coords=cfg["n_coords"],
        d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"], d_ff=cfg["d_ff"],
        n_classes=cfg["n_classes"], dropout=cfg["dropout"]
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"Modèle chargé — Val Acc entraînement : {checkpoint['val_acc']*100:.1f}%")
    return model


@torch.no_grad()
def get_predictions(model, X, y, batch_size=256):
    all_preds, all_true = [], []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i+batch_size], dtype=torch.float32).to(DEVICE)
        yb = y[i:i+batch_size]
        logits = model(xb)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_true.extend(yb)
    return np.array(all_true), np.array(all_preds)


# ============================================================
# GRAPHIQUES
# ============================================================
def plot_confusion_matrix(y_true, y_pred):
    print("\nGénération matrice de confusion...")
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f",
        xticklabels=LETTERS, yticklabels=LETTERS,
        cmap="Blues", linewidths=0.5,
        vmin=0, vmax=1, ax=ax
    )
    ax.set_xlabel("Lettre Prédite", fontsize=14, fontweight='bold')
    ax.set_ylabel("Vraie Lettre", fontsize=14, fontweight='bold')
    ax.set_title("Matrice de Confusion — Transformer ASL\n(valeurs normalisées par ligne)",
                 fontsize=16, fontweight='bold', pad=20)

    # Accuracy globale
    acc = np.trace(cm) / cm.sum()
    ax.text(0.5, -0.08, f"Accuracy globale : {acc*100:.2f}%",
            transform=ax.transAxes, ha='center', fontsize=13,
            color='darkblue', fontweight='bold')

    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  confusion_matrix.png sauvegardé")
    return cm


def plot_classification_report(y_true, y_pred):
    print("\nGénération rapport de classification...")

    precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall    = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1        = f1_score(y_true, y_pred, average=None, zero_division=0)

    # Print console
    print("\n" + "="*65)
    print(f"  {'Lettre':^8} | {'Précision':^10} | {'Rappel':^10} | {'F1-Score':^10}")
    print("  " + "-"*55)
    for i, letter in enumerate(LETTERS):
        bar = "" if f1[i] > 0.85 else "⚠️ " if f1[i] > 0.60 else "❌"
        print(f"  {bar} {letter:^6}  | {precision[i]:^10.3f} | {recall[i]:^10.3f} | {f1[i]:^10.3f}")

    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    print("  " + "="*55)
    print(f"  Macro F1    : {macro_f1:.3f}")
    print(f"  Weighted F1 : {weighted_f1:.3f}")

    # Graphique
    x = np.arange(len(LETTERS))
    width = 0.28

    fig, ax = plt.subplots(figsize=(18, 7))
    bars1 = ax.bar(x - width, precision, width, label='Précision', color='#2196F3', alpha=0.85)
    bars2 = ax.bar(x,         recall,    width, label='Rappel',    color='#4CAF50', alpha=0.85)
    bars3 = ax.bar(x + width, f1,        width, label='F1-Score',  color='#FF5722', alpha=0.85)

    ax.axhline(y=0.85, color='gray', linestyle='--', alpha=0.6, label='Seuil 85%')
    ax.set_xlabel("Lettre ASL", fontsize=13, fontweight='bold')
    ax.set_ylabel("Score", fontsize=13, fontweight='bold')
    ax.set_title("Précision / Rappel / F1-Score par lettre ASL\nTransformer Encoder (from scratch)",
                 fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(LETTERS, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(axis='y', alpha=0.3)

    # Valeurs F1 au-dessus des barres
    for bar, val in zip(bars3, f1):
        if val < 0.85:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8,
                    color='red', fontweight='bold')

    # Annotations macro
    ax.text(0.01, 0.97, f"Macro F1 = {macro_f1:.3f}",
            transform=ax.transAxes, fontsize=11,
            verticalalignment='top', color='darkred', fontweight='bold')

    plt.tight_layout()
    plt.savefig("classification_report.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  classification_report.png sauvegardé")


def plot_training_curves():
    print("\nGénération courbes d'entraînement...")

    if not __import__('os').path.exists(LOG_PATH):
        print(f"   ⚠️  {LOG_PATH} introuvable — courbes ignorées")
        return

    with open(LOG_PATH) as f:
        log = json.load(f)

    epochs      = range(1, len(log["train_loss"]) + 1)
    train_loss  = log["train_loss"]
    val_loss    = log["val_loss"]
    train_acc   = [a * 100 for a in log["train_acc"]]
    val_acc     = [a * 100 for a in log["val_acc"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Courbes d'Entraînement — Transformer ASL (from scratch)",
                 fontsize=15, fontweight='bold', y=1.02)

    # ── Loss ──
    ax1.plot(epochs, train_loss, label='Train Loss', color='#2196F3', linewidth=2)
    ax1.plot(epochs, val_loss,   label='Val Loss',   color='#FF5722', linewidth=2, linestyle='--')
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss (Cross-Entropy)", fontsize=12)
    ax1.set_title("Courbe de Loss", fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    ax1.set_xlim(1, len(epochs))

    # ── Accuracy ──
    ax2.plot(epochs, train_acc, label='Train Acc', color='#2196F3', linewidth=2)
    ax2.plot(epochs, val_acc,   label='Val Acc',   color='#4CAF50', linewidth=2, linestyle='--')
    best_epoch = int(np.argmax(val_acc)) + 1
    best_acc   = max(val_acc)
    ax2.axvline(x=best_epoch, color='gray', linestyle=':', alpha=0.7)
    ax2.scatter([best_epoch], [best_acc], color='red', zorder=5, s=80,
                label=f'Best: {best_acc:.1f}% (ep.{best_epoch})')
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Courbe d'Accuracy", fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    ax2.set_xlim(1, len(epochs))
    ax2.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  training_curves.png sauvegardé")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)

    print("="*55)
    print("  ÉVALUATION COMPLÈTE — Transformer ASL")
    print("="*55)

    # 1. Charger modèle
    model = load_model()

    # 2. Générer dataset d'évaluation
    print(f"\n📂 Génération dataset évaluation ({SAMPLES_EVAL} samples/lettre)...")
    X_eval, y_eval = generate_eval_dataset()
    print(f"   Total : {len(X_eval)} échantillons")

    # 3. Prédictions
    print("\n🔮 Calcul des prédictions...")
    y_true, y_pred = get_predictions(model, X_eval, y_eval)
    acc = (y_true == y_pred).mean()
    print(f"   Accuracy globale : {acc*100:.2f}%")

    # 4. Graphiques
    plot_confusion_matrix(y_true, y_pred)
    plot_classification_report(y_true, y_pred)
    plot_training_curves()

    print("\n" + "="*55)
    print("  FICHIERS GÉNÉRÉS")
    print("="*55)
    print(" confusion_matrix.png")
    print(" classification_report.png")
    print(" training_curves.png")
    print("\nÉvaluation terminée !")