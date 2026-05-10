"""
=============================================================
  LIPBRIDGE — Transformer ASL from Scratch
=============================================================
  Pipeline complet :
    1. Génération dataset depuis ASL_POSES + augmentation
    2. Transformer Encoder (from scratch, pas de modèle pré-entraîné)
    3. Entraînement + sauvegarde du modèle

  Usage :
      python train_asl_transformer.py

  Output :
      asl_transformer.pth   → modèle entraîné
      asl_training_log.json → courbes loss/accuracy
=============================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import math
import os

# ============================================================
# CONFIGURATION
# ============================================================
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS             = 60
BATCH_SIZE         = 128
SAMPLES_PER_LETTER = 1200
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
LR           = 3e-4
VAL_SPLIT    = 0.15
TEST_SPLIT   = 0.10
# Architecture Transformer
D_MODEL      = 128   # dimension embeddings
N_HEADS      = 8     # têtes d'attention
N_LAYERS     = 4     # couches encoder
D_FF         = 256   # dimension feed-forward
DROPOUT      = 0.2
N_LANDMARKS  = 21    # points de la main
N_COORDS     = 2     # x, y (les poses sont en 2D)
N_CLASSES    = 26    # lettres A-Z

print(f"Device : {DEVICE}")
print(f"Transformer : {N_LAYERS} layers, {N_HEADS} heads, d_model={D_MODEL}")

# ============================================================
# ASL_POSES — coordonnées (x,y) des 21 landmarks par lettre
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
    "I": [  # Petit doigt levé uniquement
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.53,0.42),
        (0.53,0.58),(0.52,0.47),(0.51,0.42),(0.50,0.39),
        (0.59,0.56),(0.58,0.45),(0.57,0.40),(0.56,0.37),
        (0.65,0.58),(0.64,0.47),(0.63,0.42),(0.62,0.39),
        (0.70,0.62),(0.70,0.38),(0.70,0.20),(0.70,0.08),
    ],
    "J": [  # Petit doigt levé + mouvement (comme I mais décalé)
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.53,0.42),
        (0.53,0.58),(0.52,0.47),(0.51,0.42),(0.50,0.39),
        (0.59,0.56),(0.58,0.45),(0.57,0.40),(0.56,0.37),
        (0.65,0.60),(0.64,0.49),(0.63,0.44),(0.62,0.41),
        (0.72,0.60),(0.74,0.42),(0.76,0.25),(0.78,0.10),
    ],
    "K": [  # Index + Majeur levés, pouce entre eux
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
    "X": [  # Index courbé en crochet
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
    "Z": [  # Index pointé, trace un Z dans l'air
        (0.50,0.80),(0.44,0.63),(0.46,0.52),(0.50,0.46),(0.53,0.42),
        (0.53,0.57),(0.48,0.35),(0.44,0.18),(0.40,0.05),
        (0.59,0.56),(0.58,0.45),(0.57,0.40),(0.56,0.37),
        (0.65,0.58),(0.64,0.47),(0.63,0.42),(0.62,0.39),
        (0.70,0.62),(0.69,0.52),(0.68,0.46),(0.67,0.42),
    ],
}

LETTERS     = sorted(ASL_POSES.keys())
LABEL_TO_IDX = {l: i for i, l in enumerate(LETTERS)}
IDX_TO_LABEL = {i: l for l, i in LABEL_TO_IDX.items()}


# ============================================================
# ÉTAPE 1 — GÉNÉRATION DU DATASET SYNTHÉTIQUE
# ============================================================
def normalize_landmarks(landmarks):
    """
    Normalise les landmarks :
    - Centre sur le poignet (point 0)
    - Divise par la distance max → invariant taille/position
    """
    pts = np.array(landmarks, dtype=np.float32)  # (21, 2)
    wrist = pts[0]
    pts = pts - wrist
    max_dist = np.max(np.linalg.norm(pts, axis=1)) + 1e-8
    pts = pts / max_dist
    return pts


def augment_pose(landmarks, n_samples):
    """
    Génère n_samples variantes augmentées d'une pose ASL.
    Techniques :
      - Bruit gaussien (simule imprécision détection)
      - Rotation aléatoire ±25°
      - Échelle aléatoire ±15%
      - Translation aléatoire légère
      - Flip horizontal
    """
    samples = []
    base = normalize_landmarks(landmarks)

    for i in range(n_samples):
        pts = base.copy()

        # 1. Bruit gaussien
        pts += np.random.normal(0, 0.015, pts.shape).astype(np.float32)

        # 2. Rotation aléatoire
        angle = np.random.uniform(-25, 25)
        rad   = np.radians(angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        x_new = pts[:, 0] * cos_a - pts[:, 1] * sin_a
        y_new = pts[:, 0] * sin_a + pts[:, 1] * cos_a
        pts[:, 0] = x_new
        pts[:, 1] = y_new

        # 3. Échelle aléatoire
        scale = np.random.uniform(0.85, 1.15)
        pts  *= scale

        # 4. Translation légère
        pts[:, 0] += np.random.uniform(-0.05, 0.05)
        pts[:, 1] += np.random.uniform(-0.05, 0.05)

        # 5. Flip horizontal (50% du temps)
        if np.random.random() > 0.5:
            pts[:, 0] = -pts[:, 0]

        samples.append(pts)

    return samples  # liste de (21, 2)


def generate_dataset():
    """
    Génère le dataset complet depuis ASL_POSES.
    Retourne X (N, 21, 2) et y (N,)
    """
    print("\n" + "="*55)
    print("  GÉNÉRATION DU DATASET SYNTHÉTIQUE ASL")
    print("="*55)

    all_X = []
    all_y = []

    for letter in LETTERS:
        pose     = ASL_POSES[letter]
        label    = LABEL_TO_IDX[letter]
        samples  = augment_pose(pose, SAMPLES_PER_LETTER)

        all_X.extend(samples)
        all_y.extend([label] * SAMPLES_PER_LETTER)
        print(f"  [{letter}] {SAMPLES_PER_LETTER} échantillons générés")

    X = np.array(all_X, dtype=np.float32)   # (N, 21, 2)
    y = np.array(all_y, dtype=np.int64)     # (N,)

    # Mélanger
    idx = np.random.permutation(len(X))
    X   = X[idx]
    y   = y[idx]

    print(f"\n  ✅ Dataset total : {len(X)} échantillons")
    print(f"  Shape X : {X.shape}  →  (N, 21 landmarks, 2 coords)")
    print(f"  Shape y : {y.shape}")
    return X, y


def split_dataset(X, y):
    """Split train / val / test"""
    n      = len(X)
    n_test = int(n * TEST_SPLIT)
    n_val  = int(n * VAL_SPLIT)

    X_test,  y_test  = X[:n_test],        y[:n_test]
    X_val,   y_val   = X[n_test:n_test+n_val], y[n_test:n_test+n_val]
    X_train, y_train = X[n_test+n_val:],  y[n_test+n_val:]

    print(f"\n  Split dataset :")
    print(f"    Train : {len(X_train)}")
    print(f"    Val   : {len(X_val)}")
    print(f"    Test  : {len(X_test)}")
    return X_train, y_train, X_val, y_val, X_test, y_test


# ============================================================
# ÉTAPE 2 — DATASET PYTORCH
# ============================================================
class ASLDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)  # (N, 21, 2)
        self.y = torch.tensor(y, dtype=torch.long)     # (N,)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================
# ÉTAPE 3 — ARCHITECTURE TRANSFORMER (from scratch)
# ============================================================

class PositionalEncoding(nn.Module):
    """
    Encodage positionnel sinusoïdal.
    Donne au modèle l'information sur l'ordre des landmarks
    (poignet=0, pouce=1-4, index=5-8, etc.)
    """
    def __init__(self, d_model, max_len=21, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Matrice de positions (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x : (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class ASLTransformer(nn.Module):
    """
    Transformer Encoder pour classification de lettres ASL.

    Architecture :
        Input  (batch, 21, 2)           ← 21 landmarks, coords x,y
           ↓
        Linear Projection (2 → d_model) ← projette dans l'espace d'embedding
           ↓
        Positional Encoding             ← encode la position de chaque landmark
           ↓
        Transformer Encoder × N_LAYERS  ← Multi-Head Attention + FFN
           ↓
        Global Average Pooling          ← agrège les 21 tokens en 1 vecteur
           ↓
        MLP Classifier                  ← prédit la lettre (26 classes)
           ↓
        Output (batch, 26)
    """
    def __init__(self, n_landmarks=21, n_coords=2, d_model=128,
                 n_heads=8, n_layers=4, d_ff=256,
                 n_classes=26, dropout=0.2):
        super().__init__()

        # 1. Projection des coordonnées vers l'espace d_model
        self.input_projection = nn.Sequential(
            nn.Linear(n_coords, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU()
        )

        # 2. Encodage positionnel
        self.pos_encoding = PositionalEncoding(d_model, max_len=n_landmarks, dropout=dropout)

        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',      # GELU plus performant que ReLU ici
            batch_first=True,       # (batch, seq, features)
            norm_first=True         # Pre-LN : plus stable à l'entraînement
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model)
        )

        # 4. Classificateur MLP
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes)
        )

        # Initialisation des poids
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        # x : (batch, 21, 2)

        # Projection
        x = self.input_projection(x)        # (batch, 21, d_model)

        # Encodage positionnel
        x = self.pos_encoding(x)            # (batch, 21, d_model)

        # Transformer Encoder
        x = self.transformer(x)             # (batch, 21, d_model)

        # Global Average Pooling sur les 21 landmarks
        x = x.mean(dim=1)                   # (batch, d_model)

        # Classification
        x = self.classifier(x)              # (batch, 26)
        return x

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# ÉTAPE 4 — ENTRAÎNEMENT
# ============================================================
def train_epoch(model, loader, optimizer, criterion, scheduler=None):
    model.train()
    total_loss = 0
    correct    = 0
    total      = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()

        # Gradient clipping — évite l'explosion du gradient
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        if scheduler:
            scheduler.step()

        total_loss += loss.item() * len(y_batch)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y_batch).sum().item()
        total      += len(y_batch)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    correct    = 0
    total      = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        logits      = model(X_batch)
        loss        = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y_batch).sum().item()
        total      += len(y_batch)

    return total_loss / total, correct / total


def train():
    # ── Génération dataset ───────────────────────────────
    X, y = generate_dataset()
    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(X, y)

    train_ds = ASLDataset(X_train, y_train)
    val_ds   = ASLDataset(X_val,   y_val)
    test_ds  = ASLDataset(X_test,  y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Modèle ───────────────────────────────────────────
    model = ASLTransformer(
        n_landmarks=N_LANDMARKS,
        n_coords=N_COORDS,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        n_classes=N_CLASSES,
        dropout=DROPOUT
    ).to(DEVICE)

    print(f"\n{'='*55}")
    print(f"  MODÈLE TRANSFORMER ASL")
    print(f"{'='*55}")
    print(f"  Paramètres total : {model.count_parameters():,}")
    print(f"  Layers           : {N_LAYERS}")
    print(f"  Heads            : {N_HEADS}")
    print(f"  d_model          : {D_MODEL}")
    print(f"  d_ff             : {D_FF}")

    # ── Optimiseur + Scheduler ───────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # OneCycleLR : monte puis descend le LR — très efficace
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LR,
        steps_per_epoch=len(train_loader),
        epochs=EPOCHS,
        pct_start=0.1
    )

    # ── Boucle entraînement ──────────────────────────────
    print(f"\n{'='*55}")
    print(f"  ENTRAÎNEMENT — {EPOCHS} epochs")
    print(f"{'='*55}")
    print(f"  {'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>7}")
    print(f"  {'-'*55}")

    best_val_acc = 0.0
    log = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, scheduler)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion)

        log["train_loss"].append(train_loss)
        log["train_acc"].append(train_acc)
        log["val_loss"].append(val_loss)
        log["val_acc"].append(val_acc)

        # Sauvegarder le meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "val_acc":      val_acc,
                "config": {
                    "n_landmarks": N_LANDMARKS,
                    "n_coords":    N_COORDS,
                    "d_model":     D_MODEL,
                    "n_heads":     N_HEADS,
                    "n_layers":    N_LAYERS,
                    "d_ff":        D_FF,
                    "n_classes":   N_CLASSES,
                    "dropout":     DROPOUT,
                    "letters":     LETTERS,
                }
            }, "asl_transformer.pth")
            saved = "💾"
        else:
            saved = ""

        if epoch % 5 == 0 or epoch == 1:
            print(f"  {epoch:>6} | {train_loss:>10.4f} | {train_acc*100:>8.2f}% | {val_loss:>8.4f} | {val_acc*100:>6.2f}% {saved}")

    # ── Évaluation finale ────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  RÉSULTATS FINAUX")
    print(f"{'='*55}")

    # Charger le meilleur modèle
    checkpoint = torch.load("asl_transformer.pth", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])

    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"  Meilleure Val Acc  : {best_val_acc*100:.2f}%")
    print(f"  Test Accuracy      : {test_acc*100:.2f}%")
    print(f"  Test Loss          : {test_loss:.4f}")
    print(f"\n  💾 Modèle sauvegardé : asl_transformer.pth")

    # Sauvegarder log
    with open("asl_training_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"  📊 Log sauvegardé  : asl_training_log.json")

    # ── Test rapide par lettre ───────────────────────────
    print(f"\n{'='*55}")
    print(f"  TEST PAR LETTRE (depuis les poses originales)")
    print(f"{'='*55}")
    model.eval()
    correct_letters = 0
    with torch.no_grad():
        for letter in LETTERS:
            pose = normalize_landmarks(ASL_POSES[letter])
            x    = torch.tensor(pose, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            out  = model(x)
            pred = IDX_TO_LABEL[out.argmax(dim=1).item()]
            ok   = "✅" if pred == letter else "❌"
            if pred == letter:
                correct_letters += 1
            print(f"  {ok} {letter} → prédit : {pred}")

    print(f"\n  Score lettres originales : {correct_letters}/26 ({correct_letters/26*100:.0f}%)")
    print(f"\n✅ Entraînement terminé !")

    return model


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    model = train()