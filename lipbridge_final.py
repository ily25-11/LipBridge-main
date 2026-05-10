import os
os.environ["PATH"] += r";C:\Users\hp\miniconda3\Library\bin"

import cv2
import numpy as np
import whisper
import sounddevice as sd
import scipy.io.wavfile as wav
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import threading
import time
import re
import math
import torch
import torch.nn as nn

# ============================================================
# CONFIGURATION
# ============================================================
SAMPLE_RATE    = 16000
RECORD_SECONDS = 5
MODEL_PATH     = "face_landmarker.task"
ASL_MODEL_PATH = "asl_transformer.pth"

LIPS_LANDMARKS = [
    61,84,17,314,405,320,307,375,321,308,324,318,
    402,317,14,87,178,88,95,185,40,39,37,0,267,
    269,270,409,291,146,91,181,84
]

# ============================================================
# POSES ASL — utilisées pour afficher le skeleton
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

# Connexions entre landmarks
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

# ============================================================
# TRANSFORMER ASL — architecture identique à train_asl_transformer.py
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
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class ASLTransformer(nn.Module):
    def __init__(self, n_landmarks=21, n_coords=2, d_model=128,
                 n_heads=8, n_layers=4, d_ff=256,
                 n_classes=26, dropout=0.2):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(n_coords, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU()
        )
        self.pos_encoding = PositionalEncoding(d_model, max_len=n_landmarks, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers,
            norm=nn.LayerNorm(d_model)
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
        x = self.classifier(x)
        return x


# ============================================================
# CHARGEMENT DU TRANSFORMER
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
asl_transformer = None

def load_transformer():
    global asl_transformer
    if not os.path.exists(ASL_MODEL_PATH):
        print(f"⚠️  Modèle {ASL_MODEL_PATH} introuvable — mode ASL_POSES activé")
        return False
    try:
        checkpoint = torch.load(ASL_MODEL_PATH, map_location=DEVICE)
        cfg = checkpoint["config"]
        asl_transformer = ASLTransformer(
            n_landmarks=cfg["n_landmarks"],
            n_coords=cfg["n_coords"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            d_ff=cfg["d_ff"],
            n_classes=cfg["n_classes"],
            dropout=cfg["dropout"]
        ).to(DEVICE)
        asl_transformer.load_state_dict(checkpoint["model_state"])
        asl_transformer.eval()
        print(f"✅ Transformer ASL chargé ! (Val Acc: {checkpoint['val_acc']*100:.1f}%)")
        return True
    except Exception as e:
        print(f"⚠️  Erreur chargement Transformer : {e}")
        return False


def normalize_landmarks(landmarks):
    """Normalise les landmarks comme pendant l'entraînement"""
    pts = np.array(landmarks, dtype=np.float32)
    wrist = pts[0]
    pts = pts - wrist
    max_dist = np.max(np.linalg.norm(pts, axis=1)) + 1e-8
    pts = pts / max_dist
    return pts


@torch.no_grad()
def predict_letter(letter):
    """
    Prédit la lettre ASL via le Transformer.
    Entrée  : lettre (str) ex "A"
    Sortie  : lettre prédite (str) + confiance (float)
    """
    if asl_transformer is None or letter not in ASL_POSES:
        return letter, 1.0

    pose = normalize_landmarks(ASL_POSES[letter])
    x = torch.tensor(pose, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    logits = asl_transformer(x)
    probs  = torch.softmax(logits, dim=1)
    conf, pred_idx = probs.max(dim=1)
    pred_letter = IDX_TO_LABEL[pred_idx.item()]
    return pred_letter, conf.item()


# ============================================================
# FONCTIONS AFFICHAGE
# ============================================================
def draw_hand_skeleton(canvas, landmarks, width, height,
                       color_joints=(0,212,255), color_bones=(0,150,200)):
    points = [(int(x*width), int(y*height)) for (x,y) in landmarks]
    for (a, b) in HAND_CONNECTIONS:
        if a < len(points) and b < len(points):
            cv2.line(canvas, points[a], points[b], color_bones, 3)
    for i, (px, py) in enumerate(points):
        if i == 0:
            cv2.circle(canvas, (px,py), 10, color_joints, -1)
            cv2.circle(canvas, (px,py), 10, (255,255,255), 2)
        elif i in [4,8,12,16,20]:
            cv2.circle(canvas, (px,py), 8, (255,255,100), -1)
            cv2.circle(canvas, (px,py), 8, color_joints, 2)
        else:
            cv2.circle(canvas, (px,py), 6, color_joints, -1)
    return canvas


# ============================================================
# INIT MEDIAPIPE FACE
# ============================================================
import urllib.request, ssl
ssl_context = ssl._create_unverified_context()
if not os.path.exists(MODEL_PATH):
    print("📥 Téléchargement MediaPipe face landmarker...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH
    )

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options, num_faces=1,
    min_face_detection_confidence=0.5
)
detector = vision.FaceLandmarker.create_from_options(options)
print("✅ MediaPipe prêt !")

# Chargement Whisper
print("📥 Chargement Whisper medium...")
whisper_model = whisper.load_model("medium")
print("✅ Whisper prêt !")

# Chargement Transformer ASL
transformer_loaded = load_transformer()

# ============================================================
# FONCTIONS
# ============================================================
def extract_lips(frame):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = detector.detect(mp_image)
    if not results.face_landmarks:
        return None, None
    landmarks = results.face_landmarks[0]
    xs = [int(landmarks[i].x * w) for i in LIPS_LANDMARKS]
    ys = [int(landmarks[i].y * h) for i in LIPS_LANDMARKS]
    x1=max(0,min(xs)-15); x2=min(w,max(xs)+15)
    y1=max(0,min(ys)-15); y2=min(h,max(ys)+15)
    lip = frame[y1:y2, x1:x2]
    return (lip if lip.size > 0 else None), (x1,y1,x2,y2)


def record_and_transcribe():
    global recognized_text, asl_sequence, recording
    recording = True
    audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE, channels=1, dtype='int16')
    sd.wait()
    wav.write("temp_audio.wav", SAMPLE_RATE, audio)
    recording = False

    # Bypass ffmpeg
    audio_float = audio.flatten().astype(np.float32) / 32768.0
    result = whisper_model.transcribe(
        audio_float, language="en", fp16=False, temperature=0
    )
    recognized_text = result['text'].strip()
    print(f"\n✅ Reconnu : {recognized_text}")

    # Construire séquence lettre par lettre
    # Le Transformer prédit chaque lettre depuis ses landmarks ASL
    words = re.sub(r'[^\w\s]', '', recognized_text.lower()).split()
    sequence = []
    for word in words:
        for ch in word.upper():
            if ch in ASL_POSES:
                # ← ICI : le Transformer valide/prédit la lettre
                pred_letter, confidence = predict_letter(ch)
                sequence.append((ch, word, pred_letter, confidence))
        sequence.append((' ', '', ' ', 1.0))
    asl_sequence = sequence
    print(f"🤟 Séquence : {[s[0] for s in sequence if s[0] != ' ']}")
    if transformer_loaded:
        print(f"🧠 Transformer actif — prédictions en cours...")


# ============================================================
# BOUCLE PRINCIPALE
# ============================================================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

recognized_text = ""
asl_sequence    = []
recording       = False
speech_thread   = None
anim_index      = 0
anim_timer      = time.time()
ANIM_SPEED      = 0.5

print("\n✅ LipBridge + Transformer ASL prêt !")
print("ESPACE → Parler | Q → Quitter")
if transformer_loaded:
    print("🧠 Mode : Transformer ASL activé")
else:
    print("📋 Mode : ASL_POSES statiques (Transformer non trouvé)")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    now   = time.time()

    # Lèvres
    lip, lip_box = extract_lips(frame)
    lip_detected = lip is not None

    # Animation séquence ASL
    current_letter    = ""
    current_word      = ""
    current_pred      = ""
    current_conf      = 1.0

    if asl_sequence:
        if now - anim_timer > ANIM_SPEED:
            anim_index = (anim_index + 1) % len(asl_sequence)
            anim_timer = now
        entry          = asl_sequence[anim_index]
        current_letter = entry[0]
        current_word   = entry[1]
        current_pred   = entry[2]
        current_conf   = entry[3]

    # ── Canvas principal ───────────────────────────────────
    canvas = np.zeros((520, 960, 3), dtype=np.uint8)
    canvas[:] = (12, 12, 30)

    # Webcam gauche
    cam = cv2.resize(frame, (580, 435))
    canvas[45:480, 0:580] = cam

    # Header
    cv2.rectangle(canvas, (0,0), (960,45), (8,8,45), -1)
    cv2.putText(canvas, "LIPBRIDGE", (10,33),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,212,255), 2)
    cv2.putText(canvas, "Speech → Transformer → ASL", (210,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100,100,180), 1)
    status = "● LIPS DETECTED" if lip_detected else "○ NO FACE"
    color  = (0,255,100) if lip_detected else (0,80,255)
    cv2.putText(canvas, status, (400,32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    if recording:
        cv2.putText(canvas, "● REC", (820,32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    # Rectangle lèvres
    if lip_box and lip_detected:
        scale_x = 580/640; scale_y = 435/480
        x1,y1,x2,y2 = lip_box
        x1=int(x1*scale_x); x2=int(x2*scale_x)
        y1=int(y1*scale_y+45); y2=int(y2*scale_y+45)
        cv2.rectangle(canvas, (x1,y1), (x2,y2), (0,212,255), 3)
        cv2.putText(canvas, "LIPS", (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,212,255), 1)

    # ── Panneau ASL droite ─────────────────────────────────
    cv2.rectangle(canvas, (588,45), (960,520), (18,18,45), -1)
    cv2.line(canvas, (588,45), (588,520), (0,212,255), 2)

    # Titre panneau
    mode_txt = "🧠 TRANSFORMER" if transformer_loaded else "📋 STATIC"
    cv2.putText(canvas, f"ASL  {mode_txt}", (600,75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,212,255), 2)
    cv2.line(canvas, (598,85), (952,85), (0,80,120), 1)

    # Zone skeleton
    sign_canvas = np.zeros((280, 360, 3), dtype=np.uint8)
    sign_canvas[:] = (20,20,50)

    # Afficher la pose ASL de la lettre courante
    display_letter = current_letter
    if current_letter and current_letter != ' ' and current_letter in ASL_POSES:
        draw_hand_skeleton(sign_canvas, ASL_POSES[display_letter], 360, 280)
        cv2.putText(sign_canvas, current_letter, (285, 155),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.2, (0,212,255), 5)

    elif current_letter == ' ':
        cv2.putText(sign_canvas, "[ SPACE ]", (70, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60,60,100), 2)

    cv2.rectangle(sign_canvas, (0,0), (359,279), (0,100,150), 2)
    canvas[95:375, 596:956] = sign_canvas

    # ── Info Transformer ───────────────────────────────────
    if transformer_loaded and current_letter and current_letter != ' ':
        # Confiance en couleur
        conf_color = (0,255,100) if current_conf > 0.8 else (0,165,255) if current_conf > 0.5 else (0,0,255)
        conf_txt = f"Confiance: {current_conf*100:.0f}%"
        cv2.putText(canvas, conf_txt, (608, 390),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 2)

        # Prédiction Transformer
        pred_txt = f"Transformer: {current_pred}"
        pred_color = (0,255,100) if current_pred == current_letter else (0,165,255)
        cv2.putText(canvas, pred_txt, (608, 415),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, pred_color, 2)

    # Mot en cours
    cv2.putText(canvas, f"Word: {current_word.upper()}", (608, 440),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # Lettres du mot — lettre active en surbrillance
    if current_word:
        letters = current_word.upper()
        sp = min(28, 340 // max(len(letters),1))
        for i, ch in enumerate(letters):
            col   = (0,212,255) if ch == current_letter else (60,60,100)
            size  = 0.9 if ch == current_letter else 0.65
            thick = 2 if ch == current_letter else 1
            cv2.putText(canvas, ch, (608 + i*sp, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, size, col, thick)

    # Texte reconnu
    cv2.rectangle(canvas, (0,480), (588,520), (8,8,30), -1)
    txt = recognized_text[:55] if recognized_text else "Appuyez ESPACE pour parler..."
    cv2.putText(canvas, txt, (10,508),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    # Instructions
    cv2.rectangle(canvas, (588,480), (960,520), (8,8,30), -1)
    cv2.putText(canvas, "SPACE=Speak  Q=Quit", (608,508),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,150), 1)

    cv2.imshow("LipBridge", canvas)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(' ') and not recording:
        asl_sequence = []
        anim_index   = 0
        if speech_thread is None or not speech_thread.is_alive():
            speech_thread = threading.Thread(target=record_and_transcribe)
            speech_thread.start()
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("LipBridge terminé !")