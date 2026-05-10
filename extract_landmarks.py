"""
=============================================================
  LIPBRIDGE — Étape 1 : Extraction des Landmarks ASL
=============================================================
  Dataset attendu : ASL Alphabet Kaggle
  Structure :
      asl_dataset/
          A/ *.jpg
          B/ *.jpg
          ...
          Z/ *.jpg

  Output :
      asl_landmarks.npz       →  X (N, 21, 3)  +  y (N,)  +  labels
      asl_landmarks_stats.json →  résumé du dataset

  Usage :
      python extract_landmarks.py --dataset ./asl_dataset --output ./asl_landmarks.npz
      python extract_landmarks.py --verify-only ./asl_landmarks.npz
=============================================================
"""

import cv2
import numpy as np
import mediapipe as mp
import os
import argparse
import json
import urllib.request
import ssl
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LABEL_TO_IDX = {l: i for i, l in enumerate(LETTERS)}
IMG_SIZE = 224
MIN_CONFIDENCE = 0.5
MAX_IMAGES_PER_CLASS = 3000
HAND_MODEL_PATH = "hand_landmarker.task"

# ============================================================
# TÉLÉCHARGEMENT MODÈLE SI ABSENT
# ============================================================
ssl_context = ssl._create_unverified_context()
if not os.path.exists(HAND_MODEL_PATH):
    print("📥 Téléchargement hand_landmarker.task (~25MB)...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        HAND_MODEL_PATH
    )
    print("✅ Modèle téléchargé !")

# ============================================================
# INIT MEDIAPIPE HANDS — nouvelle API Tasks (0.10+)
# ============================================================
hand_base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
hand_options = mp_vision.HandLandmarkerOptions(
    base_options=hand_base_options,
    num_hands=1,
    min_hand_detection_confidence=MIN_CONFIDENCE,
    min_hand_presence_confidence=MIN_CONFIDENCE,
    min_tracking_confidence=MIN_CONFIDENCE
)
hands_detector = mp_vision.HandLandmarker.create_from_options(hand_options)
print("✅ MediaPipe Hands prêt !")


# ============================================================
# FONCTIONS
# ============================================================
def extract_hand_landmarks(image_path):
    """
    Extrait les 21 landmarks 3D de la main depuis une image.
    Retourne un array (21, 3) normalisé ou None si pas de main détectée.

    Landmarks MediaPipe :
        0     = poignet
        1-4   = pouce (base → bout)
        5-8   = index
        9-12  = majeur
        13-16 = annulaire
        17-20 = auriculaire
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = hands_detector.detect(mp_image)

    if not results.hand_landmarks:
        return None

    hand = results.hand_landmarks[0]

    # Extraire x, y, z pour chaque landmark (21 points)
    landmarks = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand],
        dtype=np.float32
    )  # shape (21, 3)

    # Normalisation relative au poignet (landmark 0)
    # → rend le modèle invariant à la position dans l'image
    wrist = landmarks[0]
    landmarks = landmarks - wrist

    # Normalisation par la distance max
    # → rend le modèle invariant à la taille de la main
    max_dist = np.max(np.linalg.norm(landmarks, axis=1)) + 1e-8
    landmarks = landmarks / max_dist

    return landmarks  # (21, 3) normalisé


def augment_landmarks(landmarks):
    """
    Data augmentation sur les landmarks :
    - Bruit gaussien léger
    - Rotations légères ±10° et ±15°
    - Flip horizontal (simule main gauche/droite)
    Retourne une liste de 6 variantes augmentées (sans l'original).
    """
    augmented = []

    # 1. Bruit gaussien léger
    noise = landmarks.copy()
    noise[:, :2] += np.random.normal(0, 0.01, (21, 2)).astype(np.float32)
    augmented.append(noise)

    # 2. Rotations légères
    for angle_deg in [-15, -10, 10, 15]:
        angle_rad = np.radians(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        rot = landmarks.copy()
        x = rot[:, 0] * cos_a - rot[:, 1] * sin_a
        y = rot[:, 0] * sin_a + rot[:, 1] * cos_a
        rot[:, 0] = x
        rot[:, 1] = y
        augmented.append(rot)

    # 3. Flip horizontal (x → -x)
    flipped = landmarks.copy()
    flipped[:, 0] = -flipped[:, 0]
    augmented.append(flipped)

    return augmented  # 6 variantes


def process_dataset(dataset_path, output_path, augment=True):
    """
    Parcourt le dataset, extrait les landmarks, et sauvegarde en .npz
    """
    all_landmarks = []
    all_labels = []
    stats = {}

    print("\n" + "="*55)
    print("  EXTRACTION DES LANDMARKS ASL")
    print("="*55)

    total_found = 0
    total_missed = 0

    for letter in LETTERS:
        letter_dir = os.path.join(dataset_path, letter)

        # Chercher aussi en minuscule
        if not os.path.isdir(letter_dir):
            letter_dir = os.path.join(dataset_path, letter.lower())
        if not os.path.isdir(letter_dir):
            print(f"  ⚠️  Dossier manquant : {letter}")
            stats[letter] = {"found": 0, "missed": 0, "total": 0}
            continue

        # Lister les images
        images = [
            f for f in os.listdir(letter_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]

        # Limiter le nombre d'images par classe
        if len(images) > MAX_IMAGES_PER_CLASS:
            np.random.shuffle(images)
            images = images[:MAX_IMAGES_PER_CLASS]

        found = 0
        missed = 0

        print(f"\n  [{letter}] {len(images)} images...")
        for img_file in tqdm(images, desc=f"    {letter}", ncols=60):
            img_path = os.path.join(letter_dir, img_file)
            landmarks = extract_hand_landmarks(img_path)

            if landmarks is None:
                missed += 1
                continue

            # Ajouter l'original
            all_landmarks.append(landmarks)
            all_labels.append(LABEL_TO_IDX[letter])
            found += 1

            # Data augmentation (6 variantes supplémentaires)
            if augment:
                for aug in augment_landmarks(landmarks):
                    all_landmarks.append(aug)
                    all_labels.append(LABEL_TO_IDX[letter])

        stats[letter] = {
            "images_raw": len(images),
            "found": found,
            "missed": missed,
            "augmented_total": found * (7 if augment else 1)
        }

        total_found += found
        total_missed += missed
        print(f"    ✅ {found} extraits | ❌ {missed} ratés")

    # Convertir en numpy
    X = np.array(all_landmarks, dtype=np.float32)  # (N, 21, 3)
    y = np.array(all_labels, dtype=np.int64)        # (N,)

    # Mélanger
    idx = np.random.permutation(len(X))
    X = X[idx]
    y = y[idx]

    # Sauvegarder
    np.savez_compressed(
        output_path,
        X=X,
        y=y,
        labels=np.array(LETTERS)
    )

    # ── Stats finales ────────────────────────────────────
    print("\n" + "="*55)
    print("  RÉSUMÉ")
    print("="*55)
    print(f"  Total échantillons     : {len(X)}")
    print(f"  Images avec main       : {total_found}")
    print(f"  Images sans main       : {total_missed}")
    detection_rate = 100 * total_found / (total_found + total_missed + 1e-8)
    print(f"  Taux détection         : {detection_rate:.1f}%")
    print(f"  Shape X                : {X.shape}  →  (N, 21 landmarks, 3 coords)")
    print(f"  Shape y                : {y.shape}")
    print(f"  Classes                : {len(LETTERS)} lettres")
    print(f"\n  💾 Sauvegardé : {output_path}")

    # Distribution par classe
    print("\n  Distribution par classe :")
    for letter in LETTERS:
        idx_l = LABEL_TO_IDX[letter]
        count = int(np.sum(y == idx_l))
        bar = "█" * (count // 500)
        print(f"    {letter} : {count:6d}  {bar}")

    # Sauvegarder stats JSON
    stats_path = output_path.replace(".npz", "_stats.json")
    with open(stats_path, "w") as f:
        json.dump({
            "total_samples": int(len(X)),
            "total_found": int(total_found),
            "total_missed": int(total_missed),
            "detection_rate": float(detection_rate),
            "shape_X": list(X.shape),
            "augmentation": augment,
            "per_letter": stats
        }, f, indent=2)
    print(f"  📊 Stats JSON : {stats_path}")

    return X, y


def verify_npz(npz_path):
    """Vérifier que le fichier .npz est correct"""
    print(f"\n🔍 Vérification : {npz_path}")
    data = np.load(npz_path, allow_pickle=True)
    X = data['X']
    y = data['y']
    labels = data['labels']
    print(f"   X shape     : {X.shape}")
    print(f"   y shape     : {y.shape}")
    print(f"   Labels      : {list(labels)}")
    print(f"   X min/max   : {X.min():.3f} / {X.max():.3f}")
    print(f"   Classes     : {np.unique(y)}")
    print(f"   Samples/cls : ~{len(X) // len(np.unique(y))}")
    print("   ✅ Fichier valide !")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extraction landmarks ASL pour Transformer"
    )
    parser.add_argument(
        "--dataset", type=str, default="./asl_dataset",
        help="Chemin vers le dossier du dataset ASL (avec sous-dossiers A/, B/, ...)"
    )
    parser.add_argument(
        "--output", type=str, default="./asl_landmarks.npz",
        help="Fichier de sortie .npz"
    )
    parser.add_argument(
        "--no-augment", action="store_true",
        help="Désactiver la data augmentation"
    )
    parser.add_argument(
        "--verify-only", type=str, default=None,
        help="Vérifier un fichier .npz existant sans extraire"
    )
    args = parser.parse_args()

    if args.verify_only:
        verify_npz(args.verify_only)
    else:
        X, y = process_dataset(
            dataset_path=args.dataset,
            output_path=args.output,
            augment=not args.no_augment
        )
        verify_npz(args.output)

    print("\n✅ Terminé !")