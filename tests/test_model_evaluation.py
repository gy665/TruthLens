"""
Evaluation complete du modele TruthLens DeepFake Detector.

Usage:
    pytest tests/test_model_evaluation.py -v
    python tests/test_model_evaluation.py
"""

import io
import os
import sys
import time

# Force UTF-8 pour eviter UnicodeEncodeError sur Windows (cp1252)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pytest
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.architecture import DeepFakeDetector
from src.utils.config import MODELS_DIR

# ---------------------------------------------------------------------------
# Chemins et constantes
# ---------------------------------------------------------------------------

MODEL_PATH = os.path.join(MODELS_DIR, "deepfake_model_v1.pth")
TEST_DATA_DIR = os.path.join("data", "raw", "dataset_kaggle", "test")
VALID_DATA_DIR = os.path.join("data", "raw", "dataset_kaggle", "valid")

SAMPLE_SIZE = 600       # images évaluées (représentatives, rapides sur CPU)
BATCH_SIZE = 32
DECISION_THRESHOLD = 0.5

# Seuils minimaux attendus (tests échouent en dessous)
MIN_ACCURACY = 0.80
MIN_AUC = 0.90
MIN_F1 = 0.75

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Fixtures partagées
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    """Charge le modèle une seule fois pour tous les tests du module."""
    assert os.path.exists(MODEL_PATH), (
        f"Modèle introuvable : {MODEL_PATH}\n"
        "Lancez d'abord : python -m src.models.training"
    )
    m = DeepFakeDetector(pretrained=False).to(DEVICE)
    m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    m.eval()
    return m


@pytest.fixture(scope="module")
def test_predictions(model):
    """
    Effectue les inférences sur un échantillon du set de test.
    Retourne (y_true, y_pred_proba, elapsed_seconds, class_to_idx).
    """
    assert os.path.exists(TEST_DATA_DIR), (
        f"Dataset de test introuvable : {TEST_DATA_DIR}"
    )

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(TEST_DATA_DIR, transform=transform)
    step = max(1, len(dataset) // SAMPLE_SIZE)
    indices = list(range(0, len(dataset), step))[:SAMPLE_SIZE]
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    y_true, y_pred_proba = [], []
    t0 = time.time()

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            out = model(imgs).squeeze(1).cpu().numpy()
            y_pred_proba.extend(out.tolist())
            y_true.extend(labels.numpy().tolist())

    elapsed = time.time() - t0
    return y_true, y_pred_proba, elapsed, dataset.class_to_idx


# ---------------------------------------------------------------------------
# Tests de santé du modèle
# ---------------------------------------------------------------------------

class TestModelLoading:

    def test_model_file_exists(self):
        """Le fichier .pth doit exister dans models_saved/."""
        assert os.path.exists(MODEL_PATH), f"Modèle manquant : {MODEL_PATH}"

    def test_model_file_not_empty(self):
        """Le fichier doit peser au moins 10 Mo (EfficientNet-B0 ~ 20 Mo)."""
        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        assert size_mb > 10, f"Fichier trop petit : {size_mb:.1f} Mo"

    def test_model_loads_without_error(self, model):
        """Le modèle doit se charger sans exception."""
        assert model is not None

    def test_model_output_shape(self, model):
        """Sortie attendue : (batch, 1) — probabilité entre 0 et 1."""
        dummy = torch.randn(4, 3, 224, 224).to(DEVICE)
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (4, 1), f"Shape incorrecte : {out.shape}"

    def test_model_output_range(self, model):
        """Toutes les sorties doivent être dans [0, 1] (Sigmoid)."""
        dummy = torch.randn(8, 3, 224, 224).to(DEVICE)
        with torch.no_grad():
            out = model(dummy)
        assert out.min().item() >= 0.0
        assert out.max().item() <= 1.0

    def test_dataset_exists(self):
        """Le dossier de test doit exister."""
        assert os.path.exists(TEST_DATA_DIR), f"Dataset manquant : {TEST_DATA_DIR}"

    def test_dataset_has_both_classes(self):
        """Les dossiers Real/ et Fake/ doivent exister."""
        classes = os.listdir(TEST_DATA_DIR)
        assert "Real" in classes, "Dossier Real/ manquant dans le test set"
        assert "Fake" in classes, "Dossier Fake/ manquant dans le test set"


# ---------------------------------------------------------------------------
# Tests de performance
# ---------------------------------------------------------------------------

class TestModelPerformance:

    def test_accuracy_above_threshold(self, test_predictions):
        y_true, y_pred_proba, _, _ = test_predictions
        y_pred = [1 if p > DECISION_THRESHOLD else 0 for p in y_pred_proba]
        acc = accuracy_score(y_true, y_pred)
        print(f"\n  Accuracy : {acc:.4f} (min requis : {MIN_ACCURACY})")
        assert acc >= MIN_ACCURACY, f"Accuracy trop basse : {acc:.4f}"

    def test_auc_roc_above_threshold(self, test_predictions):
        y_true, y_pred_proba, _, _ = test_predictions
        auc = roc_auc_score(y_true, y_pred_proba)
        print(f"\n  AUC-ROC : {auc:.4f} (min requis : {MIN_AUC})")
        assert auc >= MIN_AUC, f"AUC-ROC trop bas : {auc:.4f}"

    def test_f1_score_above_threshold(self, test_predictions):
        y_true, y_pred_proba, _, _ = test_predictions
        y_pred = [1 if p > DECISION_THRESHOLD else 0 for p in y_pred_proba]
        f1 = f1_score(y_true, y_pred, zero_division=0)
        print(f"\n  F1-Score : {f1:.4f} (min requis : {MIN_F1})")
        assert f1 >= MIN_F1, f"F1-Score trop bas : {f1:.4f}"

    def test_no_nan_in_predictions(self, test_predictions):
        """Aucune prédiction NaN autorisée."""
        _, y_pred_proba, _, _ = test_predictions
        assert not any(np.isnan(p) for p in y_pred_proba), "Des NaN détectés dans les prédictions"

    def test_predictions_are_valid_probabilities(self, test_predictions):
        """Toutes les prédictions doivent être dans [0, 1]."""
        _, y_pred_proba, _, _ = test_predictions
        assert all(0.0 <= p <= 1.0 for p in y_pred_proba), "Probabilité hors [0, 1]"

    def test_inference_speed(self, test_predictions):
        """Inférence CPU : moins de 30ms par image en moyenne."""
        _, _, elapsed, _ = test_predictions
        ms_per_img = (elapsed / SAMPLE_SIZE) * 1000
        print(f"\n  Vitesse : {ms_per_img:.1f}ms/image")
        assert ms_per_img < 30, f"Trop lent : {ms_per_img:.1f}ms/image"


# ---------------------------------------------------------------------------
# Rapport complet (exécution directe)
# ---------------------------------------------------------------------------

def run_full_evaluation():
    """Lance l'évaluation complète et affiche un rapport détaillé."""
    print("\n" + "=" * 55)
    print("   RAPPORT D'EVALUATION — TruthLens DeepFake Detector")
    print("=" * 55)

    # Chargement modèle
    if not os.path.exists(MODEL_PATH):
        print(f"[ERREUR] Modèle introuvable : {MODEL_PATH}")
        return
    model = DeepFakeDetector(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    print(f"\nModele  : {MODEL_PATH}")
    print(f"Taille  : {size_mb:.1f} Mo")
    print(f"Device  : {DEVICE}")

    # Chargement dataset
    if not os.path.exists(TEST_DATA_DIR):
        print(f"[ERREUR] Dataset introuvable : {TEST_DATA_DIR}")
        return

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(TEST_DATA_DIR, transform=transform)
    step = max(1, len(dataset) // SAMPLE_SIZE)
    indices = list(range(0, len(dataset), step))[:SAMPLE_SIZE]
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\nDataset : {TEST_DATA_DIR}")
    print(f"Classes : {dataset.class_to_idx}")
    print(f"Total   : {len(dataset)} images  |  Echantillon : {len(indices)}")

    # Inférence
    print("\nInference en cours...")
    y_true, y_pred_proba = [], []
    t0 = time.time()
    with torch.no_grad():
        for imgs, labels in loader:
            out = model(imgs.to(DEVICE)).squeeze(1).cpu().numpy()
            y_pred_proba.extend(out.tolist())
            y_true.extend(labels.numpy().tolist())
    elapsed = time.time() - t0

    y_pred = [1 if p > DECISION_THRESHOLD else 0 for p in y_pred_proba]

    # Métriques
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_proba)
    cm = confusion_matrix(y_true, y_pred)

    ms_per_img = elapsed / len(y_true) * 1000
    fake_idx = dataset.class_to_idx.get("Fake", 0)
    real_idx = dataset.class_to_idx.get("Real", 1)

    print("\n" + "-" * 55)
    print("  METRIQUES DE CLASSIFICATION")
    print("-" * 55)
    print(f"  Accuracy   : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  Precision  : {prec:.4f}  ({prec*100:.1f}%)")
    print(f"  Recall     : {rec:.4f}  ({rec*100:.1f}%)")
    print(f"  F1-Score   : {f1:.4f}  ({f1*100:.1f}%)")
    print(f"  AUC-ROC    : {auc:.4f}  ({auc*100:.1f}%)")

    print("\n" + "-" * 55)
    print("  MATRICE DE CONFUSION")
    print(f"  (0=Fake, 1=Real  |  seuil={DECISION_THRESHOLD})")
    print("-" * 55)
    print(f"               Predit FAKE   Predit REAL")
    print(f"  Vrai FAKE  :   TN={cm[0,0]:>5}       FP={cm[0,1]:>5}")
    print(f"  Vrai REAL  :   FN={cm[1,0]:>5}       TP={cm[1,1]:>5}")

    fake_total = y_true.count(fake_idx)
    real_total = y_true.count(real_idx)
    print(f"\n  Echantillon : {fake_total} Fake  |  {real_total} Real")

    print("\n" + "-" * 55)
    print(f"  VITESSE D'INFERENCE ({str(DEVICE).upper()})")
    print("-" * 55)
    print(f"  Temps total      : {elapsed:.1f}s pour {len(y_true)} images")
    print(f"  Temps par image  : {ms_per_img:.1f}ms")
    print(f"  Throughput       : {len(y_true)/elapsed:.0f} images/seconde")

    print("\n" + "-" * 55)
    print("  VALIDATION DES SEUILS")
    print("-" * 55)
    checks = [
        ("Accuracy >= 80%", acc >= MIN_ACCURACY, f"{acc*100:.1f}%"),
        ("AUC-ROC  >= 90%", auc >= MIN_AUC,      f"{auc*100:.1f}%"),
        ("F1-Score >= 75%", f1  >= MIN_F1,        f"{f1*100:.1f}%"),
        ("Vitesse  < 30ms", ms_per_img < 30,      f"{ms_per_img:.1f}ms"),
    ]
    all_pass = True
    for name, passed, value in checks:
        status = "OK" if passed else "FAIL"
        print(f"  [{status}] {name}  -> {value}")
        if not passed:
            all_pass = False

    print("\n" + "=" * 55)
    if all_pass:
        print("  RESULTAT : TOUS LES TESTS PASSES")
    else:
        print("  RESULTAT : CERTAINS SEUILS NON ATTEINTS")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    run_full_evaluation()
