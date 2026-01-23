import numpy as np 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def calculate_metrics(y_true, y_pred_proba, threshold=0.5):
    """
    Calcule toutes les métriques clés pour la détection de Deepfakes.
    
    Args:
        y_true: Liste des vrais labels (0=Fake, 1=Real par exemple)
        y_pred_proba: Liste des probabilités sorties par le modèle
        threshold: Seuil de décision (par défaut 0.5)
        
    Returns:
        Dictionnaire contenant les scores.
    """

    # convertitr la probabitlite en classe binaire(0, 1)
    y_pred = [1 if p > threshold else 0 for p in y_pred_proba]
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division = 0),
        "recall": recall_score(y_true, y_pred, zero_division= 0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }

    #ROC_AUC
    try:
        metrics["auc_score"] = roc_auc_score(y_true, y_pred_proba)
    except ValueError:
        metrics["auc_score"] = 0.0
        return metrics
    

def print_metric_report(metrics):
    """Affiche un rapport propre dans la console."""
    print("\n" + "="*30)
    print("📊 RAPPORT DE PERFORMANCE")
    print("="*30)
    print(f"✅ Accuracy  : {metrics['accuracy']:.4f}")
    print(f"🎯 Precision : {metrics['precision']:.4f}")
    print(f"🔍 Recall    : {metrics['recall']:.4f}")
    print(f"⚖️ F1-Score  : {metrics['f1_score']:.4f}")
    print(f"📈 AUC       : {metrics['auc_score']:.4f}")
    print("="*30 + "\n")


