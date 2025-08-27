import os
import sys
import torch
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from torchtext.vocab import GloVe

try:
    from scripts.train import BiLSTMClassifier, FakeNewsDataset, tokenize, EMBEDDING_DIM, HIDDEN_DIM, DEVICE
except ImportError:
    sys.path.append(os.path.join(os.path.dirname(__file__)))
    from train import BiLSTMClassifier, FakeNewsDataset, tokenize, EMBEDDING_DIM, HIDDEN_DIM, DEVICE

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

MODEL_PATH = "models/bilstm_glove_model.pt"
DATA_DIR = "data"
BATCH_SIZE = 64
MAX_LEN = 100

def load_test_data():
    """Charge les données de test avec la même structure que train.py"""
    col_names = [
        "id", "label", "statement", "subject", "speaker", 
        "speaker_title", "state", "party", "barely_true_counts", 
        "false_counts", "half_true_counts", "mostly_true_counts", 
        "pants_on_fire_counts", "context"
    ]
    
    path = os.path.join(DATA_DIR, "test.tsv")
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=col_names,
        on_bad_lines="skip",
        engine="python",
        dtype={
            "id": str,
            "label": str,
            "statement": str,
            "subject": str,
            "speaker": str,
            "speaker_title": str,
            "state": str,
            "party": str,
            "barely_true_counts": float,
            "false_counts": float,
            "half_true_counts": float,
            "mostly_true_counts": float,
            "pants_on_fire_counts": float,
            "context": str,
        },
    )
    
    print(f"[load_test_data] Fichier test.tsv chargé → {len(df)} échantillons")
    print(f"Colonnes: {list(df.columns)}")
    return df

def prepare_glove_vocab():
    """Prépare le vocabulaire GloVe avec les mêmes modifications que train.py"""
    print("Chargement des embeddings GloVe...")
    glove = GloVe(name="6B", dim=EMBEDDING_DIM)
    
    # Reproduire exactement les modifications de train.py
    pad_vector = torch.zeros(1, EMBEDDING_DIM)
    new_embeddings = torch.cat([pad_vector, glove.vectors], dim=0)
    new_stoi = {token: idx + 1 for token, idx in glove.stoi.items()}
    new_stoi["pad"] = 0
    new_stoi["unk"] = new_stoi.get("unk", len(new_stoi))
    
    glove.stoi = new_stoi
    glove.vectors = new_embeddings
    
    print(f"Vocabulaire GloVe modifié: {len(glove.stoi)} tokens")
    return glove

def create_confusion_matrix_plot(y_true, y_pred, class_names, save_path="monitoring/confusion_matrix.png"):
    """Crée et sauvegarde une matrice de confusion"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Matrice de Confusion')
    plt.xlabel('Prédictions')
    plt.ylabel('Vraies étiquettes')
    
    # Créer le dossier si nécessaire
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Matrice de confusion sauvegardée: {save_path}")

def analyze_predictions_by_category(test_df, predictions, labels):
    """Analyse les prédictions par catégorie de labels originaux"""
    # Ajouter les prédictions au DataFrame
    test_df_copy = test_df.copy()
    test_df_copy['predicted'] = predictions
    test_df_copy['true_binary'] = labels
    
    # Analyser par label original
    label_analysis = {}
    for original_label in test_df_copy['label'].unique():
        subset = test_df_copy[test_df_copy['label'] == original_label]
        if len(subset) > 0:
            accuracy = (subset['predicted'] == subset['true_binary']).mean()
            label_analysis[original_label] = {
                'count': len(subset),
                'accuracy': accuracy,
                'fake_predicted': (subset['predicted'] == 1).sum(),
                'real_predicted': (subset['predicted'] == 0).sum()
            }
    
    print("\n=== ANALYSE PAR CATÉGORIE ORIGINALE ===")
    for label, stats in label_analysis.items():
        print(f"{label}:")
        print(f"  Échantillons: {stats['count']}")
        print(f"  Précision: {stats['accuracy']:.3f}")
        print(f"  Prédits comme Fake: {stats['fake_predicted']}")
        print(f"  Prédits comme Real: {stats['real_predicted']}")
    
    return label_analysis

def main():
    print("=== ÉVALUATION DU MODÈLE BILSTM ===")
    
    # Vérifier que le modèle existe
    if not os.path.exists(MODEL_PATH):
        print(f"ERREUR: Modèle non trouvé à {MODEL_PATH}")
        print("Exécutez d'abord: python scripts/train.py")
        return
    
    print("Chargement des données de test...")
    test_df = load_test_data()
    
    # Mapping des labels (même logique que train.py)
    label_map = {
        "true": 0,
        "mostly-true": 0,
        "false": 1,
        "half-true": 1,
        "barely-true": 1,
        "pants-fire": 1,
    }
    
    test_df["label_id"] = test_df["label"].map(label_map)
    
    if test_df["label_id"].isnull().any():
        print("ATTENTION: Certains labels n'ont pas été mappés!")
        print("Labels non mappés:", test_df[test_df["label_id"].isnull()]["label"].unique())
        # Supprimer les lignes avec des labels non mappés
        test_df = test_df.dropna(subset=["label_id"])
    
    print(f"Données de test après mapping: {len(test_df)} échantillons")
    print(f"Distribution des classes:")
    print(test_df["label_id"].value_counts().sort_index())
    
    # Préparer le vocabulaire GloVe
    glove = prepare_glove_vocab()
    
    print("Préparation du dataset de test...")
    test_dataset = FakeNewsDataset(
        texts=test_df["statement"].tolist(),
        labels=test_df["label_id"].astype(int).tolist(),
        vocab=glove,
        max_len=MAX_LEN
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print("Chargement du modèle BiLSTM...")
    model = BiLSTMClassifier(
        vocab_size=len(glove.stoi),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=2,
        embeddings=glove.vectors
    )
    
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    
    print("Évaluation en cours...")
    all_preds, all_labels = [], []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            
            # Probabilités
            probs = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())
            
            # Prédictions
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calcul des métriques
    f1_weighted = f1_score(all_labels, all_preds, average="weighted")
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    accuracy = sum(1 for i, j in zip(all_labels, all_preds) if i == j) / len(all_labels)
    
    print("\n=== RÉSULTATS D'ÉVALUATION ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score (weighted): {f1_weighted:.4f}")
    print(f"F1 Score (macro): {f1_macro:.4f}")
    
    print("\n=== RAPPORT DE CLASSIFICATION DÉTAILLÉ ===")
    class_names = ["Real News", "Fake News"]
    print(classification_report(
        all_labels, all_preds, 
        target_names=class_names,
        digits=4
    ))
    
    # Créer la matrice de confusion
    create_confusion_matrix_plot(all_labels, all_preds, class_names)
    
    # Analyse par catégorie originale
    analyze_predictions_by_category(test_df, all_preds, all_labels)
    
    # Analyse des confidences
    confidences = [max(prob) for prob in all_probs]
    print(f"\n=== ANALYSE DES CONFIDENCES ===")
    print(f"Confidence moyenne: {np.mean(confidences):.4f}")
    print(f"Confidence médiane: {np.median(confidences):.4f}")
    print(f"Confidence min: {np.min(confidences):.4f}")
    print(f"Confidence max: {np.max(confidences):.4f}")
    
    # Sauvegarder les résultats
    os.makedirs("monitoring", exist_ok=True)
    results = {
        "accuracy": accuracy,
        "f1_weighted": f1_weighted,
        "f1_macro": f1_macro,
        "avg_confidence": float(np.mean(confidences)),
        "total_samples": len(all_labels),
        "class_distribution": {
            "real": int(sum(1 for l in all_labels if l == 0)),
            "fake": int(sum(1 for l in all_labels if l == 1))
        }
    }
    
    with open("monitoring/evaluation_results.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\nRésultats sauvegardés dans monitoring/evaluation_results.json")
    print(f"[MÉTRIQUE FINALE] F1 Score: {f1_weighted:.4f}")

if __name__ == "__main__":
    main()