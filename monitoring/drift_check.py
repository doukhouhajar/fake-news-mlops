import os
import pandas as pd
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import DatasetDriftMetric, ColumnDriftMetric
import numpy as np
from datetime import datetime

def load_reference_data():
    """Charge les données de référence (train.tsv)"""
    return pd.read_csv(
        "data/train.tsv", 
        sep='\t', 
        header=None,
        names=[
            "id", "label", "statement", "subject", "speaker", 
            "speaker_title", "state", "party", "num1", "num2", 
            "num3", "num4", "num5", "context"
        ],
        dtype={"statement": str, "label": str},
        on_bad_lines="skip"
    )

def load_current_data():
    """Charge les données actuelles (live_data.tsv ou recent data)"""
    current_file = "data/live_data.tsv"
    
    # Si le fichier live_data n'existe pas, utiliser les données de test
    if not os.path.exists(current_file):
        print(f"Fichier {current_file} introuvable. Utilisation de test.tsv...")
        current_file = "data/test.tsv"
    
    return pd.read_csv(
        current_file, 
        sep='\t', 
        header=None,
        names=[
            "id", "label", "statement", "subject", "speaker", 
            "speaker_title", "state", "party", "num1", "num2", 
            "num3", "num4", "num5", "context"
        ],
        dtype={"statement": str, "label": str},
        on_bad_lines="skip"
    )

def preprocess_for_drift(df):
    """Préprocesse les données pour l'analyse de drift"""
    # Nettoyer les textes vides ou NaN
    df = df.dropna(subset=['statement'])
    df = df[df['statement'].str.strip() != '']
    
    # Ajouter des features dérivées pour l'analyse
    df['text_length'] = df['statement'].str.len()
    df['word_count'] = df['statement'].str.split().str.len()
    df['avg_word_length'] = df['statement'].apply(
        lambda x: np.mean([len(word) for word in str(x).split()]) if str(x).split() else 0
    )
    
    return df

def generate_drift_report():
    """Génère un rapport de drift complet"""
    print("Chargement des données de référence...")
    ref_df = load_reference_data()
    
    print("Chargement des données actuelles...")
    cur_df = load_current_data()
    
    print("Préprocessing des données...")
    ref_df = preprocess_for_drift(ref_df)
    cur_df = preprocess_for_drift(cur_df)
    
    # Limiter à un échantillon pour les performances
    if len(ref_df) > 5000:
        ref_df = ref_df.sample(n=5000, random_state=42)
    if len(cur_df) > 5000:
        cur_df = cur_df.sample(n=5000, random_state=42)
    
    print(f"Données de référence: {len(ref_df)} échantillons")
    print(f"Données actuelles: {len(cur_df)} échantillons")
    
    # Sélectionner les colonnes numériques pour l'analyse
    numeric_columns = ['text_length', 'word_count', 'avg_word_length']
    
    # Garder seulement les colonnes communes
    ref_data = ref_df[numeric_columns]
    cur_data = cur_df[numeric_columns]
    
    # Configuration du mapping des colonnes pour Evidently
    column_mapping = ColumnMapping()
    column_mapping.numerical_features = numeric_columns
    
    # Créer le rapport de drift - version simplifiée compatible
    print("Génération du rapport de drift...")
    try:
        report = Report(metrics=[
            DataDriftPreset()
        ])
        
        report.run(
            reference_data=ref_data, 
            current_data=cur_data,
            column_mapping=column_mapping
        )
        
        # Créer le dossier monitoring si nécessaire
        os.makedirs("monitoring", exist_ok=True)
        
        # Sauvegarder le rapport
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = f"monitoring/drift_report_{timestamp}.html"
        report.save_html(report_path)
        
        print(f"Rapport de drift sauvegardé: {report_path}")
        
        # Afficher un résumé
        print("\n--- RÉSUMÉ DU DRIFT ---")
        try:
            report_dict = report.as_dict()
            drift_detected = report_dict['metrics'][0]['result']['dataset_drift']
            print(f"Drift détecté: {drift_detected}")
        except (KeyError, IndexError):
            print("Résumé du drift non disponible dans cette version")
        
    except Exception as e:
        print(f"Erreur lors de la génération du rapport: {e}")
        print("Tentative avec un rapport encore plus simple...")
        
        # Version ultra-simplifiée en cas d'erreur
        try:
            simple_report = Report(metrics=[DatasetDriftMetric()])
            simple_report.run(
                reference_data=ref_data, 
                current_data=cur_data,
                column_mapping=column_mapping
            )
            simple_report.save_html("monitoring/drift_report_simple.html")
            print("Rapport simplifié généré: monitoring/drift_report_simple.html")
        except Exception as e2:
            print(f"Même le rapport simplifié a échoué: {e2}")
            print("Génération d'un rapport manuel...")
            
            # Analyse manuelle basique
            manual_analysis(ref_data, cur_data)

def manual_analysis(ref_data, cur_data):
    """Analyse manuelle du drift en cas d'échec d'Evidently"""
    print("\n=== ANALYSE MANUELLE DU DRIFT ===")
    
    for col in ref_data.columns:
        ref_mean = ref_data[col].mean()
        cur_mean = cur_data[col].mean()
        ref_std = ref_data[col].std()
        cur_std = cur_data[col].std()
        
        # Calcul du pourcentage de changement
        mean_change = abs((cur_mean - ref_mean) / ref_mean) * 100 if ref_mean != 0 else 0
        std_change = abs((cur_std - ref_std) / ref_std) * 100 if ref_std != 0 else 0
        
        print(f"\n{col}:")
        print(f"  Moyenne: {ref_mean:.2f} -> {cur_mean:.2f} ({mean_change:.1f}% changement)")
        print(f"  Écart-type: {ref_std:.2f} -> {cur_std:.2f} ({std_change:.1f}% changement)")
        
        # Seuil simple pour détecter le drift
        if mean_change > 10 or std_change > 15:
            print(f"  ⚠️  DRIFT POTENTIEL détecté pour {col}")
    
    # Sauvegarder les résultats
    os.makedirs("monitoring", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    with open(f"monitoring/manual_drift_analysis_{timestamp}.txt", "w") as f:
        f.write("=== ANALYSE MANUELLE DU DRIFT ===\n\n")
        for col in ref_data.columns:
            ref_mean = ref_data[col].mean()
            cur_mean = cur_data[col].mean()
            ref_std = ref_data[col].std()
            cur_std = cur_data[col].std()
            mean_change = abs((cur_mean - ref_mean) / ref_mean) * 100 if ref_mean != 0 else 0
            std_change = abs((cur_std - ref_std) / ref_std) * 100 if ref_std != 0 else 0
            
            f.write(f"{col}:\n")
            f.write(f"  Moyenne: {ref_mean:.2f} -> {cur_mean:.2f} ({mean_change:.1f}% changement)\n")
            f.write(f"  Écart-type: {ref_std:.2f} -> {cur_std:.2f} ({std_change:.1f}% changement)\n")
            if mean_change > 10 or std_change > 15:
                f.write(f"  DRIFT POTENTIEL détecté pour {col}\n")
            f.write("\n")

def main():
    print("=== ANALYSE DE DRIFT DES DONNÉES ===")
    generate_drift_report()

if __name__ == "__main__":
    main()