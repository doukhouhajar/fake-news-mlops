import pandas as pd
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

DATA_DIR = "data"
SAVE_DIR = "data"
MAX_FEATURES = 5000

def load_data(file_name):
    """
    Lit un TSV sans header (header=None) et lui donne 14 noms de colonnes.
    """
    path = os.path.join(DATA_DIR, file_name)
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=[
            "id", 
            "label", 
            "statement",  
            "subject", 
            "speaker", 
            "speaker_title", 
            "state", 
            "party",
            "num1", 
            "num2", 
            "num3", 
            "num4", 
            "num5", 
            "context"
        ],
        dtype={
            "id": str,
            "label": str,
            "statement": str,  
            "subject": str,
            "speaker": str,
            "speaker_title": str,
            "state": str,
            "party": str,
            "num1": float,
            "num2": float,
            "num3": float,
            "num4": float,
            "num5": float,
            "context": str
        },
        on_bad_lines="skip",
        engine="python"
    )

    print(f"[load_data] Fichier {file_name} → colonnes : {list(df.columns)}")
    print(df.head(2))
    return df


def clean_text(text: str) -> str:
    """
    Nettoie le texte : minuscules, sans ponctuation, sans chiffres, sans espaces multiples.
    """
    if pd.isna(text) or text == "":
        return ""
    
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie la colonne 'statement' (pas 'text').
    """
    if "statement" not in df.columns:
        raise KeyError("La colonne 'statement' n'existe pas dans df. Vérifiez la lecture du TSV.")
    
    print("[preprocess_dataframe] Nettoyage de la colonne 'statement'...")
    df["statement"] = df["statement"].astype(str).apply(clean_text)
    return df


def vectorize_text(train_texts, valid_texts, test_texts):
    """
    Crée un TfidfVectorizer, fit/transform sur train_texts, transform sur valid/test.
    """
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        stop_words='english',
        ngram_range=(1, 2),  # Uni + bigrams pour de meilleures performances
        min_df=2,  # Ignore les mots qui apparaissent moins de 2 fois
        max_df=0.95  # Ignore les mots qui apparaissent dans plus de 95% des docs
    )
    
    X_train = vectorizer.fit_transform(train_texts)
    X_valid = vectorizer.transform(valid_texts)
    X_test = vectorizer.transform(test_texts)

    # Créer le dossier si nécessaire
    os.makedirs(SAVE_DIR, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(SAVE_DIR, "tfidf_vectorizer.pkl"))
    
    print(f"TF-IDF vectorizer sauvegardé avec {len(vectorizer.vocabulary_)} features")
    return X_train, X_valid, X_test


def main():
    print("Chargement des données...")
    train_df = load_data("train.tsv")
    valid_df = load_data("valid.tsv")
    test_df = load_data("test.tsv")

    print("Nettoyage des textes...")
    train_df = preprocess_dataframe(train_df)
    valid_df = preprocess_dataframe(valid_df)
    test_df = preprocess_dataframe(test_df)

    print("Vectorisation TF-IDF...")
    X_train, X_valid, X_test = vectorize_text(
        train_df["statement"],  
        valid_df["statement"], 
        test_df["statement"]
    )

    print("Sauvegarde des données transformées...")
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    joblib.dump(
        (X_train, train_df["label"]),
        os.path.join(SAVE_DIR, "train.pkl")
    )
    joblib.dump(
        (X_valid, valid_df["label"]),
        os.path.join(SAVE_DIR, "valid.pkl")
    )
    joblib.dump(
        (X_test, test_df["label"]),
        os.path.join(SAVE_DIR, "test.pkl")
    )

    print(f"Prétraitement terminé. Fichiers enregistrés dans {SAVE_DIR}")
    print(f"Shapes - Train: {X_train.shape}, Valid: {X_valid.shape}, Test: {X_test.shape}")


if __name__ == "__main__":
    main()