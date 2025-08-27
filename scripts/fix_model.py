#!/usr/bin/env python3


import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from torchtext.vocab import GloVe
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
BATCH_SIZE = 32
EPOCHS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def tokenize(text: str) -> list[str]:
    return text.lower().split()

class FakeNewsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab, max_len: int = 100):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        tokens = tokenize(self.texts[idx])
        indices = [
            self.vocab.stoi.get(tok, self.vocab.stoi["unk"]) for tok in tokens
        ][: self.max_len]

        if len(indices) < self.max_len:
            pad_idx = self.vocab.stoi["pad"]
            indices += [pad_idx] * (self.max_len - len(indices))

        x = torch.tensor(indices, dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

class ImprovedBiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, output_dim: int, embeddings: torch.Tensor):
        super(ImprovedBiLSTMClassifier, self).__init__()
        
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=False)
        
        # LSTM bidirectionnel avec dropout
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )
        
        # Attention simple
        self.attention = nn.Linear(hidden_dim * 2, 1)
        
        # Couches de classification avec normalisation
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        
        # Attention mechanism simple
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        attended = torch.sum(attention_weights * lstm_out, dim=1)
        
        return self.classifier(attended)

def load_and_balance_data():
    """Charger et équilibrer les données"""
    print("Chargement des données...")
    
    # Charger les données d'entraînement
    train_df = pd.read_csv("data/train.tsv", sep='\t', header=None,
                          names=["id", "label", "statement", "subject", "speaker", 
                                "speaker_title", "state", "party", "barely_true_counts",
                                "false_counts", "half_true_counts", "mostly_true_counts", 
                                "pants_on_fire_counts", "context"])
    
    # Mapping des labels
    label_map = {
        "true": 0,
        "mostly-true": 0,
        "false": 1,
        "half-true": 1,
        "barely-true": 1,
        "pants-fire": 1,
    }
    
    train_df["label_id"] = train_df["label"].map(label_map)
    train_df = train_df.dropna(subset=["label_id", "statement"])
    
    print(f"Données originales: {train_df['label_id'].value_counts().sort_index()}")
    
    # ÉQUILIBRAGE CRITIQUE : Sous-échantillonnage de la classe majoritaire
    class_counts = train_df['label_id'].value_counts()
    min_count = class_counts.min()
    
    print(f"Équilibrage à {min_count} échantillons par classe...")
    
    balanced_dfs = []
    for label in [0, 1]:
        class_df = train_df[train_df['label_id'] == label]
        if len(class_df) > min_count:
            sampled_df = class_df.sample(n=min_count, random_state=42)
        else:
            sampled_df = class_df
        balanced_dfs.append(sampled_df)
    
    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Données équilibrées: {balanced_df['label_id'].value_counts().sort_index()}")
    
    texts = balanced_df["statement"].tolist()
    labels = balanced_df["label_id"].astype(int).tolist()
    
    return texts, labels

def setup_glove():
    """Configurer GloVe avec padding"""
    print("Configuration de GloVe...")
    glove = GloVe(name="6B", dim=EMBEDDING_DIM)
    
    # Ajouter le token pad
    pad_vector = torch.zeros(1, EMBEDDING_DIM)
    new_embeddings = torch.cat([pad_vector, glove.vectors], dim=0)
    new_stoi = {token: idx + 1 for token, idx in glove.stoi.items()}
    new_stoi["pad"] = 0
    new_stoi["unk"] = new_stoi.get("unk", len(new_stoi))
    
    glove.stoi = new_stoi
    glove.vectors = new_embeddings
    
    return glove

def train_balanced_model():
    """Entraîner un modèle équilibré"""
    print("=" * 50)
    print("CORRECTION DU BIAIS DU MODÈLE")
    print("=" * 50)
    
    # Charger et équilibrer les données
    texts, labels = load_and_balance_data()
    
    # Split train/validation
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"Train: {len(X_train)}, Validation: {len(X_val)}")
    
    # Setup GloVe
    glove = setup_glove()
    
    # Datasets
    train_dataset = FakeNewsDataset(X_train, y_train, glove)
    val_dataset = FakeNewsDataset(X_val, y_val, glove)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Modèle amélioré
    model = ImprovedBiLSTMClassifier(
        vocab_size=len(glove.stoi),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=2,
        embeddings=glove.vectors
    ).to(DEVICE)
    
    # Loss avec pondération des classes
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights_tensor = torch.FloatTensor(class_weights).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    # Optimiseur avec learning rate adaptatif
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)
    
    print("Démarrage de l'entraînement...")
    
    best_f1 = 0.0
    best_balanced_acc = 0.0
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        total_loss = 0.0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for inputs, labels in train_pbar:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            total_loss += loss.item()
            
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_preds, val_labels = [], []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        # Métriques
        f1 = f1_score(val_labels, val_preds, average='weighted')
        
        # Calculer l'accuracy balanced (important pour éviter le biais)
        from sklearn.metrics import balanced_accuracy_score
        balanced_acc = balanced_accuracy_score(val_labels, val_preds)
        
        print(f"\nEpoch {epoch+1}/{EPOCHS}:")
        print(f"  Loss: {avg_loss:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  Balanced Accuracy: {balanced_acc:.4f}")
        
        # Rapport détaillé
        if epoch % 2 == 0:
            print("\nRapport détaillé:")
            print(classification_report(val_labels, val_preds, 
                                      target_names=["Real News", "Fake News"], 
                                      digits=4, zero_division=0))
        
        scheduler.step(balanced_acc)
        
        # Sauvegarder le meilleur modèle basé sur balanced accuracy
        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            best_f1 = f1
            
            # Sauvegarder
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/bilstm_glove_model.pt")
            print(f"   Nouveau meilleur modèle sauvé! Balanced Acc: {balanced_acc:.4f}")
    
    print(f"\n Entraînement terminé!")
    print(f" Meilleur Balanced Accuracy: {best_balanced_acc:.4f}")
    print(f" Meilleur F1-Score: {best_f1:.4f}")
    
    return model

def test_model_predictions():
    """Tester le modèle avec des exemples"""
    print("\n" + "=" * 50)
    print("TEST DU MODÈLE CORRIGÉ")
    print("=" * 50)
    
    # Charger le modèle
    glove = setup_glove()
    model = ImprovedBiLSTMClassifier(
        vocab_size=len(glove.stoi),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=2,
        embeddings=glove.vectors
    ).to(DEVICE)
    
    model.load_state_dict(torch.load("models/bilstm_glove_model.pt", map_location=DEVICE))
    model.eval()
    
    # Tests avec des exemples variés
    test_texts = [
        "Scientists publish breakthrough research in peer-reviewed journal",
        "Aliens invaded Earth last night according to unreliable sources",
        "Government announces new economic policy after cabinet meeting",
        "Miracle cure discovered that doctors don't want you to know",
        "Local school wins state championship in annual competition",
        "Breaking: World ending tomorrow says anonymous insider",
        "Research shows climate change effects on agriculture",
        "Secret government conspiracy revealed by whistleblower"
    ]
    
    print("Tests de prédiction:")
    print("-" * 80)
    
    for text in test_texts:
        # Preprocessing
        tokens = tokenize(text)
        indices = [glove.stoi.get(tok, glove.stoi["unk"]) for tok in tokens][:100]
        
        if len(indices) < 100:
            indices += [glove.stoi["pad"]] * (100 - len(indices))
        
        tensor_input = torch.tensor(indices, dtype=torch.long).unsqueeze(0).to(DEVICE)
        
        # Prédiction
        with torch.no_grad():
            output = model(tensor_input)
            probs = torch.softmax(output, dim=1)
            prediction = torch.argmax(probs, dim=1).item()
            confidence = probs[0][prediction].item()
        
        label = " FAKE" if prediction == 1 else " REAL"
        print(f"{label} ({confidence:.3f}) | {text[:60]}...")
    
    print("-" * 80)

def main():
    print("CORRECTION DU BIAIS DU MODÈLE FAKE NEWS")
    print()
    
    choice = input("Voulez-vous (1) Entraîner un nouveau modèle ou (2) Tester le modèle actuel? [1/2]: ").strip()
    
    if choice == "1":
        model = train_balanced_model()
        print("\nTest du nouveau modèle...")
        test_model_predictions()
        
        print("\nREDÉMARREZ VOTRE API pour utiliser le nouveau modèle")
     
        
    elif choice == "2":
        if os.path.exists("models/bilstm_glove_model.pt"):
            test_model_predictions()
        else:
            print(" Aucun modèle trouvé. Entraînez d'abord un modèle.")
    
    else:
        print("Choix invalide")

if __name__ == "__main__":
    main()