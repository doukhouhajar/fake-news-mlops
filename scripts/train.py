import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm

# Configuration
DATA_DIR = "data"
MODEL_DIR = "models"
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
BATCH_SIZE = 64
EPOCHS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data(split: str) -> pd.DataFrame:
    """
    Lit `<split>.tsv` dans DATA_DIR sans header, en lui donnant manuellement 14 colonnes
    """
    col_names = [
        "id",
        "label",
        "statement",
        "subject",
        "speaker",
        "speaker_title",
        "state",
        "party",
        "barely_true_counts",
        "false_counts",
        "half_true_counts",
        "mostly_true_counts",
        "pants_on_fire_counts",
        "context",
    ]
    path = os.path.join(DATA_DIR, f"{split}.tsv")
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

    print(f"[load_data] Fichier {split}.tsv chargé → colonnes = {list(df.columns)}")
    print(df[["id", "label", "statement"]].head(3))
    return df


def tokenize(text: str) -> list[str]:
    return text.lower().split()


class FakeNewsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab, max_len: int = 100):
        """
        texts  : liste de strings (colonne "statement")
        labels : liste d'entiers (0 ou 1)
        vocab  : objet GloVe modifié, contenant 'pad' et 'unk' dans vocab.stoi
        max_len: longueur max en tokens
        """
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        tokens = tokenize(self.texts[idx])
        # Pour chaque token, récupérer l'indice GloVe ou 'unk'
        indices = [
            self.vocab.stoi.get(tok, self.vocab.stoi["unk"]) for tok in tokens
        ][: self.max_len]

        # Padding si nécessaire
        if len(indices) < self.max_len:
            pad_idx = self.vocab.stoi["pad"]
            indices += [pad_idx] * (self.max_len - len(indices))

        x = torch.tensor(indices, dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        output_dim: int,
        embeddings: torch.Tensor,
    ):
        """
        vocab_size   : taille du vocabulaire (len(glove.stoi))
        embedding_dim: dimension des embeddings GloVe (100)
        hidden_dim   : nombre d'unités cachées dans chaque LSTM
        output_dim   : 2 (fake vs real)
        embeddings   : torch.Tensor de shape (vocab_size, embedding_dim)
        """
        super(BiLSTMClassifier, self).__init__()
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=False)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape : (batch_size, max_len)
        embedded = self.embedding(x)  # → (batch_size, max_len, embedding_dim)
        lstm_out, _ = self.lstm(embedded)  # → (batch_size, max_len, hidden_dim*2)
        out = lstm_out[:, -1, :]  # on prend la dernière sortie temporelle
        out = self.dropout(out)
        return self.fc(out)  # → (batch_size, output_dim)


def main():
    print("Loading datasets...")
    train_df = load_data("train")
    valid_df = load_data("valid")

    # ------------------------------------------------------------------
    # Mapping binaire des labels
    # ------------------------------------------------------------------
    label_map = {
        "true": 0,
        "mostly-true": 0,
        "false": 1,
        "half-true": 1,
        "barely-true": 1,
        "pants-fire": 1,
    }

    train_df["label_id"] = train_df["label"].map(label_map)
    valid_df["label_id"] = valid_df["label"].map(label_map)

    if train_df["label_id"].isnull().any():
        raise ValueError(
            "Certains labels de train.tsv n'ont pas été mappés ! Vérifie label_map."
        )
    if valid_df["label_id"].isnull().any():
        raise ValueError(
            "Certains labels de valid.tsv n'ont pas été mappés ! Vérifie label_map."
        )

    # ------------------------------------------------------------------
    # Chargement et modification de GloVe pour ajouter le token 'pad'
    # ------------------------------------------------------------------
    print("Building vocabulary using GloVe...")
    from torchtext.vocab import GloVe

    glove = GloVe(name="6B", dim=EMBEDDING_DIM)
    # glove.stoi contient les tokens originaux, glove.vectors shape = (vocab_size, 100)

    # 1) Construire un vecteur de 'pad' = zeros
    pad_vector = torch.zeros(1, EMBEDDING_DIM)
    # 2) Concaténer devant la matrice existante
    new_embeddings = torch.cat([pad_vector, glove.vectors], dim=0)
    # 3) Reconstruire un nouveau stoi décalé de +1 pour chaque token existant
    new_stoi = {token: idx + 1 for token, idx in glove.stoi.items()}
    # 4) Ajouter 'pad' à l'indice 0
    new_stoi["pad"] = 0
    # 5) S'assurer que 'unk' existe : si 'unk' n'était pas dans glove.stoi, on l'ajoute
    new_stoi["unk"] = new_stoi.get("unk", len(new_stoi))
    # 6) Remplacer dans l'objet glove
    glove.stoi = new_stoi
    glove.vectors = new_embeddings

    # ------------------------------------------------------------------
    # Préparation des Datasets et DataLoaders
    # ------------------------------------------------------------------
    print("Preparing datasets...")
    train_dataset = FakeNewsDataset(
        texts=train_df["statement"].tolist(),
        labels=train_df["label_id"].tolist(),
        vocab=glove,
        max_len=100,
    )
    valid_dataset = FakeNewsDataset(
        texts=valid_df["statement"].tolist(),
        labels=valid_df["label_id"].tolist(),
        vocab=glove,
        max_len=100,
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ------------------------------------------------------------------
    # Initialisation du modèle, de la loss et de l'optimiseur
    # ------------------------------------------------------------------
    print("Initializing model...")
    model = BiLSTMClassifier(
        vocab_size=len(glove.stoi),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=2,
        embeddings=glove.vectors,
    )
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # ------------------------------------------------------------------
    # Boucle d'entraînement + validation
    # ------------------------------------------------------------------
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"[EPOCH {epoch+1}] Training loss: {avg_loss:.4f}")

        # Validation
        model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        f1 = f1_score(all_labels, all_preds, average="weighted")
        print(classification_report(all_labels, all_preds, digits=4))
        print(f"[EPOCH {epoch+1}] Weighted F1 Score: {f1:.4f}")

    # ------------------------------------------------------------------
    # Sauvegarde du modèle
    # ------------------------------------------------------------------
    print("Saving model...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "bilstm_glove_model.pt"))
    print("[OK] Model saved.")


if __name__ == "__main__":
    main()