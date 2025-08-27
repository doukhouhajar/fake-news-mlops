import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from torchtext.vocab import GloVe
import logging
from datetime import datetime
import time
import numpy as np

# -------------------------------
# Configuration du logging
# -------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("FakeNewsAPI")

# -------------------------------
# Paramètres globaux
# -------------------------------
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
MAX_LEN = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "models/bilstm_glove_model.pt"  # Chemin vers le checkpoint entraîné

# -------------------------------
# Initialisation de l’application
# -------------------------------
app = FastAPI(
    title="Fake News Detector API",
    version="2.0",
    description="API de détection de fake news avec ImprovedBiLSTMClassifier"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------
# Définition des modèles
# -------------------------------
class ImprovedBiLSTMClassifier(nn.Module):
    """
    Modèle BiLSTM bidirectionnel avec mécanisme d’attention et couches de classification.
    Architecture identique à celle utilisée pour l’entraînement (fix_model.py).
    """

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, output_dim: int, embeddings: torch.Tensor):
        super(ImprovedBiLSTMClassifier, self).__init__()
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=False)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)                 # (batch_size, MAX_LEN, embedding_dim)
        lstm_out, _ = self.lstm(embedded)            # (batch_size, MAX_LEN, hidden_dim * 2)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)  # (batch_size, MAX_LEN, 1)
        attended = torch.sum(attn_weights * lstm_out, dim=1)           # (batch_size, hidden_dim * 2)
        return self.classifier(attended)             # (batch_size, output_dim)


class BiLSTMClassifier(nn.Module):
    """
    Ancienne architecture simple BiLSTM (fallback).
    Employée uniquement si le modèle improved ne charge pas correctement le checkpoint.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, output_dim: int, embeddings: torch.Tensor):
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
        embedded = self.embedding(x)                 # (batch_size, MAX_LEN, embedding_dim)
        lstm_out, _ = self.lstm(embedded)            # (batch_size, MAX_LEN, hidden_dim * 2)
        last_hidden = lstm_out[:, -1, :]             # (batch_size, hidden_dim * 2)
        out = self.dropout(last_hidden)              # (batch_size, hidden_dim * 2)
        return self.fc(out)                          # (batch_size, output_dim)


# -------------------------------
# Chargement des embeddings GloVe
# -------------------------------
logger.info("Loading GloVe embeddings...")
glove = GloVe(name="6B", dim=EMBEDDING_DIM)

# On ajoute un vecteur pour le token <pad> en index 0
logger.info("Modifying GloVe vocabulary (adding <pad> and <unk>)...")
pad_vector = torch.zeros(1, EMBEDDING_DIM)
new_embeddings = torch.cat([pad_vector, glove.vectors], dim=0)  # (vocab_size + 1, EMBEDDING_DIM)

new_stoi = {token: idx + 1 for token, idx in glove.stoi.items()}  # Décalage de +1
new_stoi["pad"] = 0
# Si "unk" existe déjà, conserver ; sinon ajouter à la fin
if "unk" in glove.stoi:
    new_stoi["unk"] = glove.stoi["unk"] + 1
else:
    new_stoi["unk"] = len(new_stoi)

glove.stoi = new_stoi
glove.vectors = new_embeddings  # Redéfinition des vecteurs

logger.info(f"Vocabulary size after modification: {len(glove.stoi)}")
logger.info(f"Index of 'pad': {glove.stoi['pad']}, index of 'unk': {glove.stoi['unk']}")
logger.info(f"Embeddings tensor shape: {glove.vectors.size()}")

# -------------------------------
# Chargement du modèle PyTorch
# -------------------------------
model = None
model_type = "none"

logger.info("Loading BiLSTM model from checkpoint...")
try:
    # Tentative de chargement du modèle improved
    model = ImprovedBiLSTMClassifier(
        vocab_size=len(glove.stoi),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=2,
        embeddings=glove.vectors
    )
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    model_type = "improved"
    logger.info(" ImprovedBiLSTMClassifier loaded successfully!")
except Exception as e:
    logger.warning(f"Failed to load ImprovedBiLSTMClassifier: {e}")
    logger.info("Trying to load legacy BiLSTMClassifier...")
    try:
        model = BiLSTMClassifier(
            vocab_size=len(glove.stoi),
            embedding_dim=EMBEDDING_DIM,
            hidden_dim=HIDDEN_DIM,
            output_dim=2,
            embeddings=glove.vectors
        )
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()
        model_type = "legacy"
        logger.info(" BiLSTMClassifier (legacy) loaded successfully!")
    except Exception as e2:
        logger.error(f"Failed to load any model from checkpoint: {e2}")
        model = None
        model_type = "none"

# -------------------------------
# Schémas Pydantic
# -------------------------------
class NewsInput(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    input_text: str
    prediction: str
    confidence: float
    processing_time_ms: float | None = None
    timestamp: str | None = None
    model_type: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_type: str
    device: str


# -------------------------------
# Fonction de prétraitement
# -------------------------------
def tokenize(text: str) -> list[str]:
    """
    Tokenization très basique : passage en minuscules puis séparation par espaces.
    On peut améliorer avec un tokenizer plus sophistiqué (e.g. regex, spaCy).
    """
    return text.lower().split()


def preprocess(text: str) -> torch.Tensor:
    """
    Transforme une chaîne de caractères en tenseur d’indices, de longueur MAX_LEN.
    - Tokenize
    - Récupère l’index GloVe ou 'unk'
    - Padding avec l’index 'pad'
    """
    tokens = tokenize(text)
    indices = [glove.stoi.get(tok, glove.stoi["unk"]) for tok in tokens][:MAX_LEN]

    if len(indices) < MAX_LEN:
        pad_idx = glove.stoi["pad"]
        indices += [pad_idx] * (MAX_LEN - len(indices))

    tensor = torch.tensor(indices, dtype=torch.long).unsqueeze(0).to(DEVICE)  # (1, MAX_LEN)
    return tensor


# -------------------------------
# Endpoints FastAPI
# -------------------------------
@app.get("/", summary="Accueil simple")
def root():
    return {
        "message": "Fake News Detector API - Version 2.0",
        "status": "ready" if model is not None else "model_not_loaded",
        "model_type": model_type,
        "device": str(DEVICE),
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, summary="Vérification de la santé de l'API")
def health_check():
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=(model is not None),
        model_type=model_type,
        device=str(DEVICE)
    )


@app.post("/predict", response_model=PredictionResponse, summary="Prédiction d'un texte unique")
def predict(input_data: NewsInput):
    """
    Endpoint d'inférence :
    - Prétraitement  : conversion texte → indices GloVe (pad/unk)
    - Passage dans le modèle (logits bruts)
    - Softmax manuel (NumPy) pour obtenir les probabilités
    - Mapping index → label textuel (vérifier l’ordre selon le training)
    - Retourne JSON contenant la prédiction, confidence, temps de traitement, etc.
    """
    start_time = time.time()

    try:
        if model is None:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Veuillez vérifier les logs."
            )

        text = input_data.text.strip()
        if text == "":
            raise HTTPException(
                status_code=400,
                detail="Le champ 'text' ne peut pas être vide."
            )

        # Prétraitement
        tensor_input = preprocess(text)  # (1, MAX_LEN)

        # Inference
        with torch.no_grad():
            output = model(tensor_input)                # logits bruts, shape (1, 2)
            logits = output[0].cpu().numpy()            # vecteur shape (2,)

            # Debug: afficher les logits bruts
            logger.info(f"[DEBUG] Logits bruts pour «{text[:50]}...» : {logits}")

            # Softmax manuel pour obtenir probabilités
            exps = np.exp(logits - np.max(logits))
            probs = exps / exps.sum(axis=0)             # vecteur shape (2,)
            logger.info(f"[DEBUG] Probabilités softmax      : {probs}")

            idx = int(np.argmax(probs))                 # 0 ou 1
            confidence = float(probs[idx])

        # Mapping index → label (à adapter selon l’encodage durant l’entraînement)
        # Suppose que, lors du training, on codait : 0 = Fake News, 1 = Real News
        label = "Fake News" if idx == 0 else "Real News"

        processing_time = (time.time() - start_time) * 1000  # en millisecondes

        logger.info(f"→ Prédiction finale : {label} (confidence={confidence:.4f})")

        return PredictionResponse(
            input_text=text,
            prediction=label,
            confidence=round(confidence, 4),
            processing_time_ms=round(processing_time, 2),
            timestamp=datetime.utcnow().isoformat(),
            model_type=model_type
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {e}"
        )


@app.post("/predict/batch", summary="Prédiction en batch (maximum 50 textes)")
def predict_batch(texts: list[str]):
    """
    Endpoint pour prédire plusieurs textes (maximum 50).
    Retourne la liste des prédictions avec index, texte tronqué, label, confidence, temps.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(texts) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 texts per batch")

    results = []
    for i, text in enumerate(texts):
        try:
            start_time = time.time()
            tensor_input = preprocess(text)

            with torch.no_grad():
                output = model(tensor_input)
                logits = output[0].cpu().numpy()
                exps = np.exp(logits - np.max(logits))
                probs = exps / exps.sum(axis=0)
                idx = int(np.argmax(probs))
                confidence = float(probs[idx])

            # Même mapping que pour /predict
            label = "Fake News" if idx == 0 else "Real News"
            processing_time = (time.time() - start_time) * 1000

            results.append({
                "index": i,
                "input_text": text[:100] + "..." if len(text) > 100 else text,
                "prediction": label,
                "confidence": round(confidence, 4),
                "processing_time_ms": round(processing_time, 2)
            })

        except Exception as e:
            results.append({
                "index": i,
                "input_text": text[:100] + "..." if len(text) > 100 else text,
                "prediction": "Error",
                "confidence": 0.0,
                "error": str(e)
            })

    return {
        "model_type": model_type,
        "total_predictions": len(results),
        "predictions": results
    }


@app.get("/model/info", summary="Informations sur le modèle chargé")
def get_model_info():
    """
    Retourne des informations sur le modèle en mémoire :
    - type d’architecture (improved ou legacy)
    - nombre total de paramètres
    - paramètres entraînables
    - device utilisé (cpu ou cuda)
    - vocab_size, embedding_dim, hidden_dim
    """
    if model is None:
        return {"error": "No model loaded"}

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "model_type": model_type,
        "architecture": "ImprovedBiLSTM" if model_type == "improved" else "BiLSTM",
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "device": str(DEVICE),
        "vocab_size": len(glove.stoi),
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM
    }


# -------------------------------
# Événement de démarrage
# -------------------------------
@app.on_event("startup")
async def startup_event():
    logger.info("===== Fake News Detector API démarrage =====")
    logger.info(f"Device             : {DEVICE}")
    logger.info(f"Modèle chargé      : {model is not None}")
    logger.info(f"Type de modèle     : {model_type}")
    logger.info(f"Taille vocabulaire : {len(glove.stoi)}")
    logger.info("============================================")


# -------------------------------
# Lancement via CLI (uvicorn)
# -------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
