import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import torch
from app.main import app

client = TestClient(app)

def test_root_endpoint():
    """Test de l'endpoint racine"""
    response = client.get("/")
    assert response.status_code == 200
    assert "Bienvenue" in response.json()["message"]

def test_predict_endpoint_structure():
    """Test de la structure de l'endpoint predict"""
    test_data = {
        "text": "This is a test news article about politics"
    }
    response = client.post("/predict", json=test_data)
    assert response.status_code == 200
    
    result = response.json()
    assert "input_text" in result
    assert "prediction" in result
    assert "confidence" in result
    assert result["prediction"] in ["Fake News", "Réel"]
    assert 0 <= result["confidence"] <= 1

@patch('main.model')
def test_predict_fake_news(mock_model):
    """Test de prédiction fake news"""
    # Mock du modèle pour retourner une prédiction fake (classe 1)
    mock_output = torch.tensor([[0.3, 0.7]])  # Probabilités [Real, Fake]
    mock_model.return_value = mock_output
    mock_model.eval = Mock()
    
    test_data = {
        "text": "Fake news about something completely false"
    }
    
    response = client.post("/predict", json=test_data)
    assert response.status_code == 200
    
    result = response.json()
    assert result["prediction"] == "Fake News"

@patch('main.model')
def test_predict_real_news(mock_model):
    """Test de prédiction news réelle"""
    # Mock du modèle pour retourner une prédiction réelle (classe 0)
    mock_output = torch.tensor([[0.8, 0.2]])  # Probabilités [Real, Fake]
    mock_model.return_value = mock_output
    mock_model.eval = Mock()
    
    test_data = {
        "text": "Real news about verified facts"
    }
    
    response = client.post("/predict", json=test_data)
    assert response.status_code == 200
    
    result = response.json()
    assert result["prediction"] == "Réel"

def test_predict_empty_text():
    """Test avec texte vide"""
    test_data = {"text": ""}
    response = client.post("/predict", json=test_data)
    assert response.status_code == 200  # L'API devrait gérer les textes vides

def test_predict_long_text():
    """Test avec texte très long"""
    long_text = " ".join(["word"] * 200)  # Texte de 200 mots
    test_data = {"text": long_text}
    response = client.post("/predict", json=test_data)
    assert response.status_code == 200

def test_predict_invalid_input():
    """Test avec input invalide"""
    response = client.post("/predict", json={"invalid": "data"})
    assert response.status_code == 422  # Validation error

def test_model_confidence_range():
    """Test que la confidence est dans la bonne plage"""
    test_data = {"text": "Sample news text"}
    response = client.post("/predict", json=test_data)
    
    if response.status_code == 200:
        result = response.json()
        assert 0 <= result["confidence"] <= 1
        assert isinstance(result["confidence"], float)