#!/usr/bin/env python3
"""
Tests simples pour générer les screenshots finaux rapidement
"""

import requests
import json
import time
import os
from datetime import datetime

def test_api_endpoints():
    """Tester tous les endpoints de l'API"""
    base_url = "http://localhost:8000"
    
    tests = [
        ("GET", "/", "Page d'accueil"),
        ("GET", "/health", "Health check"),
        ("POST", "/predict", "Prédiction simple", {"text": "This is breaking news about politics"}),
        ("POST", "/predict", "Prédiction fake", {"text": "Aliens invaded Earth last night according to sources"}),
        ("POST", "/predict", "Prédiction real", {"text": "Scientists publish research in peer-reviewed journal"}),
        ("POST", "/predict/batch", "Prédiction batch", [
            "Economic indicators show growth",
            "Celebrity spotted at restaurant", 
            "New medical treatment approved"
        ])
    ]
    
    results = []
    
    for test in tests:
        method, endpoint, description = test[:3]
        data = test[3] if len(test) > 3 else None
        
        try:
            print(f"Test: {description}")
            
            if method == "GET":
                response = requests.get(f"{base_url}{endpoint}")
            else:
                response = requests.post(f"{base_url}{endpoint}", json=data)
            
            result = {
                "test": description,
                "endpoint": endpoint,
                "status_code": response.status_code,
                "success": response.status_code == 200,
                "response": response.json() if response.status_code == 200 else None
            }
            
            results.append(result)
            
            if response.status_code == 200:
                print(f"  SUCCESS: {response.status_code}")
                if "predict" in endpoint:
                    resp_data = response.json()
                    if isinstance(resp_data, dict) and "prediction" in resp_data:
                        print(f"  Prediction: {resp_data['prediction']} (confidence: {resp_data.get('confidence', 'N/A')})")
                    elif "predictions" in resp_data:
                        print(f"  Batch predictions: {len(resp_data['predictions'])} items")
            else:
                print(f"  ERROR: {response.status_code}")
                
        except Exception as e:
            print(f"  EXCEPTION: {str(e)}")
            results.append({
                "test": description,
                "endpoint": endpoint,
                "error": str(e),
                "success": False
            })
        
        time.sleep(0.5)
    
    return results

def generate_performance_metrics():
    """Générer des métriques de performance rapides"""
    base_url = "http://localhost:8000"
    
    print("Génération de métriques de performance...")
    
    # Test de latence
    latencies = []
    for i in range(20):
        start_time = time.time()
        try:
            response = requests.post(
                f"{base_url}/predict",
                json={"text": f"Performance test message number {i}"},
                timeout=10
            )
            latency = (time.time() - start_time) * 1000
            latencies.append(latency)
            print(f"  Request {i+1}: {latency:.1f}ms")
        except Exception as e:
            print(f"  Request {i+1}: ERROR - {str(e)}")
        
        time.sleep(0.1)
    
    if latencies:
        metrics = {
            "total_requests": len(latencies),
            "avg_latency_ms": sum(latencies) / len(latencies),
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "p95_latency_ms": sorted(latencies)[int(0.95 * len(latencies))],
        }
    else:
        metrics = {"error": "No successful requests"}
    
    return metrics

def create_demo_report():
    """Créer un rapport de démonstration"""
    print("=" * 50)
    print("DÉMONSTRATION MLOPS FAKE NEWS DETECTION")
    print("=" * 50)
    
    # Test des endpoints
    print("\n1. Test des endpoints API...")
    api_results = test_api_endpoints()
    
    # Métriques de performance
    print("\n2. Métriques de performance...")
    perf_metrics = generate_performance_metrics()
    
    # Créer le rapport
    report = {
        "timestamp": datetime.now().isoformat(),
        "project": "MLOps Fake News Detection",
        "api_tests": api_results,
        "performance_metrics": perf_metrics,
        "urls": {
            "api": "http://localhost:8000",
            "docs": "http://localhost:8000/docs",
            "health": "http://localhost:8000/health"
        },
        "model_info": {
            "architecture": "BiLSTM + GloVe",
            "embedding_dim": 100,
            "classes": ["Real News", "Fake News"],
            "current_bias": "Predicts mostly Fake News (needs improvement)"
        }
    }
    
    # Sauvegarder
    os.makedirs('monitoring', exist_ok=True)
    report_path = f'monitoring/demo_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Résumé
    print(f"\n3. Rapport sauvegardé: {report_path}")
    
    successful_tests = sum(1 for test in api_results if test.get('success', False))
    total_tests = len(api_results)
    
    print(f"\nRésultats:")
    print(f"  Tests API réussis: {successful_tests}/{total_tests}")
    if perf_metrics and 'avg_latency_ms' in perf_metrics:
        print(f"  Latence moyenne: {perf_metrics['avg_latency_ms']:.1f}ms")
        print(f"  Latence P95: {perf_metrics['p95_latency_ms']:.1f}ms")
    
    print(f"\nPour les screenshots:")
    print(f"  1. Ouvrir http://localhost:8000/docs")
    print(f"  2. Tester l'endpoint /predict")
    print(f"  3. Voir les résultats dans {report_path}")
    
    return report

if __name__ == "__main__":
    # Vérifier que l'API fonctionne
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code != 200:
            print("ERREUR: API non disponible")
            print("Lancez d'abord: python app/main.py")
            exit(1)
    except:
        print("ERREUR: Impossible de contacter l'API")
        print("Lancez d'abord: python app/main.py")
        exit(1)
    
    # Lancer la démonstration
    create_demo_report()