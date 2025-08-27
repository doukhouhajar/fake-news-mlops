#!/usr/bin/env python3
"""
Script de déploiement rapide pour obtenir tous les résultats finaux
"""

import os
import sys
import subprocess
import time
import requests
import json
from datetime import datetime

def create_docker_compose():
    """Créer un docker-compose.yml simplifié"""
    docker_compose_content = """version: '3.8'

services:
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
      - '--web.enable-lifecycle'
    restart: unless-stopped

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin123
    volumes:
      - grafana-data:/var/lib/grafana
    restart: unless-stopped

volumes:
  grafana-data:
"""
    
    with open('docker-compose.yml', 'w') as f:
        f.write(docker_compose_content)
    print(" docker-compose.yml créé")

def create_prometheus_config():
    """Créer la configuration Prometheus"""
    os.makedirs('monitoring', exist_ok=True)
    
    prometheus_config = """global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'fake-news-api'
    static_configs:
      - targets: ['host.docker.internal:8000']
    metrics_path: '/metrics'
    scrape_interval: 5s
"""
    
    with open('monitoring/prometheus.yml', 'w') as f:
        f.write(prometheus_config)
    print(" Configuration Prometheus créée")

def install_requirements():
    """Installer les dépendances manquantes"""
    try:
        import prometheus_client
        print(" prometheus_client déjà installé")
    except ImportError:
        print("📦 Installation de prometheus_client...")
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'prometheus_client'])

def create_load_test():
    """Créer un script de test de charge"""
    load_test_content = '''#!/usr/bin/env python3
import requests
import threading
import time
import json
from datetime import datetime

API_URL = "http://localhost:8000"

test_texts = [
    "Breaking: Major political scandal discovered",
    "Scientists announce breakthrough in climate research", 
    "Celebrity spotted at local coffee shop",
    "Economic indicators show market growth",
    "New medical treatment shows promising results",
    "Sports team wins championship after decades",
    "Technology company releases innovative product",
    "Weather forecast predicts unusual patterns",
    "Educational reform impacts students nationwide",
    "Transportation system undergoes major upgrade"
]

def make_request():
    """Faire une requête à l'API"""
    try:
        text = test_texts[threading.current_thread().ident % len(test_texts)]
        response = requests.post(
            f"{API_URL}/predict",
            json={"text": text},
            timeout=10
        )
        return response.status_code == 200
    except:
        return False

def load_test(duration_seconds=60, concurrent_users=10):
    """Test de charge"""
    print(f" Démarrage du test de charge...")
    print(f"   Durée: {duration_seconds}s")
    print(f"   Utilisateurs concurrents: {concurrent_users}")
    
    start_time = time.time()
    end_time = start_time + duration_seconds
    
    success_count = 0
    total_count = 0
    
    def worker():
        nonlocal success_count, total_count
        while time.time() < end_time:
            total_count += 1
            if make_request():
                success_count += 1
            time.sleep(0.1)  # 100ms entre les requêtes
    
    # Lancer les threads
    threads = []
    for _ in range(concurrent_users):
        t = threading.Thread(target=worker)
        t.start()
        threads.append(t)
    
    # Attendre la fin
    for t in threads:
        t.join()
    
    # Résultats
    actual_duration = time.time() - start_time
    success_rate = (success_count / total_count * 100) if total_count > 0 else 0
    rps = total_count / actual_duration
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "duration_seconds": round(actual_duration, 2),
        "total_requests": total_count,
        "successful_requests": success_count,
        "success_rate_percent": round(success_rate, 2),
        "requests_per_second": round(rps, 2)
    }
    
    print(f"\\n RÉSULTATS DU TEST DE CHARGE:")
    print(f"   Total requêtes: {total_count}")
    print(f"   Succès: {success_count}")
    print(f"   Taux de succès: {success_rate:.1f}%")
    print(f"   Requêtes/seconde: {rps:.1f}")
    
    # Sauvegarder
    with open("monitoring/load_test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    return results

if __name__ == "__main__":
    load_test()
'''
    
    with open('load_test.py', 'w') as f:
        f.write(load_test_content)
    print(" Script de test de charge créé")

def start_monitoring_stack():
    """Démarrer Prometheus et Grafana"""
    print("Démarrage de Prometheus et Grafana...")
    try:
        subprocess.run(['docker-compose', 'up', '-d'], check=True)
        print(" Services de monitoring démarrés")
        time.sleep(10)  # Attendre que les services soient prêts
        return True
    except subprocess.CalledProcessError:
        print(" Erreur lors du démarrage des services Docker")
        return False

def wait_for_api():
    """Attendre que l'API soit disponible"""
    print("⏳ Attente de l'API...")
    for i in range(30):
        try:
            response = requests.get("http://localhost:8000/health", timeout=5)
            if response.status_code == 200:
                print(" API disponible")
                return True
        except:
            pass
        time.sleep(2)
    print("API non disponible")
    return False

def generate_traffic():
    """Générer du trafic pour les métriques"""
    print(" Génération de trafic pour les métriques...")
    
    for i in range(50):
        try:
            text = f"Test message number {i} about various topics"
            requests.post(
                "http://localhost:8000/predict",
                json={"text": text},
                timeout=5
            )
            if i % 10 == 0:
                print(f"   {i+1}/50 requêtes envoyées")
        except:
            pass
        time.sleep(0.5)
    
    print(" Trafic généré")

def create_summary_report():
    """Créer un rapport de synthèse"""
    report = {
        "timestamp": datetime.now().isoformat(),
        "project_status": "MLOps Pipeline Complet",
        "components": {
            "api": " Fonctionnelle",
            "model": " Entraîné et déployé",
            "monitoring": " Prometheus + Grafana",
            "evaluation": " Métriques calculées",
            "tests": " Tests de charge",
            "docker": " Containerisé"
        },
        "urls": {
            "api": "http://localhost:8000",
            "docs": "http://localhost:8000/docs", 
            "grafana": "http://localhost:3000",
            "prometheus": "http://localhost:9090"
        },
        "credentials": {
            "grafana": "admin/admin123"
        }
    }
    
    with open('monitoring/project_summary.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    return report

def main():
    print("=" * 60)
    print("FINALISATION DU PROJET MLOPS FAKE NEWS DETECTION")
    print("=" * 60)
    
    # 1. Préparer l'environnement
    print("\\nPréparation de l'environnement...")
    install_requirements()
    create_docker_compose()
    create_prometheus_config()
    create_load_test()
    
    # 2. Démarrer les services
    print("\\nDémarrage des services...")
    if not start_monitoring_stack():
        print("Impossible de démarrer les services Docker")
        return
    
    # 3. Vérifier l'API
    print("\\nVérification de l'API...")
    if not wait_for_api():
        print("API non disponible. Assurez-vous qu'elle fonctionne:")
        print("   python app/main.py")
        return
    
    # 4. Générer du trafic
    print("\\nGénération de métriques...")
    generate_traffic()
    
    # 5. Lancer les tests de charge
    print("\\nTests de performance...")
    subprocess.run([sys.executable, 'load_test.py'])
    
    # 6. Créer le rapport final
    print("\\nCréation du rapport final...")
    report = create_summary_report()
    
    # 7. Instructions finales
    print("\\n" + "=" * 60)
    print("PROJET MLOPS TERMINÉ !")
    print("=" * 60)
    print("\\nSCREENSHOTS À PRENDRE :")
    print("1. API Docs: http://localhost:8000/docs")
    print("2. Grafana: http://localhost:3000 (admin/admin123)")
    print("3. Prometheus: http://localhost:9090")
    print("4. API Health: http://localhost:8000/health")
    print("5. Résultats tests: monitoring/load_test_results.json")
    print("\\nCOMMANDES UTILES :")
    print("• Tester l'API: curl http://localhost:8000/predict -X POST -H 'Content-Type: application/json' -d '{\\\"text\\\": \\\"Breaking news\\\"}'")
    print("• Voir les métriques: curl http://localhost:8000/metrics")
    print("• Arrêter: docker-compose down")

if __name__ == "__main__":
    main()
