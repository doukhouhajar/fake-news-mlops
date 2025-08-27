#!/usr/bin/env python3

import os
import requests
import json
import time
import sqlite3
import logging
import hashlib
from datetime import datetime
from typing import List, Dict
from dataclasses import dataclass
from collections import Counter

import pandas as pd
import numpy as np
import feedparser
import schedule

# -------------------------------
# Configuration simple
# -------------------------------
DB_PATH = "data/news_monitoring.db"
API_URL = "http://localhost:8000"
MONITORING_INTERVAL = 15  # minutes

# Logging simple
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("SimpleScraper")

# -------------------------------
# Article dataclass
# -------------------------------
@dataclass
class NewsItem:
    title: str
    content: str
    source: str
    url: str
    published_at: datetime = None
    prediction: str = None
    confidence: float = None
    scraped_at: datetime = None

# -------------------------------
# Base de données simple
# -------------------------------
class SimpleDatabase:
    def __init__(self):
        os.makedirs("data", exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS news_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    url TEXT UNIQUE NOT NULL,
                    published_at TEXT,
                    scraped_at TEXT DEFAULT (DATETIME('now')),
                    prediction TEXT,
                    confidence REAL,
                    content_hash TEXT UNIQUE
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS drift_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT DEFAULT (DATETIME('now')),
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    source_distribution TEXT,
                    prediction_distribution TEXT
                )
            """)
            conn.commit()

    def save_article(self, article: NewsItem) -> bool:
        try:
            content_hash = hashlib.md5(
                (article.title + article.content).encode("utf-8")
            ).hexdigest()

            with sqlite3.connect(DB_PATH) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR IGNORE INTO news_items
                    (title, content, source, url, published_at, prediction, confidence, content_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    article.title,
                    article.content,
                    article.source,
                    article.url,
                    article.published_at.strftime("%Y-%m-%d %H:%M:%S") if article.published_at else None,
                    article.prediction,
                    article.confidence,
                    content_hash
                ))
                conn.commit()
                return cursor.rowcount > 0
        except Exception as e:
            logger.error(f"Erreur sauvegarde: {e}")
            return False

    def get_recent_articles(self, hours: int = 24) -> List[Dict]:
        try:
            with sqlite3.connect(DB_PATH) as conn:
                query = f"""
                    SELECT * FROM news_items
                    WHERE DATETIME(scraped_at) > DATETIME('now', '-{hours} hours')
                    ORDER BY DATETIME(scraped_at) DESC
                """
                df = pd.read_sql_query(query, conn)
                return df.to_dict("records")
        except Exception as e:
            logger.error(f"Erreur récupération: {e}")
            return []

    def save_drift_metric(self, name: str, value: float, source_dist: dict, pred_dist: dict):
        try:
            with sqlite3.connect(DB_PATH) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO drift_metrics (metric_name, metric_value, source_distribution, prediction_distribution)
                    VALUES (?, ?, ?, ?)
                """, (name, value, json.dumps(source_dist), json.dumps(pred_dist)))
                conn.commit()
        except Exception as e:
            logger.error(f"Erreur métrique: {e}")

# -------------------------------
# Scraper simple
# -------------------------------
class SimpleScraper:
    def __init__(self):
        self.db = SimpleDatabase()
        self.is_running = False
        
        # Sources RSS
        self.sources = {
            "BBC": "http://feeds.bbci.co.uk/news/rss.xml",
            "Reuters": "http://feeds.reuters.com/reuters/topNews",
            "AP": "https://feeds.apnews.com/rss/news",
            "CNN": "http://rss.cnn.com/rss/edition.rss",
            "Guardian": "https://www.theguardian.com/world/rss"
        }

    def scrape_source(self, source_name: str, rss_url: str) -> List[NewsItem]:
        articles = []
        try:
            logger.info(f"Scraping {source_name}...")
            feed = feedparser.parse(rss_url)
            
            for entry in feed.entries[:10]:
                try:
                    # Date
                    if hasattr(entry, "published_parsed") and entry.published_parsed:
                        published_at = datetime(*entry.published_parsed[:6])
                    else:
                        published_at = datetime.now()

                    # Contenu
                    content = ""
                    if hasattr(entry, "summary"):
                        content = entry.summary
                    elif hasattr(entry, "description"):
                        content = entry.description
                    
                    # Nettoyage HTML
                    import re
                    content = re.sub(r"<[^>]+>", "", content)
                    
                    if hasattr(entry, "title") and hasattr(entry, "link"):
                        article = NewsItem(
                            title=entry.title,
                            content=content,
                            source=source_name,
                            url=entry.link,
                            published_at=published_at,
                            scraped_at=datetime.now()
                        )
                        articles.append(article)
                        
                except Exception as e:
                    logger.warning(f"Erreur parsing entry: {e}")
                    
            logger.info(f"{len(articles)} articles de {source_name}")
            return articles
            
        except Exception as e:
            logger.error(f"Erreur scraping {source_name}: {e}")
            return []

    def classify_article(self, article: NewsItem) -> NewsItem:
        try:
            text = f"{article.title}. {article.content}"
            response = requests.post(
                f"{API_URL}/predict",
                json={"text": text},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                article.prediction = result.get("prediction")
                article.confidence = result.get("confidence")
                
        except Exception as e:
            logger.error(f"Erreur classification: {e}")
            
        return article

    def run_batch(self) -> int:
        logger.info("=== Début batch ===")
        inserted_count = 0
        
        for source_name, rss_url in self.sources.items():
            articles = self.scrape_source(source_name, rss_url)
            
            for article in articles:
                # Classification
                classified = self.classify_article(article)
                
                # Sauvegarde
                if self.db.save_article(classified):
                    inserted_count += 1
                    logger.info(f"✓ {classified.source}: {classified.prediction} ({classified.confidence:.3f}) - {classified.title[:60]}...")
                
                time.sleep(0.2)  # Pause entre requêtes
        
        logger.info(f"=== Batch terminé: {inserted_count} nouveaux articles ===")
        return inserted_count

    def analyze_drift(self):
        logger.info("=== Analyse drift ===")
        try:
            recent = self.db.get_recent_articles(24)
            
            if len(recent) < 5:
                logger.warning("Pas assez d'articles pour l'analyse")
                return
            
            # Filtrer articles avec prédictions
            valid = [r for r in recent if r.get("prediction")]
            
            if not valid:
                logger.warning("Aucun article avec prédiction")
                return
            
            # Distributions
            sources = [r["source"] for r in valid]
            predictions = [r["prediction"] for r in valid]
            
            source_dist = dict(Counter(sources))
            pred_dist = dict(Counter(predictions))
            
            # Métrique fake ratio
            fake_count = pred_dist.get("Fake News", 0)
            total = len(predictions)
            fake_ratio = fake_count / total if total > 0 else 0.0
            
            # Entropie sources
            values = list(source_dist.values())
            total_articles = sum(values)
            if total_articles > 0:
                probs = [v / total_articles for v in values]
                entropy = -sum(p * np.log2(p) for p in probs if p > 0)
            else:
                entropy = 0.0
            
            # Sauvegarde
            self.db.save_drift_metric("fake_ratio", fake_ratio, source_dist, pred_dist)
            self.db.save_drift_metric("source_entropy", entropy, source_dist, pred_dist)
            
            logger.info(f"Drift - Fake ratio: {fake_ratio:.3f}, Entropie: {entropy:.3f}")
            
            # Alertes
            if fake_ratio > 0.7:
                logger.warning(f"ALERTE: Ratio fake élevé ({fake_ratio:.1%})")
                
        except Exception as e:
            logger.error(f"Erreur drift: {e}")

    def start_monitoring(self, interval_minutes: int = MONITORING_INTERVAL):
        logger.info(f"Démarrage monitoring (intervalle: {interval_minutes}min)")
        
        def job():
            try:
                inserted = self.run_batch()
                if inserted > 0:
                    self.analyze_drift()
            except Exception as e:
                logger.error(f"Erreur job: {e}")

        # Premier run
        job()
        
        # Planification
        schedule.every(interval_minutes).minutes.do(job)
        self.is_running = True
        
        try:
            while self.is_running:
                schedule.run_pending()
                time.sleep(60)
        except KeyboardInterrupt:
            logger.info("Arrêt demandé")
        finally:
            self.stop_monitoring()

    def stop_monitoring(self):
        self.is_running = False
        schedule.clear()
        logger.info("Monitoring arrêté")

    def get_stats(self) -> dict:
        recent = self.db.get_recent_articles(24)
        
        if not recent:
            return {
                "total_articles": 0,
                "unique_sources": 0,
                "fake_percentage": 0,
                "avg_confidence": 0
            }
        
        valid = [r for r in recent if r.get("prediction")]
        
        if not valid:
            return {
                "total_articles": len(recent),
                "unique_sources": len(set(r["source"] for r in recent)),
                "fake_percentage": 0,
                "avg_confidence": 0
            }
        
        fake_count = sum(1 for r in valid if r["prediction"] == "Fake News")
        confidences = [r["confidence"] for r in valid if r.get("confidence")]
        
        return {
            "total_articles": len(recent),
            "unique_sources": len(set(r["source"] for r in recent)),
            "fake_percentage": (fake_count / len(valid)) * 100,
            "avg_confidence": np.mean(confidences) if confidences else 0
        }

# -------------------------------
# Interface simple
# -------------------------------
def main():
    print("=== SIMPLE NEWS SCRAPER ===")
    
    # Test API
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            print("✓ API disponible")
        else:
            print("✗ API erreur")
            return
    except:
        print("✗ API inaccessible")
        return
    
    scraper = SimpleScraper()
    
    print("\nChoisissez:")
    print("1. Test unique")
    print("2. Monitoring continu")
    print("3. Statistiques")
    
    choice = input("Choix (1-3): ").strip()
    
    if choice == "1":
        print("\n--- Test unique ---")
        inserted = scraper.run_batch()
        scraper.analyze_drift()
        
        stats = scraper.get_stats()
        print(f"\nRésultats:")
        print(f"• Articles insérés: {inserted}")
        print(f"• Total 24h: {stats['total_articles']}")
        print(f"• Sources: {stats['unique_sources']}")
        print(f"• Fake %: {stats['fake_percentage']:.1f}%")
        print(f"• Confidence: {stats['avg_confidence']:.3f}")
        
    elif choice == "2":
        print("\n--- Monitoring continu ---")
        interval = input(f"Intervalle minutes (défaut {MONITORING_INTERVAL}): ").strip()
        
        try:
            interval = int(interval) if interval else MONITORING_INTERVAL
        except:
            interval = MONITORING_INTERVAL
            
        scraper.start_monitoring(interval)
        
    elif choice == "3":
        print("\n--- Statistiques ---")
        stats = scraper.get_stats()
        print(f"• Total articles (24h): {stats['total_articles']}")
        print(f"• Sources uniques: {stats['unique_sources']}")
        print(f"• Pourcentage fake: {stats['fake_percentage']:.1f}%")
        print(f"• Confidence moyenne: {stats['avg_confidence']:.3f}")
        
    else:
        print("Choix invalide")

if __name__ == "__main__":
    main()