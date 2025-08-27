#!/usr/bin/env python3

from flask import Flask, render_template, jsonify, request
import sqlite3
import pandas as pd
import json
from datetime import datetime, timedelta
import plotly.graph_objs as go
import plotly.utils
import requests
import threading
import time

app = Flask(__name__)

class DashboardData:
    def __init__(self, db_path="data/news_monitoring.db", api_url="http://localhost:8000"):
        self.db_path = db_path
        self.api_url = api_url
        
    def get_api_health(self):
        """Vérifier la santé de l'API"""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            if response.status_code == 200:
                return response.json()
            return {"status": "unhealthy", "error": f"Status code: {response.status_code}"}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}
    
    def get_recent_statistics(self, hours=24):
        """Statistiques récentes - CORRIGÉE"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Requête corrigée avec COALESCE et gestion des NULL
            query = '''
                SELECT 
                    COUNT(*) as total_articles,
                    COUNT(DISTINCT source) as unique_sources,
                    COALESCE(AVG(CASE WHEN confidence IS NOT NULL THEN confidence END), 0) as avg_confidence,
                    COALESCE(
                        CASE 
                            WHEN COUNT(CASE WHEN prediction IS NOT NULL THEN 1 END) > 0 THEN 
                                CAST(SUM(CASE WHEN prediction = 'Fake News' THEN 1 ELSE 0 END) AS REAL) * 100.0 / 
                                COUNT(CASE WHEN prediction IS NOT NULL THEN 1 END)
                            ELSE 0 
                        END, 0
                    ) as fake_percentage,
                    MIN(scraped_at) as oldest_article,
                    MAX(scraped_at) as newest_article
                FROM news_items 
                WHERE datetime(scraped_at) > datetime('now', '-{} hours')
            '''.format(hours)
            
            result = pd.read_sql_query(query, conn)
            conn.close()
            
            if result.empty or result.iloc[0]['total_articles'] == 0:
                return {
                    "total_articles": 0,
                    "unique_sources": 0,
                    "avg_confidence": 0,
                    "fake_percentage": 0,
                    "oldest_article": None,
                    "newest_article": None
                }
            
            stats = result.iloc[0].to_dict()
            
            # Debug log
            print(f"[DEBUG] Stats calculées: {stats}")
            
            return stats
            
        except Exception as e:
            print(f"Erreur stats: {e}")
            return {
                "total_articles": 0,
                "unique_sources": 0,
                "avg_confidence": 0,
                "fake_percentage": 0,
                "oldest_article": None,
                "newest_article": None
            }
    
    def get_temporal_data(self, hours=24):
        """Données temporelles pour graphiques - CORRIGÉE"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Requête corrigée avec regroupement par heure
            query = '''
                SELECT 
                    strftime('%Y-%m-%d %H:00:00', scraped_at) as hour,
                    COUNT(*) as article_count,
                    COALESCE(AVG(CASE WHEN confidence IS NOT NULL THEN confidence END), 0) as avg_confidence,
                    COALESCE(
                        CASE 
                            WHEN COUNT(CASE WHEN prediction IS NOT NULL THEN 1 END) > 0 THEN 
                                CAST(SUM(CASE WHEN prediction = 'Fake News' THEN 1 ELSE 0 END) AS REAL) * 100.0 / 
                                COUNT(CASE WHEN prediction IS NOT NULL THEN 1 END)
                            ELSE 0 
                        END, 0
                    ) as fake_percentage
                FROM news_items 
                WHERE datetime(scraped_at) > datetime('now', '-{} hours')
                GROUP BY strftime('%Y-%m-%d %H:00:00', scraped_at)
                ORDER BY hour
            '''.format(hours)
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            result = df.to_dict('records')
            print(f"[DEBUG] Données temporelles: {len(result)} points")
            
            return result
            
        except Exception as e:
            print(f"Erreur données temporelles: {e}")
            return []
    
    def get_source_distribution(self):
        """Distribution par source - CORRIGÉE"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = '''
                SELECT 
                    source,
                    COUNT(*) as count,
                    COALESCE(AVG(CASE WHEN confidence IS NOT NULL THEN confidence END), 0) as avg_confidence,
                    COALESCE(
                        CASE 
                            WHEN COUNT(CASE WHEN prediction IS NOT NULL THEN 1 END) > 0 THEN 
                                CAST(SUM(CASE WHEN prediction = 'Fake News' THEN 1 ELSE 0 END) AS REAL) * 100.0 / 
                                COUNT(CASE WHEN prediction IS NOT NULL THEN 1 END)
                            ELSE 0 
                        END, 0
                    ) as fake_percentage
                FROM news_items 
                WHERE datetime(scraped_at) > datetime('now', '-24 hours')
                GROUP BY source
                ORDER BY count DESC
            '''
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            result = df.to_dict('records')
            print(f"[DEBUG] Distribution sources: {len(result)} sources")
            
            return result
            
        except Exception as e:
            print(f"Erreur distribution sources: {e}")
            return []
    
    def get_drift_metrics(self):
        """Métriques de drift récentes"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = '''
                SELECT 
                    timestamp,
                    metric_name,
                    metric_value
                FROM drift_metrics 
                WHERE datetime(timestamp) > datetime('now', '-24 hours')
                ORDER BY datetime(timestamp) DESC
                LIMIT 20
            '''
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            return df.to_dict('records')
            
        except Exception as e:
            print(f"Erreur métriques drift: {e}")
            return []
    
    def get_recent_predictions(self, limit=10):
        """Prédictions récentes - CORRIGÉE"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = '''
                SELECT 
                    COALESCE(title, 'Titre non disponible') as title,
                    COALESCE(source, 'Source inconnue') as source,
                    COALESCE(prediction, 'Pas de prédiction') as prediction,
                    COALESCE(confidence, 0) as confidence,
                    COALESCE(scraped_at, datetime('now')) as scraped_at
                FROM news_items 
                ORDER BY datetime(scraped_at) DESC
                LIMIT {}
            '''.format(limit)
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            result = df.to_dict('records')
            print(f"[DEBUG] Prédictions récentes: {len(result)} articles")
            
            return result
            
        except Exception as e:
            print(f"Erreur prédictions récentes: {e}")
            return []

# Instance globale
dashboard_data = DashboardData()

@app.route('/')
def index():
    """Page principale du dashboard - DESIGN ORIGINAL"""
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Automating Truth : Monitoring Dashboard</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <script src="https://code.jquery.com/jquery-3.6.0.min.js"></script>
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background-color: #f5f5f5; }
            .container { max-width: 1400px; margin: 0 auto; }
            .header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; }
            .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin-bottom: 20px; }
            .stat-card { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .stat-value { font-size: 2em; font-weight: bold; color: #333; }
            .stat-label { color: #666; margin-top: 5px; }
            .chart-container { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); margin-bottom: 20px; }
            .status-healthy { color: #28a745; }
            .status-unhealthy { color: #dc3545; }
            .refresh-btn { background: #007bff; color: white; border: none; padding: 10px 20px; border-radius: 5px; cursor: pointer; }
            .predictions-table { width: 100%; border-collapse: collapse; }
            .predictions-table th, .predictions-table td { padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }
            .predictions-table th { background-color: #f8f9fa; }
            .fake-news { color: #dc3545; font-weight: bold; }
            .real-news { color: #28a745; font-weight: bold; }
            .debug-info { background: #f8f9fa; padding: 10px; margin: 10px 0; border-radius: 5px; font-size: 12px; color: #666; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>Automating Truth : Monitoring Dashboard</h1>
                <p>Monitoring en temps réel des performances et du drift</p>
                <button class="refresh-btn" onclick="refreshAll()">Actualiser</button>
                <div style="margin-top: 10px; font-size: 0.9em;">
                    Dernière mise à jour: <span id="last-update">-</span>
                </div>
            </div>
            
            <div class="debug-info" id="debug-info">
                Chargement des données...
            </div>
            
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-value" id="api-status">-</div>
                    <div class="stat-label">API Status</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="total-articles">-</div>
                    <div class="stat-label">Articles (24h)</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="fake-percentage">-</div>
                    <div class="stat-label">% Fake News</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="avg-confidence">-</div>
                    <div class="stat-label">Confidence Moyenne</div>
                </div>
            </div>
            
            <div class="chart-container">
                <h3>Évolution Temporelle</h3>
                <div id="temporal-chart"></div>
            </div>
            
            <div class="chart-container">
                <h3>Distribution par Source</h3>
                <div id="source-chart"></div>
            </div>
            
            <div class="chart-container">
                <h3>Prédictions Récentes</h3>
                <table class="predictions-table">
                    <thead>
                        <tr>
                            <th>Titre</th>
                            <th>Source</th>
                            <th>Prédiction</th>
                            <th>Confidence</th>
                            <th>Timestamp</th>
                        </tr>
                    </thead>
                    <tbody id="predictions-tbody">
                    </tbody>
                </table>
            </div>
        </div>
        
        <script>
            function updateDebugInfo(info) {
                $('#debug-info').html('Debug: ' + info);
            }
            
            function refreshAll() {
                updateDebugInfo('Actualisation en cours...');
                $('#last-update').text(new Date().toLocaleString());
                
                loadStats();
                loadTemporalChart();
                loadSourceChart();
                loadRecentPredictions();
            }
            
            function loadStats() {
                $.get('/api/stats', function(data) {
                    console.log('Stats reçues:', data);
                    updateDebugInfo(`Stats: ${data.total_articles} articles, ${data.fake_percentage?.toFixed(1)}% fake`);
                    
                    $('#total-articles').text(data.total_articles || 0);
                    $('#fake-percentage').text((data.fake_percentage || 0).toFixed(1) + '%');
                    $('#avg-confidence').text((data.avg_confidence || 0).toFixed(3));
                }).fail(function(xhr, status, error) {
                    console.error('Erreur stats:', error);
                    updateDebugInfo('Erreur chargement stats: ' + error);
                    $('#total-articles').text('Erreur');
                    $('#fake-percentage').text('Erreur');
                    $('#avg-confidence').text('Erreur');
                });
                
                $.get('/api/health', function(data) {
                    console.log('Health reçu:', data);
                    const status = data.status === 'healthy' ? 'Healthy' : 'Unhealthy';
                    const className = data.status === 'healthy' ? 'status-healthy' : 'status-unhealthy';
                    $('#api-status').text(status).removeClass().addClass('stat-value ' + className);
                }).fail(function(xhr, status, error) {
                    console.error('Erreur health:', error);
                    $('#api-status').text('Erreur').removeClass().addClass('stat-value status-unhealthy');
                });
            }
            
            function loadTemporalChart() {
                $.get('/api/temporal', function(data) {
                    console.log('Données temporelles reçues:', data);
                    
                    if (!data || data.length === 0) {
                        $('#temporal-chart').html('<div style="text-align:center; color:#666; padding:20px;">Aucune donnée temporelle disponible</div>');
                        return;
                    }
                    
                    const times = data.map(d => d.hour);
                    const counts = data.map(d => d.article_count);
                    const fakePercentages = data.map(d => d.fake_percentage || 0);
                    
                    const trace1 = {
                        x: times,
                        y: counts,
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'Nombre d\\'articles',
                        yaxis: 'y'
                    };
                    
                    const trace2 = {
                        x: times,
                        y: fakePercentages,
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: '% Fake News',
                        yaxis: 'y2',
                        line: {color: 'red'}
                    };
                    
                    const layout = {
                        title: 'Articles et Fake News dans le temps',
                        xaxis: {title: 'Temps'},
                        yaxis: {title: 'Nombre d\\'articles', side: 'left'},
                        yaxis2: {title: '% Fake News', side: 'right', overlaying: 'y'},
                        showlegend: true
                    };
                    
                    Plotly.newPlot('temporal-chart', [trace1, trace2], layout);
                }).fail(function(xhr, status, error) {
                    console.error('Erreur temporal:', error);
                    $('#temporal-chart').html('<div style="text-align:center; color:#dc3545; padding:20px;">Erreur chargement données temporelles</div>');
                });
            }
            
            function loadSourceChart() {
                $.get('/api/sources', function(data) {
                    console.log('Sources reçues:', data);
                    
                    if (!data || data.length === 0) {
                        $('#source-chart').html('<div style="text-align:center; color:#666; padding:20px;">Aucune donnée source disponible</div>');
                        return;
                    }
                    
                    const sources = data.map(d => d.source);
                    const counts = data.map(d => d.count);
                    const fakePercentages = data.map(d => d.fake_percentage || 0);
                    
                    const trace = {
                        x: sources,
                        y: counts,
                        type: 'bar',
                        marker: {
                            color: fakePercentages,
                            colorscale: 'RdYlGn_r',
                            showscale: true,
                            colorbar: {title: '% Fake News'}
                        },
                        text: fakePercentages.map(p => p.toFixed(1) + '%'),
                        textposition: 'auto'
                    };
                    
                    const layout = {
                        title: 'Articles par Source (couleur = % Fake News)',
                        xaxis: {title: 'Source'},
                        yaxis: {title: 'Nombre d\\'articles'}
                    };
                    
                    Plotly.newPlot('source-chart', [trace], layout);
                }).fail(function(xhr, status, error) {
                    console.error('Erreur sources:', error);
                    $('#source-chart').html('<div style="text-align:center; color:#dc3545; padding:20px;">Erreur chargement sources</div>');
                });
            }
            
            function loadRecentPredictions() {
                $.get('/api/predictions', function(data) {
                    console.log('Prédictions reçues:', data);
                    
                    let html = '';
                    if (!data || data.length === 0) {
                        html = '<tr><td colspan="5" style="text-align:center; color:#666;">Aucune prédiction disponible</td></tr>';
                    } else {
                        data.forEach(function(pred) {
                            const predClass = pred.prediction === 'Fake News' ? 'fake-news' : 
                                            pred.prediction === 'Real News' ? 'real-news' : '';
                            const confidence = (pred.confidence || 0).toFixed(3);
                            const timestamp = pred.scraped_at ? new Date(pred.scraped_at).toLocaleString() : 'N/A';
                            
                            html += `<tr>
                                <td>${(pred.title || 'Titre non disponible').substring(0, 80)}...</td>
                                <td>${pred.source || 'N/A'}</td>
                                <td class="${predClass}">${pred.prediction || 'N/A'}</td>
                                <td>${confidence}</td>
                                <td>${timestamp}</td>
                            </tr>`;
                        });
                    }
                    $('#predictions-tbody').html(html);
                }).fail(function(xhr, status, error) {
                    console.error('Erreur prédictions:', error);
                    $('#predictions-tbody').html('<tr><td colspan="5" style="text-align:center; color:#dc3545;">Erreur chargement prédictions</td></tr>');
                });
            }
            
            // Auto-refresh toutes les 30 secondes
            setInterval(refreshAll, 30000);
            
            // Charger initialement
            $(document).ready(function() {
                refreshAll();
            });
        </script>
    </body>
    </html>
    '''

@app.route('/api/health')
def api_health():
    """API health endpoint"""
    return jsonify(dashboard_data.get_api_health())

@app.route('/api/stats')
def api_stats():
    """Statistiques générales"""
    return jsonify(dashboard_data.get_recent_statistics())

@app.route('/api/temporal')
def api_temporal():
    """Données temporelles"""
    return jsonify(dashboard_data.get_temporal_data())

@app.route('/api/sources')
def api_sources():
    """Distribution par source"""
    return jsonify(dashboard_data.get_source_distribution())

@app.route('/api/predictions')
def api_predictions():
    """Prédictions récentes"""
    return jsonify(dashboard_data.get_recent_predictions())

@app.route('/api/drift')
def api_drift():
    """Métriques de drift"""
    return jsonify(dashboard_data.get_drift_metrics())

@app.route('/api/test_prediction', methods=['POST'])
def test_prediction():
    """Tester une prédiction en direct"""
    try:
        data = request.json
        text = data.get('text', '')
        
        response = requests.post(
            f"{dashboard_data.api_url}/predict",
            json={"text": text},
            timeout=10
        )
        
        if response.status_code == 200:
            return jsonify(response.json())
        else:
            return jsonify({"error": f"API error: {response.status_code}"}), 500
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Démarrage du dashboard web corrigé...")
    
    # Essayer différents ports
    ports_to_try = [5001, 5002, 8080, 8888, 3000]
    
    for port in ports_to_try:
        try:
            print(f"Tentative de démarrage sur le port {port}...")
            print(f"Dashboard sera disponible sur: http://localhost:{port}")
            app.run(debug=True, host='0.0.0.0', port=port)
            break
        except OSError as e:
            if "Address already in use" in str(e):
                print(f"Port {port} occupé, essai du suivant...")
                continue
            else:
                raise e
    else:
        print("Aucun port disponible trouvé")