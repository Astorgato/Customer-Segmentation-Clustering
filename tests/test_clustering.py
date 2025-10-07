"""
Tests unitarios para el módulo de clustering de segmentación de clientes.

Ejecutar con: pytest tests/test_clustering.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Añadir el directorio src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from clustering_algorithms import CustomerSegmentationClustering
from config import CLUSTERING_CONFIG


class TestCustomerSegmentationClustering:
    """Tests para la clase CustomerSegmentationClustering."""

    @pytest.fixture
    def sample_data(self):
        """Crear datos de prueba."""
        np.random.seed(42)
        data = {
            'Age': np.random.randint(18, 70, 100),
            'Annual_Income_k': np.random.uniform(15, 120, 100),
            'Spending_Score': np.random.randint(1, 100, 100),
            'Frequency_Visits_Month': np.random.randint(1, 25, 100)
        }
        return pd.DataFrame(data)

    @pytest.fixture
    def clustering_instance(self):
        """Crear instancia de clustering."""
        return CustomerSegmentationClustering(random_state=42)

    def test_initialization(self, clustering_instance):
        """Test de inicialización."""
        assert clustering_instance.random_state == 42
        assert hasattr(clustering_instance, 'scaler')
        assert clustering_instance.models == {}
        assert clustering_instance.results == {}

    def test_prepare_data(self, clustering_instance, sample_data):
        """Test de preparación de datos."""
        features = ['Age', 'Annual_Income_k', 'Spending_Score', 'Frequency_Visits_Month']
        X_scaled = clustering_instance.prepare_data(sample_data, features)

        assert X_scaled.shape == (100, 4)
        assert abs(X_scaled.mean()) < 1e-10  # Media cercana a 0
        assert abs(X_scaled.std() - 1) < 0.1  # Desviación estándar cercana a 1

    def test_find_optimal_k(self, clustering_instance, sample_data):
        """Test de búsqueda de K óptimo."""
        features = ['Age', 'Annual_Income_k', 'Spending_Score', 'Frequency_Visits_Month']
        clustering_instance.prepare_data(sample_data, features)

        optimal_k = clustering_instance.find_optimal_k(max_k=6)

        assert 2 <= optimal_k <= 6
        assert hasattr(clustering_instance, 'k_scores')
        assert hasattr(clustering_instance, 'k_inertias')
        assert len(clustering_instance.k_scores) == 5  # k de 2 a 6

    def test_compare_algorithms(self, clustering_instance, sample_data):
        """Test de comparación de algoritmos."""
        features = ['Age', 'Annual_Income_k', 'Spending_Score', 'Frequency_Visits_Month']
        clustering_instance.prepare_data(sample_data, features)

        results = clustering_instance.compare_algorithms(n_clusters=3)

        assert len(results) >= 3  # Al menos 3 algoritmos
        assert 'K-Means' in results
        assert hasattr(clustering_instance, 'best_model')
        assert hasattr(clustering_instance, 'best_labels')

    def test_get_cluster_profiles(self, clustering_instance, sample_data):
        """Test de obtención de perfiles de cluster."""
        features = ['Age', 'Annual_Income_k', 'Spending_Score', 'Frequency_Visits_Month']
        clustering_instance.prepare_data(sample_data, features)
        clustering_instance.compare_algorithms(n_clusters=3)

        profiles = clustering_instance.get_cluster_profiles()

        assert isinstance(profiles, pd.DataFrame)
        assert profiles.shape[0] <= 3  # Máximo 3 clusters

    def test_get_evaluation_summary(self, clustering_instance, sample_data):
        """Test de resumen de evaluación."""
        features = ['Age', 'Annual_Income_k', 'Spending_Score', 'Frequency_Visits_Month']
        clustering_instance.prepare_data(sample_data, features)
        clustering_instance.compare_algorithms(n_clusters=3)

        summary = clustering_instance.get_evaluation_summary()

        assert isinstance(summary, pd.DataFrame)
        assert 'Algorithm' in summary.columns
        assert 'Silhouette_Score' in summary.columns
        assert len(summary) > 0


class TestConfigValidation:
    """Tests para validar la configuración."""

    def test_clustering_config_exists(self):
        """Test de existencia de configuración de clustering."""
        assert 'features_for_clustering' in CLUSTERING_CONFIG
        assert 'random_state' in CLUSTERING_CONFIG
        assert len(CLUSTERING_CONFIG['features_for_clustering']) >= 2

    def test_config_values(self):
        """Test de valores de configuración."""
        assert isinstance(CLUSTERING_CONFIG['random_state'], int)
        assert CLUSTERING_CONFIG['random_state'] >= 0
        assert isinstance(CLUSTERING_CONFIG['features_for_clustering'], list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
