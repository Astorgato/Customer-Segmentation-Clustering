"""
Módulo de algoritmos de clustering para segmentación de clientes.

Este módulo contiene implementaciones de diferentes algoritmos de clustering
optimizados para análisis de segmentación de clientes retail.

Autor: Cristian Astorga
Fecha: Octubre 2025
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class CustomerSegmentationClustering:
    """
    Clase principal para análisis de clustering de segmentación de clientes.

    Implementa múltiples algoritmos de clustering y métricas de evaluación
    para identificar el mejor modelo de segmentación.
    """

    def __init__(self, random_state=42):
        """
        Inicializa el objeto de clustering.

        Parameters:
        -----------
        random_state : int, default=42
            Semilla para reproducibilidad de resultados
        """
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        self.best_model = None

    def prepare_data(self, X, feature_columns=None):
        """
        Prepara y normaliza los datos para clustering.

        Parameters:
        -----------
        X : DataFrame or array-like
            Datos de entrada
        feature_columns : list, optional
            Columnas específicas a usar para clustering

        Returns:
        --------
        X_scaled : array
            Datos normalizados
        """
        if isinstance(X, pd.DataFrame) and feature_columns:
            X = X[feature_columns]

        self.X_original = X
        self.X_scaled = self.scaler.fit_transform(X)

        return self.X_scaled

    def find_optimal_k(self, max_k=10, method='silhouette'):
        """
        Encuentra el número óptimo de clusters usando diferentes métodos.

        Parameters:
        -----------
        max_k : int, default=10
            Número máximo de clusters a evaluar
        method : str, default='silhouette'
            Método de evaluación ('silhouette', 'elbow', 'gap')

        Returns:
        --------
        optimal_k : int
            Número óptimo de clusters
        """
        k_range = range(2, max_k + 1)
        scores = []
        inertias = []

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = kmeans.fit_predict(self.X_scaled)

            # Silhouette Score
            sil_score = silhouette_score(self.X_scaled, labels)
            scores.append(sil_score)
            inertias.append(kmeans.inertia_)

        if method == 'silhouette':
            optimal_k = k_range[np.argmax(scores)]
        elif method == 'elbow':
            # Método del codo simple
            optimal_k = self._find_elbow(inertias, k_range)

        self.optimal_k = optimal_k
        self.k_scores = dict(zip(k_range, scores))
        self.k_inertias = dict(zip(k_range, inertias))

        return optimal_k

    def _find_elbow(self, inertias, k_range):
        """Encuentra el codo en la curva de inertia."""
        # Implementación simple del método del codo
        diff1 = np.diff(inertias)
        diff2 = np.diff(diff1)
        elbow_idx = np.argmax(diff2) + 2  # +2 porque diff reduce el tamaño
        return k_range[elbow_idx] if elbow_idx < len(k_range) else k_range[-1]

    def compare_algorithms(self, n_clusters=None):
        """
        Compara diferentes algoritmos de clustering.

        Parameters:
        -----------
        n_clusters : int, optional
            Número de clusters. Si None, usa optimal_k

        Returns:
        --------
        comparison_results : dict
            Diccionario con resultados de cada algoritmo
        """
        if n_clusters is None:
            n_clusters = getattr(self, 'optimal_k', 5)

        # Definir algoritmos
        algorithms = {
            'K-Means': KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10),
            'Gaussian_Mixture': GaussianMixture(n_components=n_clusters, random_state=self.random_state),
            'Agglomerative': AgglomerativeClustering(n_clusters=n_clusters, linkage='ward'),
            'DBSCAN': DBSCAN(eps=0.8, min_samples=10)
        }

        for name, algorithm in algorithms.items():
            try:
                # Ajustar modelo
                if name == 'Gaussian_Mixture':
                    labels = algorithm.fit_predict(self.X_scaled)
                else:
                    labels = algorithm.fit_predict(self.X_scaled)

                # Calcular métricas
                n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)
                n_noise = list(labels).count(-1)

                if n_clusters_found > 1:
                    sil_score = silhouette_score(self.X_scaled, labels)
                    ch_score = calinski_harabasz_score(self.X_scaled, labels)
                    db_score = davies_bouldin_score(self.X_scaled, labels)
                else:
                    sil_score = ch_score = db_score = np.nan

                self.results[name] = {
                    'model': algorithm,
                    'labels': labels,
                    'n_clusters': n_clusters_found,
                    'n_noise': n_noise,
                    'silhouette_score': sil_score,
                    'calinski_harabasz_score': ch_score,
                    'davies_bouldin_score': db_score
                }

            except Exception as e:
                print(f"Error with {name}: {str(e)}")
                self.results[name] = None

        # Seleccionar mejor modelo
        self._select_best_model()

        return self.results

    def _select_best_model(self):
        """Selecciona el mejor modelo basado en las métricas."""
        best_score = -1
        best_name = None

        for name, result in self.results.items():
            if result and not np.isnan(result['silhouette_score']):
                if result['silhouette_score'] > best_score:
                    best_score = result['silhouette_score']
                    best_name = name

        if best_name:
            self.best_model = best_name
            self.best_labels = self.results[best_name]['labels']

    def get_cluster_profiles(self):
        """
        Calcula perfiles estadísticos de cada cluster.

        Returns:
        --------
        profiles : DataFrame
            Estadísticas descriptivas por cluster
        """
        if not hasattr(self, 'best_labels'):
            raise ValueError("Debe ejecutar compare_algorithms() primero")

        df_with_clusters = self.X_original.copy()
        df_with_clusters['Cluster'] = self.best_labels

        profiles = df_with_clusters.groupby('Cluster').agg(['mean', 'std', 'count'])

        return profiles

    def predict_cluster(self, X_new):
        """
        Predice el cluster para nuevos datos.

        Parameters:
        -----------
        X_new : array-like
            Nuevos datos para clasificar

        Returns:
        --------
        predictions : array
            Clusters predichos
        """
        if not self.best_model:
            raise ValueError("Debe entrenar el modelo primero")

        X_new_scaled = self.scaler.transform(X_new)
        model = self.results[self.best_model]['model']

        if hasattr(model, 'predict'):
            return model.predict(X_new_scaled)
        else:
            # Para DBSCAN u otros algoritmos que no tienen predict
            return model.fit_predict(X_new_scaled)

    def get_evaluation_summary(self):
        """
        Retorna un resumen de las métricas de evaluación.

        Returns:
        --------
        summary : DataFrame
            Resumen de métricas por algoritmo
        """
        summary_data = []

        for name, result in self.results.items():
            if result:
                summary_data.append({
                    'Algorithm': name,
                    'Silhouette_Score': result['silhouette_score'],
                    'Calinski_Harabasz': result['calinski_harabasz_score'],
                    'Davies_Bouldin': result['davies_bouldin_score'],
                    'N_Clusters': result['n_clusters'],
                    'N_Noise': result['n_noise']
                })

        return pd.DataFrame(summary_data).round(3)


def create_customer_personas(cluster_profiles, cluster_labels):
    """
    Crea personas de clientes basadas en los perfiles de clusters.

    Parameters:
    -----------
    cluster_profiles : DataFrame
        Perfiles estadísticos de clusters
    cluster_labels : array
        Etiquetas de clusters

    Returns:
    --------
    personas : dict
        Diccionario con descripción de cada persona
    """
    personas = {}

    for cluster_id in np.unique(cluster_labels):
        if cluster_id != -1:  # Excluir ruido de DBSCAN
            profile = cluster_profiles.loc[cluster_id]

            # Extraer características principales
            avg_age = profile[('Age', 'mean')] if 'Age' in profile.index.get_level_values(0) else 0
            avg_income = profile[('Annual_Income_k', 'mean')] if 'Annual_Income_k' in profile.index.get_level_values(0) else 0
            avg_spending = profile[('Spending_Score', 'mean')] if 'Spending_Score' in profile.index.get_level_values(0) else 0
            avg_frequency = profile[('Frequency_Visits_Month', 'mean')] if 'Frequency_Visits_Month' in profile.index.get_level_values(0) else 0

            # Generar descripción automática
            personas[cluster_id] = {
                'avg_age': avg_age,
                'avg_income': avg_income,
                'avg_spending': avg_spending,
                'avg_frequency': avg_frequency,
                'size': profile[profile.index[0]]['count'] if len(profile) > 0 else 0
            }

    return personas


if __name__ == "__main__":
    # Ejemplo de uso
    print("Módulo de clustering para segmentación de clientes")
    print("Uso: from clustering_algorithms import CustomerSegmentationClustering")
