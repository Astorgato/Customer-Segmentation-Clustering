#!/usr/bin/env python3
"""
Script principal para ejecutar el análisis de segmentación de clientes.

Este script ejecuta todo el pipeline de análisis de clustering
de manera automatizada.

Uso:
    python main.py

Autor: Cristian Astorga
Fecha: Octubre 2025
"""

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Backend no interactivo para servidores
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Añadir src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from clustering_algorithms import CustomerSegmentationClustering
from config import CLUSTERING_CONFIG, VISUALIZATION_CONFIG, RESULTS_DIR


def main():
    """Función principal del análisis."""
    print("🚀 INICIANDO ANÁLISIS DE SEGMENTACIÓN DE CLIENTES")
    print("=" * 60)

    # 1. Cargar datos
    print("📊 Cargando dataset...")
    data_path = 'data/retail_customer_segmentation_dataset.csv'

    if not os.path.exists(data_path):
        print(f"❌ Error: No se encontró el archivo {data_path}")
        return False

    df = pd.read_csv(data_path)
    print(f"✅ Dataset cargado: {df.shape[0]} clientes, {df.shape[1]} características")

    # 2. Inicializar clustering
    print("\n🤖 Inicializando análisis de clustering...")
    clustering_analyzer = CustomerSegmentationClustering(
        random_state=CLUSTERING_CONFIG['random_state']
    )

    # 3. Preparar datos
    features = CLUSTERING_CONFIG['features_for_clustering']
    X_scaled = clustering_analyzer.prepare_data(df, features)
    print(f"✅ Datos preparados: {len(features)} características normalizadas")

    # 4. Encontrar K óptimo
    print("\n🎯 Buscando número óptimo de clusters...")
    optimal_k = clustering_analyzer.find_optimal_k(
        max_k=CLUSTERING_CONFIG['max_clusters']
    )
    print(f"✅ K óptimo encontrado: {optimal_k}")

    # 5. Comparar algoritmos
    print("\n⚖️ Comparando algoritmos de clustering...")
    results = clustering_analyzer.compare_algorithms(n_clusters=optimal_k)

    evaluation_summary = clustering_analyzer.get_evaluation_summary()
    print("\n📊 RESUMEN DE EVALUACIÓN:")
    print(evaluation_summary.to_string(index=False))

    print(f"\n🏆 Mejor algoritmo: {clustering_analyzer.best_model}")
    print(f"🎖️ Silhouette Score: {results[clustering_analyzer.best_model]['silhouette_score']:.3f}")

    # 6. Guardar resultados
    print("\n💾 Guardando resultados...")
    df_with_clusters = df.copy()
    df_with_clusters['Cluster'] = clustering_analyzer.best_labels

    output_path = 'data/retail_customer_segmentation_results.csv'
    df_with_clusters.to_csv(output_path, index=False)
    print(f"✅ Resultados guardados en: {output_path}")

    # 7. Generar reporte de clusters
    print("\n📝 Generando reporte de clusters...")
    cluster_profiles = clustering_analyzer.get_cluster_profiles()

    print("\n🎭 PERFILES DE CLUSTERS:")
    print("-" * 40)

    cluster_insights = {
        0: "Jóvenes Moderados",
        1: "High-Value Millennials", 
        2: "Pragmáticos Frecuentes",
        3: "Seniors Conservadores",
        4: "Jóvenes Ahorradores"
    }

    for cluster_id in sorted(df_with_clusters['Cluster'].unique()):
        cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster_id]
        size = len(cluster_data)
        percentage = (size / len(df_with_clusters)) * 100

        name = cluster_insights.get(cluster_id, f"Cluster {cluster_id}")
        print(f"\n🎯 CLUSTER {cluster_id}: {name}")
        print(f"   📊 Tamaño: {size} clientes ({percentage:.1f}%)")
        print(f"   📈 Edad promedio: {cluster_data['Age'].mean():.1f} años")
        print(f"   💰 Ingreso promedio: ${cluster_data['Annual_Income_k'].mean():.1f}k")
        print(f"   🛒 Spending Score: {cluster_data['Spending_Score'].mean():.1f}/100")
        print(f"   🏪 Visitas mensuales: {cluster_data['Frequency_Visits_Month'].mean():.1f}")

    # 8. Métricas finales
    print("\n📈 MÉTRICAS FINALES DEL MODELO:")
    print("-" * 40)
    best_result = results[clustering_analyzer.best_model]
    print(f"Silhouette Score: {best_result['silhouette_score']:.3f}")
    print(f"Calinski-Harabasz Score: {best_result['calinski_harabasz_score']:.2f}")
    print(f"Davies-Bouldin Score: {best_result['davies_bouldin_score']:.3f}")

    print("\n✨ ANÁLISIS COMPLETADO EXITOSAMENTE ✨")
    print("🎉 Revisa los archivos en la carpeta 'data/' para los resultados")

    return True


if __name__ == "__main__":
    success = main()
    if success:
        print("\n🚀 Para continuar el análisis, abre el notebook:")
        print("   jupyter notebook notebooks/customer_segmentation_analysis.ipynb")
    else:
        print("\n❌ El análisis falló. Revisa los errores anteriores.")
        sys.exit(1)
