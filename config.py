"""
Archivo de configuración para el proyecto de segmentación de clientes.

Contiene parámetros globales, rutas de archivos y configuraciones
para los diferentes componentes del proyecto.

Autor: Cristian Astorga
Fecha: Octubre 2025
"""

import os
from pathlib import Path

# Configuración de proyecto
PROJECT_NAME = "Customer Segmentation Clustering"
PROJECT_VERSION = "1.0.0"
AUTHOR = "Cristian Astorga"

# Rutas del proyecto
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"

# Crear directorios si no existen
for directory in [DATA_DIR, RESULTS_DIR, NOTEBOOKS_DIR, SRC_DIR]:
    directory.mkdir(exist_ok=True)

# Archivos de datos
RAW_DATA_FILE = DATA_DIR / "retail_customer_segmentation_dataset.csv"
PROCESSED_DATA_FILE = DATA_DIR / "retail_customer_segmentation_results.csv"

# Parámetros de clustering
CLUSTERING_CONFIG = {
    "random_state": 42,
    "max_clusters": 10,
    "min_clusters": 2,
    "features_for_clustering": [
        "Age", 
        "Annual_Income_k", 
        "Spending_Score", 
        "Frequency_Visits_Month"
    ],
    "scaling_method": "standard",
    "optimal_k_method": "silhouette"
}

# Configuración de algoritmos
ALGORITHMS_CONFIG = {
    "kmeans": {
        "n_init": 10,
        "max_iter": 300,
        "tol": 1e-4
    },
    "dbscan": {
        "eps": 0.8,
        "min_samples": 10
    },
    "gaussian_mixture": {
        "covariance_type": "full",
        "max_iter": 100
    },
    "agglomerative": {
        "linkage": "ward"
    }
}

# Configuración de visualización
VISUALIZATION_CONFIG = {
    "figure_size": (12, 8),
    "color_palette": "Set2",
    "style": "whitegrid",
    "dpi": 300,
    "save_format": "png"
}

# Configuración de métricas
METRICS_CONFIG = {
    "silhouette_threshold": 0.5,
    "calinski_harabasz_threshold": 100,
    "davies_bouldin_threshold": 1.0
}

# Configuración de negocio
BUSINESS_CONFIG = {
    "high_value_threshold": 80,  # Spending score para clientes de alto valor
    "frequent_visitor_threshold": 15,  # Visitas/mes para clientes frecuentes
    "high_income_threshold": 70,  # Income en miles para altos ingresos
    "young_age_threshold": 30,  # Edad para segmento joven
    "senior_age_threshold": 50   # Edad para segmento senior
}

# Configuración de logging
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": RESULTS_DIR / "clustering_analysis.log"
}

# Configuración de exportación
EXPORT_CONFIG = {
    "csv_encoding": "utf-8",
    "csv_separator": ",",
    "excel_engine": "openpyxl",
    "json_indent": 2
}

# URLs y recursos externos
RESOURCES = {
    "kaggle_dataset": "https://www.kaggle.com/vjchoudhary7/customer-segmentation-tutorial-in-python",
    "sklearn_docs": "https://scikit-learn.org/stable/modules/clustering.html",
    "project_repo": "https://github.com/Astorgato/Customer-Segmentation-Clustering"
}

# Validación de configuración
def validate_config():
    """Valida que la configuración sea correcta."""
    required_dirs = [DATA_DIR, RESULTS_DIR, NOTEBOOKS_DIR, SRC_DIR]

    for directory in required_dirs:
        if not directory.exists():
            print(f"Advertencia: Directorio {directory} no existe")

    if len(CLUSTERING_CONFIG["features_for_clustering"]) < 2:
        raise ValueError("Se necesitan al menos 2 características para clustering")

    print("✅ Configuración validada correctamente")

if __name__ == "__main__":
    validate_config()
    print(f"Proyecto: {PROJECT_NAME} v{PROJECT_VERSION}")
    print(f"Directorio raíz: {PROJECT_ROOT}")
