"""
Customer Segmentation Clustering Package

Un paquete completo para análisis de segmentación de clientes
utilizando técnicas avanzadas de Machine Learning.

Autor: Cristian Astorga
Versión: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Cristian Astorga"

from .clustering_algorithms import CustomerSegmentationClustering
from .config import CLUSTERING_CONFIG, BUSINESS_CONFIG

__all__ = [
    "CustomerSegmentationClustering",
    "CLUSTERING_CONFIG", 
    "BUSINESS_CONFIG"
]
