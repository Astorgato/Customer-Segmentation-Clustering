# 🛍️ Customer Segmentation Analysis - Advanced Clustering Project

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-completed-brightgreen.svg)

**Un proyecto completo de segmentación de clientes utilizando técnicas avanzadas de Machine Learning no supervisado**

<div align="center">
  <img src="https://raw.githubusercontent.com/yourusername/customer-segmentation-clustering/main/assets/customer_segmentation_banner.png" alt="Customer Segmentation Banner" width="800"/>
</div>

---

## 📋 Descripción del Proyecto

Este proyecto implementa un **sistema avanzado de segmentación de clientes** para empresas retail, utilizando algoritmos de clustering de Machine Learning para identificar grupos homogéneos de clientes y generar insights accionables para estrategias de marketing personalizadas.

### 🎯 Objetivos Principales
- Identificar segmentos naturales de clientes basados en comportamiento y demografía
- Comparar múltiples algoritmos de clustering para seleccionar el óptimo
- Generar insights de negocio accionables para cada segmento identificado
- Proporcionar recomendaciones estratégicas basadas en datos

### 🔑 Características Clave
- ✅ **Análisis Exploratorio Completo** con visualizaciones interactivas
- ✅ **Comparación de 4 Algoritmos** de clustering (K-Means, GMM, Agglomerative, DBSCAN)
- ✅ **Validación Múltiple** usando Silhouette Score, Calinski-Harabasz y Davies-Bouldin
- ✅ **Interpretación de Negocio** con personas de cliente y estrategias específicas
- ✅ **Código Modular y Reutilizable** con documentación completa

---

## 🚀 Resultados Principales

### 📊 Métricas de Rendimiento
- **Silhouette Score:** 0.655 (Excelente estructura de clusters)
- **Algoritmo Ganador:** K-Means con 5 clusters
- **Distribución Balanceada:** Todos los clusters entre 19-21%

### 🎭 Segmentos Identificados

| Cluster | Nombre | Tamaño | Características Clave |
|---------|--------|---------|----------------------|
| 🟢 **Cluster 1** | High-Value Millennials | 20.0% | Jóvenes profesionales, altos ingresos, máximo gasto |
| 🔵 **Cluster 2** | Pragmáticos Frecuentes | 19.1% | Adultos medios, visitas frecuentes, gasto bajo |
| 🟡 **Cluster 0** | Jóvenes Moderados | 20.0% | Adultos jóvenes, ingresos medios, gasto moderado |
| 🟣 **Cluster 4** | Jóvenes Ahorradores | 20.9% | Muy jóvenes, visitas frecuentes, gasto mínimo |
| 🔴 **Cluster 3** | Seniors Conservadores | 20.0% | Adultos mayores, bajos ingresos, poco frecuentes |

---

## 🛠️ Tecnologías Utilizadas

<div align="center">

| Categoría | Tecnologías |
|-----------|-------------|
| **Core ML** | ![Python](https://img.shields.io/badge/-Python-3776AB?style=flat&logo=python&logoColor=white) ![Scikit-Learn](https://img.shields.io/badge/-Scikit%20Learn-F7931E?style=flat&logo=scikit-learn&logoColor=white) ![NumPy](https://img.shields.io/badge/-NumPy-013243?style=flat&logo=numpy&logoColor=white) |
| **Data Analysis** | ![Pandas](https://img.shields.io/badge/-Pandas-150458?style=flat&logo=pandas&logoColor=white) ![SciPy](https://img.shields.io/badge/-SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white) |
| **Visualization** | ![Matplotlib](https://img.shields.io/badge/-Matplotlib-11557c?style=flat) ![Seaborn](https://img.shields.io/badge/-Seaborn-3776AB?style=flat) |
| **Development** | ![Jupyter](https://img.shields.io/badge/-Jupyter-F37626?style=flat&logo=jupyter&logoColor=white) ![Git](https://img.shields.io/badge/-Git-F05032?style=flat&logo=git&logoColor=white) |

</div>

---

## 📁 Estructura del Proyecto

```
Customer-Segmentation-Clustering/
│
├── 📊 data/
│   ├── retail_customer_segmentation_dataset.csv      # Dataset original
│   └── retail_customer_segmentation_results.csv     # Dataset con clusters asignados
│
├── 📓 notebooks/
│   └── customer_segmentation_analysis.ipynb         # Análisis completo interactivo
│
├── 🐍 src/
│   ├── __init__.py
│   ├── data_preprocessing.py                         # Limpieza y preprocesamiento
│   ├── clustering_algorithms.py                     # Implementación de algoritmos
│   ├── evaluation_metrics.py                        # Métricas de validación
│   └── visualization.py                             # Funciones de visualización
│
├── 📈 results/
│   ├── visualizations/                              # Gráficos generados
│   │   ├── elbow_method_analysis.png
│   │   ├── cluster_distribution.png
│   │   └── cluster_heatmap.png
│   └── cluster_analysis_report.pdf                  # Reporte ejecutivo
│
├── 🧪 tests/
│   ├── test_clustering.py                           # Tests unitarios
│   └── test_data_processing.py
│
├── 📋 requirements.txt                              # Dependencias del proyecto
├── 🐳 Dockerfile                                   # Containerización
├── 📖 README.md                                    # Este archivo
└── 📄 LICENSE                                      # Licencia MIT
```

---

## 🚀 Quick Start

### 1️⃣ Clonar el Repositorio
```bash
git clone https://github.com/Astorgato/Customer-Segmentation-Clustering.git
cd Customer-Segmentation-Clustering
```

### 2️⃣ Configurar el Entorno
```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno (Windows)
venv\Scripts\activate
# Activar entorno (macOS/Linux)
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

### 3️⃣ Ejecutar el Análisis
```bash
# Opción 1: Jupyter Notebook (Recomendado)
jupyter notebook notebooks/customer_segmentation_analysis.ipynb

# Opción 2: Script directo
python src/main.py
```

### 4️⃣ Ver Resultados
Los resultados se generarán en la carpeta `results/` incluyendo:
- 📊 Visualizaciones de clusters
- 📄 Reporte de análisis en PDF
- 💾 Dataset con clusters asignados

---

## 📊 Análisis y Visualizaciones

### 🔍 Método del Codo + Silhouette Analysis
<img src="results/visualizations/elbow_method_analysis.png" alt="Elbow Method" width="600"/>

### 🎨 Distribución de Clusters
<img src="results/visualizations/cluster_distribution.png" alt="Cluster Distribution" width="600"/>

### 🔥 Heatmap de Perfiles de Cluster
<img src="results/visualizations/cluster_heatmap.png" alt="Cluster Heatmap" width="600"/>

---

## 💼 Insights de Negocio

### 🎯 Estrategias Recomendadas por Segmento

#### 💎 High-Value Millennials (Prioridad Alta)
- **ROI Estimado:** 3.5-4.0x
- **Estrategias:** Programa VIP, productos premium, marketing experiencial
- **Presupuesto:** 40% del total de marketing

#### 🔄 Pragmáticos Frecuentes (Prioridad Media-Alta)
- **ROI Estimado:** 2.5-3.0x
- **Estrategias:** Programa de lealtad, ofertas familiares, descuentos por volumen
- **Presupuesto:** 25% del total de marketing

#### 📈 Segmentos de Crecimiento (Clusters 0 y 4)
- **ROI Estimado:** 1.5-2.5x
- **Estrategias:** Marketing digital, descuentos estudiantiles, referidos
- **Presupuesto:** 30% del total de marketing

---

## 🔬 Metodología Técnica

### Algoritmos Comparados
1. **K-Means Clustering** ⭐ (Seleccionado)
2. **Gaussian Mixture Model**
3. **Agglomerative Clustering**
4. **DBSCAN**

### Métricas de Evaluación
- **Silhouette Score:** Calidad de separación entre clusters
- **Calinski-Harabasz Index:** Ratio de dispersión entre/dentro clusters
- **Davies-Bouldin Index:** Promedio de similitud entre clusters

### Pipeline de Procesamiento
1. **EDA** → Análisis exploratorio y detección de patrones
2. **Preprocessing** → Normalización con StandardScaler
3. **Feature Selection** → Variables numéricas relevantes
4. **Model Comparison** → Evaluación de múltiples algoritmos
5. **Validation** → Métricas cruzadas de validación
6. **Interpretation** → Análisis de perfiles de cluster

---

## 📈 Métricas de Rendimiento

| Métrica | Valor | Interpretación |
|---------|--------|----------------|
| **Silhouette Score** | 0.655 | Excelente (>0.5) |
| **Calinski-Harabasz** | 1877.28 | Alto (mejor separación) |
| **Davies-Bouldin** | 0.479 | Excelente (<1.0) |
| **Inertia** | 306.35 | Clusters compactos |

---

## 🤝 Contribuir

¡Las contribuciones son bienvenidas! Por favor:

1. **Fork** el proyecto
2. Crear una **feature branch** (`git checkout -b feature/amazing-feature`)
3. **Commit** los cambios (`git commit -m 'Add amazing feature'`)
4. **Push** a la branch (`git push origin feature/amazing-feature`)
5. Abrir un **Pull Request**

### 🐛 Reportar Issues
- Usa las **plantillas de issues** disponibles
- Incluye **logs** y **screenshots** cuando sea relevante
- Especifica el **entorno** (OS, Python version, etc.)

---

## 📄 Licencia

Este proyecto está bajo la **Licencia MIT**. Ver el archivo [LICENSE](LICENSE) para más detalles.

---

## 👨‍💻 Autor

**Cristian Astorga**  
Data Scientist | Machine Learning Engineer

- 🌐 **GitHub:** [@Astorgato](https://github.com/Astorgato)
- 💼 **LinkedIn:** [Cristian Astorga](https://linkedin.com/in/cristianastorga)
- 📧 **Email:** cristian.astorga@email.com
- 🌍 **Portfolio:** [astorgato.github.io](https://astorgato.github.io)

---

## 🙏 Agradecimientos

- **Scikit-learn community** por las herramientas de ML
- **Pandas development team** por el manejo de datos
- **Matplotlib & Seaborn** por las capacidades de visualización
- **Open source community** por hacer posible este proyecto

---

## 📚 Referencias y Recursos Adicionales

1. **Papers:**
   - Kaufman, L., & Rousseeuw, P. J. (2009). *Finding Groups in Data*
   - Arthur, D., & Vassilvitskii, S. (2007). *k-means++: The advantages of careful seeding*

2. **Documentación Técnica:**
   - [Scikit-learn Clustering User Guide](https://scikit-learn.org/stable/modules/clustering.html)
   - [Customer Segmentation Best Practices](https://www.example.com)

3. **Datasets Relacionados:**
   - [Mall Customer Segmentation Data](https://www.kaggle.com/vjchoudhary7/customer-segmentation-tutorial-in-python)
   - [Retail Analytics Dataset](https://archive.ics.uci.edu/ml/datasets.php)

---

<div align="center">

**⭐ Si este proyecto te fue útil, por favor dale una estrella ⭐**

**🔄 ¡Compartir es cuidar! Fork y mejora este proyecto 🔄**

</div>

---

*Desarrollado con ❤️ usando Python y mucho ☕*
