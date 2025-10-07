"""
Setup script para el proyecto Customer Segmentation Clustering.

Para instalar en modo desarrollo:
    pip install -e .

Para construir distribución:
    python setup.py sdist bdist_wheel
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="customer-segmentation-clustering",
    version="1.0.0",
    author="Cristian Astorga",
    author_email="cristian.astorga@email.com",
    description="Un proyecto completo de segmentación de clientes usando Machine Learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Astorgato/Customer-Segmentation-Clustering",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "flake8>=6.0",
            "isort>=5.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "customer-segmentation=main:main",
        ],
    },
    package_data={
        "": ["*.csv", "*.md", "*.txt"],
    },
    include_package_data=True,
)
