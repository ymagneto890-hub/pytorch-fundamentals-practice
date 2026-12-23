# PyTorch Fundamentals Practice

Colección de mini-proyectos prácticos que he ido creando para **agrupar en un solo sitio los conceptos de distintos notebooks y ejercicios de PyTorch Fundamentals** (en lugar de dejarlos sueltos en cuadernos separados) y organizarlos con la estructura de un proyecto real (src/, configs/, 	ests/, 
otebooks/, main.py).

## Estructura del repositorio

Cada carpeta es un proyecto independiente:

- **[01_tabular_neural_networks](./01_tabular_neural_networks/)** — Primer ejercicio: agrupa los conceptos clave de las Semanas 1–4 de *PyTorch Fundamentals* aplicados a datos tabulares (california_housing.csv y reast_cancer.csv): normalización z-score y validación anti-NaN, Dataset y DataModule sin *data leakage*, SingleNeuronModel, LinearBlock, FlexibleMLP, Trainer con checkpoints/early stopping, métricas, inspección de shapes/gradientes y tests con pytest.

*(Próximas carpetas añadirán otros bloques de los notebooks, como visión por computador / CNNs.)*
