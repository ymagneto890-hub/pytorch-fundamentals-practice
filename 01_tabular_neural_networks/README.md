# Proyecto de Práctica: PyTorch Fundamentals (Datos Tabulares)

Esta carpeta es tu **versión de práctica** (con `# TODO` y pistas a los notebooks de `PyTorch-Fundamentals`).
La solución completa y funcional está guardada en `../Proyecto_Solucion/`.

## Orden recomendado para resolverlo

Ve completando los archivos en orden y lanza `python -m pytest` después de cada bloque para comprobar que tus soluciones pasan los tests:

1. `src/data/transforms.py` — Validación anti-NaN (para normalización usamos `StandardScaler` de `scikit-learn`) (Semanas 1 y 3)
2. `src/data/dataset.py` — `TabularDataset` (`__init__`, `__len__`, `__getitem__`) (Semana 3)
3. `src/data/datamodule.py` — Split reproducible + normalización sin *data leakage* + `DataLoader` (Semanas 2 y 3)
   - Comprueba con: `python -m pytest tests/test_dataset.py`
4. `src/models/single_neuron.py` — Neurona simple (Semana 1)
5. `src/models/blocks.py` — Activaciones y `LinearBlock` (Semanas 1 y 4)
6. `src/models/mlp.py` — `FlexibleMLP` modular (Semana 4)
7. `src/training/losses.py` — Factorías de pérdidas y optimizadores (Semanas 1, 2 y 4)
8. `src/training/trainer.py` — `train_epoch`, `validate_epoch`, `fit`, `predict`, checkpoints (Semanas 2 y 4)
9. `src/evaluation/metrics.py` — Métricas de regresión y clasificación (Semanas 1 y 2)
10. `src/utils/inspector.py` — Conteo de parámetros, forward hooks de shapes y flujo de gradientes (Semana 4 Lab 2)
    - Comprueba con: `python -m pytest tests/test_models.py`
11. `main.py` — Integración completa del pipeline desde YAML

## Comandos útiles

```bash
# Correr todos los tests unitarios
python -m pytest

# Cuando completes main.py, prueba ambos problemas:
python main.py --config configs/baseline_config.yaml
python main.py --config configs/classification_cancer.yaml
```
