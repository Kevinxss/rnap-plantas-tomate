| Modelo | F1 macro (prueba) | Exactitud (prueba) | Tiempo de entrenamiento (s) | Hiperparámetros |
|---|---|---|---|---|
| Random Forest (rasgos) | 0.7972 ± 0.0009 | 0.8419 ± 0.0010 | 2.5 ± 0.0 | {"n_estimators": 100, "max_depth": null, "max_features": 0.5} |
| CNN simple | 0.9436 ± 0.0102 | 0.9556 ± 0.0085 | 433.2 ± 82.5 | lr=0.003 |
| ResNet-18 desde cero | 0.9286 ± 0.0218 | 0.9414 ± 0.0146 | 365.9 ± 143.5 | lr=0.003 |
| ResNet-18 fine-tuning | 0.9843 ± 0.0032 | 0.9875 ± 0.0017 | 213.9 ± 21.6 | lr=0.0001 |