| Modelo | F1 macro (prueba) | Exactitud (prueba) | Tiempo de entrenamiento (s) | Hiperparámetros |
|---|---|---|---|---|
| Random Forest (rasgos) | 0.7290 ± 0.0141 | 0.7417 ± 0.0153 | 0.3 ± 0.0 | {"n_estimators": 100, "max_depth": null, "max_features": "sqrt"} |
| CNN simple | 0.2965 ± 0.0194 | 0.3700 ± 0.0265 | 11.0 ± 0.2 | lr=0.003 |
| ResNet-18 desde cero | 0.0541 ± 0.0318 | 0.1133 ± 0.0416 | 11.5 ± 0.1 | lr=0.003 |
| ResNet-18 fine-tuning | 0.5873 ± 0.1338 | 0.6017 ± 0.1477 | 11.5 ± 0.3 | lr=0.001 |