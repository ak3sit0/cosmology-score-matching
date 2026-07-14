# Fisher Score Matching para ΛCDM asistido por redes neuronales

Inferencia de parámetros cosmológicos del modelo **ΛCDM** `(Ωm, σ8)` combinando tres piezas:
una **red neuronal** que aprende la *score function* de Fisher (TensorFlow/Keras), el emulador
físico **CAMB** para el espectro de potencia `P(k)`, y **MCMC** para la inferencia bayesiana posterior.

> Proyecto final del curso *Machine Learning en Cosmología* (Maestría en Física).
> Autor: **José Ake** · [github.com/ak3sit0](https://github.com/ak3sit0)
> Método basado en Sui et al. (2025), *Fisher Score Matching*.

---

## Idea

Dado un parámetro real `θ = (Ωm, σ8)`, se genera su observable físico `P(k)` con CAMB y una versión
ruidosa `θ* = θ + ε`, `ε ~ N(0, σ²)`. La red aprende a mapear el espectro al parámetro ruidoso,
aproximando la *score function* que guía un muestreo tipo Langevin/MCMC hacia la posterior.
El resultado se contrasta contra un MCMC de referencia.

## Pipeline

1. **Simulación (CAMB):** dataset sintético `(θ, θ*, P(k))`.
2. **Entrenamiento:** red neuronal (Keras) que estima la score de Fisher.
3. **Inferencia:** muestreo MCMC guiado por la red.
4. **Validación:** comparación de posteriors (corner plots) contra MCMC estándar.

## Resultados

| Dataset `P(k)` | Historia de entrenamiento | Posterior comparada |
|:---:|:---:|:---:|
| ![Pk](figures/pk_comparacion.png) | ![train](figures/historia_entrenamiento.png) | ![corner](figures/corner_comparativo.png) |

Reporte completo: [`report/Reporte_Final_ML_Cosmo.pdf`](report/Reporte_Final_ML_Cosmo.pdf).

## Reproducir

```bash
pip install -r requirements.txt
jupyter notebook notebooks/score_matching_lcdm.ipynb
```

El modelo entrenado (`models/modelo_score.keras`) y los normalizadores (`models/normalizers.json`)
están incluidos para reproducir la inferencia sin re-entrenar. La carpeta `data/` se genera al ejecutar
la fase de simulación con CAMB.

## Estructura

```
cosmology-score-matching/
├── notebooks/   score_matching_lcdm.ipynb   # pipeline completo
├── models/      modelo_score.keras · normalizers.json
├── figures/     resultados
├── report/      reporte final (PDF)
└── presentation/
```

## Stack

`camb` · `tensorflow` / `keras` · `numpy` · `matplotlib` · `seaborn` · `corner`

## Licencia

Código bajo licencia [MIT](LICENSE). © 2026 José Ake.

## Referencia

- Sui et al. (2025), *Fisher Score Matching for Simulation-Based Inference*.
