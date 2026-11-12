# S5 — Diagnóstico de anomalías con representación geométrica y dashboard

Proyecto Integrador, Análisis y Diseño de Sistemas Ciber-Físicos (UdeC, 2026-2).
Integrantes: Natalia Contreras, Alan Martin, Jocabed López, Diego Oyarzo.

Se simula una cámara térmica con calefactor ON/OFF y se generan cuatro clases de comportamiento
(normal, fuga térmica, sensor degradado y ataque FDI). Luego se compara UMAP + clasificador
contra Isolation Forest y un autoencoder.

## Estructura

```
src/
  planta.py                 modelo de la planta, controlador ON/OFF e inyección de anomalías
  generar_dataset.py        genera data/dataset.csv (4 clases) y data/corridas.json
  graficos.py               figuras del hito (figs/)
  features.py               ventanas de 60 s y características (solo usa y[k] y u[k])
  metricas_preliminares.py  UMAP+kNN vs. Isolation Forest vs. Autoencoder
tests/
  test_plan_pruebas.py      plan de pruebas P1–P7
data/                       dataset generado
figs/                       figuras
resultados/                 métricas (JSON) y registro de pruebas
docs/                       texto para el informe
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
python src/generar_dataset.py          # 160 corridas (40 por clase), 20 min c/u, Ts = 2 s
python src/graficos.py
python src/metricas_preliminares.py    # ~1 min
python -m pytest -v tests/
```

## Modelo

```
T[k+1] = T[k] + α (T_amb − T[k]) + β u[k] + q[k] + w[k]
y[k]   = T[k] + s[k] + v[k] + d[k]
```

α = 0,04, β = 0,8 °C, Ts = 2 s, T_amb = 22 °C, consigna 31 °C ± 0,5 °C, σ_v = 0,05 °C.
q: fuga térmica, s: deriva del sensor, v: ruido del sensor, d: dato inyectado por FDI.

## Estado (Entrega 1)

- [x] Simulación de la planta en lazo abierto validada contra la solución analítica
- [x] Generación de las 4 clases con severidad e instante de inicio aleatorios
- [x] Dataset CSV reproducible (semilla 2026)
- [x] Primeras métricas de los 3 métodos
- [x] Plan de pruebas P1–P7 automatizado (7/7 aprobadas)
- [ ] Ajuste de hiperparámetros y escenarios más difíciles (Entrega 2)
- [ ] Dashboard con alertas (Entrega 2–final)
