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
  metricas_preliminares.py  métricas del informe de avance (1 división)
  evaluacion_final.py       evaluación final: UMAP+kNN vs. PCA+kNN, IF y AE; 5 repeticiones,
                            severidad y confusión fuga vs. FDI
  diagnosticador.py         modelo para el dashboard: entrena/guarda y diagnosticar(y, u)
  demo_tiempo_real.py       ejemplo de diagnóstico en tiempo real (cada 30 s)
  dashboard.py              servidor del panel local
  dashboard.html            interfaz del monitor térmico
tests/
  test_plan_pruebas.py      plan de pruebas P1–P8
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
python src/metricas_preliminares.py    # ~1 min (resultados del avance)
python src/evaluacion_final.py         # ~5 min (resultados de la presentación final)
python src/diagnosticador.py           # ~1 min, crea modelos/diagnosticador.joblib (no se versiona)
python src/demo_tiempo_real.py --clase fuga_termica --rapido
python -m pytest -v tests/
```

## Dashboard local

Generar el modelo con `python src/diagnosticador.py` y ejecutar:

```bash
python src/dashboard.py
```

Abrir http://127.0.0.1:8501. En Windows con el entorno del proyecto:
`.\.venv\Scripts\python.exe src/dashboard.py`.

El menú enlaza a monitoreo, diagnóstico y configuración. El panel muestra
temperatura, calefactor y probabilidades; permite iniciar, pausar y reiniciar.
Muestreo: 2 s; ventana: 60 s; diagnóstico cada 30 s, desde las 60 muestras
(30 de calentamiento y 30 de análisis).
Las velocidades 10× y 30× son demostraciones con tiempos simulados.
El historial agrupa las alertas por tipo detectado, registra su cierre y permite
filtrarlas o descargarlas en CSV. Se conserva entre corridas mientras el servidor
esté abierto; el CSV incluye tiempos simulados y la fecha de registro en UTC.

## Modelo

```
T[k+1] = T[k] + α (T_amb − T[k]) + β u[k] + q[k] + w[k]
y[k]   = T[k] + s[k] + v[k] + d[k]
```

α = 0,04, β = 0,8 °C, Ts = 2 s, T_amb = 22 °C, consigna 31 °C ± 0,5 °C, σ_v = 0,05 °C.
q: fuga térmica, s: deriva del sensor, v: ruido del sensor, d: dato inyectado por FDI.

## Estado (presentación final)

- [x] Línea base PCA + kNN en las mismas condiciones que UMAP + kNN
- [x] 5 repeticiones por corrida; tabla meta vs. medido (`resultados/tabla_meta_vs_medido.csv`)
- [x] Desempeño por clase y severidad, incluido un conjunto de severidad muy baja
- [x] Análisis de la confusión fuga temprana vs. FDI
- [x] Diagnosticador listo para el dashboard (`src/diagnosticador.py`)
- [x] Plan de pruebas P1–P8 (8/8 aprobadas)
