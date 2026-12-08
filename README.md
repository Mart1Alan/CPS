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
  sesion_monitor.py         adquisición y diagnóstico en segundo plano
  registro_servicio.py       respaldo local de sesiones y ensayos
  metricas_servicio.js       cálculo y seguimiento de KPIs en el navegador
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

El menú enlaza a configuración, monitoreo, diagnóstico, alertas y KPIs de servicio. El panel muestra
temperatura, calefactor y probabilidades; permite iniciar, pausar y reiniciar.
Muestreo: 2 s; ventana: 60 s; diagnóstico cada 30 s, desde las 60 muestras
(30 de calentamiento y 30 de análisis).
La duración se puede elegir entre 20, 30 y 40 minutos (600, 900 y 1200 muestras).
La consigna de 31 °C y el muestreo de 2 s se mantienen como en el entrenamiento;
cambiarlos requiere validar de nuevo el diagnosticador. La configuración se conserva
al reiniciar el servidor. Las velocidades 10× y 30× son demostraciones con tiempos simulados.
El historial agrupa las alertas por tipo detectado, registra su cierre y permite
filtrarlas o descargarlas en CSV. Se conserva entre corridas y reinicios del servidor;
el CSV incluye tiempos simulados y la fecha de registro en UTC.

Los KPIs de servicio se miden automáticamente para la corrida actual. Al iniciar
comienza el seguimiento; al pausar se congela; al terminar se detiene. Reiniciar
la corrida o cambiar su configuración limpia el panel y archiva el ensayo anterior.
La recuperación solo muestra ensayos asociados a la misma corrida.
A 10× o 30× se registran pruebas de carga con tiempos reales, separadas del ensayo
nominal a 1× y sin evaluar las metas normales.
Para evaluar las metas, completar al menos 30 minutos de adquisición activa a 1×;
una corrida de 40 minutos permite alcanzar esa duración. Descargar el resumen CSV
o el informe JSON con los registros y métodos. La disponibilidad se estima por sondeos;
el retraso usa la adquisición registrada en el simulador y la recepción en el panel,
con la duración completa de la petición como cota superior.
El guardado automático respalda los ensayos en registros/ y en el navegador.
Al recargar la pestaña, un ensayo activo se recupera como interrumpido, sin sumar
tiempo no observado. Un ensayo acelerado, interrumpido o de menos de 30 minutos
de adquisición activa no evalúa cumplimiento.
La adquisición se ejecuta en segundo plano; sus marcas reales y los diagnósticos
quedan en registros/eventos.jsonl. La sesión se recupera pausada al reiniciar.
Los registros locales están excluidos de Git.


La [guía de uso y períodos de ejecución](docs/guia_dashboard.txt) reúne los pasos
para preparar el entorno, usar el panel y consultar los tiempos configurados y medidos.

El ensayo del 8 de diciembre de 2026 completó una corrida de 40 minutos a 1× en
operación normal, con 1200 muestras, 77 diagnósticos y ninguna consulta fallida.
Las cuatro metas de servicio se cumplieron en este ensayo local. Evidencias:

- [Resultados explicados](resultados/servicio_2026-12-08/resultado-ensayo.txt).
- [Resumen CSV](resultados/servicio_2026-12-08/resumen-servicio.csv).
- [Informe JSON con registros detallados](resultados/servicio_2026-12-08/informe-servicio.json).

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
