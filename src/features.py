"""
Ventaneo y extracción de características.

El detector solo usa lo que el sistema real observa: temperatura medida y[k], estado del
calefactor u[k] y los parámetros nominales del modelo. NO usa la temperatura real.
"""
import numpy as np
import pandas as pd

from planta import ParametrosPlanta

VENTANA = 30        # muestras (60 s con Ts = 2 s)
PASO = 15           # muestras (nueva ventana cada 30 s)
CALENTAMIENTO = 30  # se descartan los primeros 60 s (arranque desde T ambiente)

NOMBRES = ["media_error", "desv_y", "pendiente_y", "min_y", "max_y", "ciclo_trabajo",
           "conmutaciones", "desv_dy", "residuo_media", "residuo_desv", "residuo_max_abs"]


def caracteristicas(y: np.ndarray, u: np.ndarray, p: ParametrosPlanta = ParametrosPlanta()) -> np.ndarray:
    """Vector de características de una ventana."""
    t = np.arange(len(y))
    # residuo de predicción a un paso con el modelo nominal de la planta
    pred = y[:-1] + p.alpha * (p.T_amb - y[:-1]) + p.beta * u[:-1]
    r = y[1:] - pred
    return np.array([
        y.mean() - p.consigna,
        y.std(),
        np.polyfit(t, y, 1)[0],
        y.min(),
        y.max(),
        u.mean(),
        np.abs(np.diff(u)).sum(),
        np.diff(y).std(),
        r.mean(),
        r.std(),
        np.abs(r).max(),
    ])


def ventanear(df: pd.DataFrame, inicios: dict) -> pd.DataFrame:
    """Devuelve una fila por ventana con sus características y etiqueta.

    etiqueta: 'normal' si la ventana termina antes del inicio de la anomalía,
              la clase de la corrida si comienza después,
              None si cruza el inicio (transición; no se usa para entrenar).
    """
    p = ParametrosPlanta()
    filas = []
    for id_sim, d in df.groupby("id_simulacion", sort=False):
        y = d["temperatura_medida_C"].to_numpy()
        u = d["calefactor"].to_numpy()
        clase = d["escenario"].iloc[0]
        k0 = None if inicios[id_sim] is None else int(round(inicios[id_sim] / p.Ts))
        for s in range(CALENTAMIENTO, len(y) - VENTANA + 1, PASO):
            e = s + VENTANA - 1
            if k0 is None or e < k0:
                etiqueta = "normal"
            elif s >= k0:
                etiqueta = clase
            else:
                etiqueta = None
            filas.append([id_sim, clase, s, e, (e + 1) * p.Ts, etiqueta,
                          *caracteristicas(y[s:e + 1], u[s:e + 1], p)])
    return pd.DataFrame(filas, columns=["id_simulacion", "escenario", "k_ini", "k_fin", "t_fin_s",
                                        "etiqueta", *NOMBRES])
