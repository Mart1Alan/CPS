"""
Diagnosticador para el dashboard: UMAP + kNN entrenado con todo el dataset.

Entrenar y guardar (una vez):
    python src/diagnosticador.py            -> modelos/diagnosticador.joblib

Usar desde el dashboard:
    from diagnosticador import Diagnosticador
    diag = Diagnosticador.cargar()
    r = diag.diagnosticar(y_ventana, u_ventana)     # 30 muestras (60 s) de y[k] y u[k]
    r["clase"], r["alerta"], r["probabilidades"], r["coord_2d"]

`coord_2d` es la posición de la ventana en el espacio UMAP, para dibujarla sobre
el mapa de referencia (`fondo_2d()` devuelve los puntos de entrenamiento con su clase).
"""
import json
import time
from pathlib import Path

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from features import NOMBRES, VENTANA, caracteristicas, ventanear

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*n_jobs value.*")
RAIZ = Path(__file__).resolve().parents[1]
RUTA_MODELO = RAIZ / "modelos" / "diagnosticador.joblib"
SEMILLA = 42

MENSAJES = {
    "normal": "Operación normal",
    "fuga_termica": "ALERTA: posible fuga térmica (calor no explicado por el calefactor)",
    "sensor_degradado": "ALERTA: sensor de temperatura degradado (deriva o ruido alto)",
    "ataque_fdi": "ALERTA: posible ataque FDI (lectura incoherente con el calefactor)",
}


class Diagnosticador:
    def __init__(self, escalador, reductor, knn, fondo):
        self.escalador, self.reductor, self.knn, self._fondo = escalador, reductor, knn, fondo

    @classmethod
    def entrenar(cls, df: pd.DataFrame, inicios: dict) -> "Diagnosticador":
        import umap
        v = ventanear(df, inicios)
        v = v[v.etiqueta.notna()]
        esc = StandardScaler().fit(v[NOMBRES].values)
        X = esc.transform(v[NOMBRES].values)
        red = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEMILLA)
        Z = red.fit_transform(X)
        knn = KNeighborsClassifier(n_neighbors=7).fit(Z, v.etiqueta)
        fondo = pd.DataFrame({"x": Z[:, 0], "y": Z[:, 1], "clase": v.etiqueta.values})
        return cls(esc, red, knn, fondo)

    def guardar(self, ruta: Path = RUTA_MODELO):
        ruta.parent.mkdir(exist_ok=True)
        joblib.dump(self, ruta)

    @staticmethod
    def cargar(ruta: Path = RUTA_MODELO, precalentar: bool = True) -> "Diagnosticador":
        """Carga el modelo. Con precalentar=True hace un diagnóstico de prueba al cargar:
        la primera llamada a UMAP compila código (numba) y tarda ~10 s; así no le toca
        a la primera ventana real del dashboard."""
        diag = joblib.load(ruta)
        if precalentar:
            diag.diagnosticar(np.full(VENTANA, 31.0), np.zeros(VENTANA))
        return diag

    def diagnosticar(self, y_ventana, u_ventana) -> dict:
        y, u = np.asarray(y_ventana, float), np.asarray(u_ventana, float)
        if len(y) != VENTANA or len(u) != VENTANA:
            raise ValueError(f"La ventana debe tener {VENTANA} muestras (60 s con Ts = 2 s)")
        t0 = time.perf_counter()
        x = self.escalador.transform(caracteristicas(y, u).reshape(1, -1))
        z = self.reductor.transform(x)
        proba = self.knn.predict_proba(z)[0]
        clase = str(self.knn.classes_[np.argmax(proba)])
        return {
            "clase": clase,
            "alerta": clase != "normal",
            "mensaje": MENSAJES[clase],
            "probabilidades": {str(c): float(p) for c, p in zip(self.knn.classes_, proba)},
            "coord_2d": [float(z[0, 0]), float(z[0, 1])],
            "latencia_ms": 1000 * (time.perf_counter() - t0),
        }

    def fondo_2d(self) -> pd.DataFrame:
        """Puntos del espacio UMAP de entrenamiento (x, y, clase) para el mapa del dashboard."""
        return self._fondo


if __name__ == "__main__":
    df = pd.read_csv(RAIZ / "data" / "dataset.csv")
    meta = json.load(open(RAIZ / "data" / "corridas.json"))["corridas"]
    inicios = {m["id_simulacion"]: m["inicio_anomalia_s"] for m in meta}
    diag = Diagnosticador.entrenar(df, inicios)
    diag.guardar()
    print(f"Modelo guardado en {RUTA_MODELO.relative_to(RAIZ)}")
