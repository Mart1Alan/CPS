"""
Genera el dataset sintético de las 4 clases y lo guarda en data/dataset.csv.

Uso:  python src/generar_dataset.py [--corridas 40] [--muestras 600] [--semilla 2026]
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from planta import CLASES, ParametrosPlanta, anomalia_aleatoria, simular

RAIZ = Path(__file__).resolve().parents[1]


def generar(corridas_por_clase: int = 40, n: int = 600, semilla: int = 2026) -> tuple[pd.DataFrame, list]:
    p = ParametrosPlanta()
    rng = np.random.default_rng(semilla)
    tablas, meta = [], []
    id_sim = 0
    for clase in CLASES:
        for _ in range(corridas_por_clase):
            a = anomalia_aleatoria(clase, n, rng)
            r = simular(p, n, a, rng)
            df = pd.DataFrame(r).drop(columns=["temperatura_sensor_C"])
            df["escenario"] = clase
            df["id_simulacion"] = id_sim
            tablas.append(df)
            meta.append({"id_simulacion": id_sim, "escenario": clase,
                         "inicio_anomalia_s": None if clase == "normal" else a.k0 * p.Ts,
                         "gamma": a.gamma, "drift": a.drift, "sigma_final": a.sigma_final,
                         "sesgo": a.sesgo, "forma_fdi": a.forma_fdi if clase == "ataque_fdi" else None})
            id_sim += 1
    return pd.concat(tablas, ignore_index=True), meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corridas", type=int, default=40)
    ap.add_argument("--muestras", type=int, default=600)
    ap.add_argument("--semilla", type=int, default=2026)
    args = ap.parse_args()

    df, meta = generar(args.corridas, args.muestras, args.semilla)
    (RAIZ / "data").mkdir(exist_ok=True)
    df.to_csv(RAIZ / "data" / "dataset.csv", index=False, float_format="%.4f")
    with open(RAIZ / "data" / "corridas.json", "w", encoding="utf-8") as f:
        json.dump({"generado": datetime.now().isoformat(timespec="seconds"),
                   "semilla": args.semilla, "corridas": meta}, f, indent=1)
    print(f"Dataset: {len(df)} filas, {df['id_simulacion'].nunique()} corridas")
    print(df.groupby("escenario")["id_simulacion"].nunique())
