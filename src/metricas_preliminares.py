"""
Primeras métricas: UMAP + kNN vs. Isolation Forest vs. Autoencoder.

- División 70/30 POR CORRIDA (id_simulacion) para evitar fuga de información entre
  ventanas de una misma simulación.
- UMAP + kNN: supervisado, 4 clases (diagnóstico).
- Isolation Forest y Autoencoder: entrenados solo con ventanas normales; umbral = percentil 95
  del puntaje en entrenamiento normal (detección binaria normal/anómalo).
- KPIs: F1-macro, recall por clase, tasa de falsas alarmas (FPR), recall de detección,
  retardo de detección por corrida y latencia de análisis por ventana.

Uso:  python src/metricas_preliminares.py
"""
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, recall_score, accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from features import NOMBRES, caracteristicas, ventanear
from planta import CLASES

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parents[1]
SEMILLA = 42
NOMBRE_CORTO = {"normal": "Normal", "fuga_termica": "Fuga", "sensor_degradado": "Sensor", "ataque_fdi": "FDI"}
COLORES = {"normal": "#4c72b0", "fuga_termica": "#dd8452", "sensor_degradado": "#55a868", "ataque_fdi": "#c44e52"}


def dividir_por_corrida(v: pd.DataFrame, frac_test=0.3):
    rng = np.random.default_rng(SEMILLA)
    test_ids = []
    for c in CLASES:
        ids = v.loc[v.escenario == c, "id_simulacion"].unique()
        test_ids += list(rng.choice(ids, int(round(frac_test * len(ids))), replace=False))
    es_test = v.id_simulacion.isin(test_ids)
    return v[~es_test].copy(), v[es_test].copy()


def metricas_binarias(etiquetas, pred_anomalo):
    real = np.asarray(etiquetas) != "normal"
    pred = np.asarray(pred_anomalo, dtype=bool)
    tn = np.sum(~real & ~pred); fp = np.sum(~real & pred)
    tp = np.sum(real & pred); fn = np.sum(real & ~pred)
    return {"FPR": fp / (fp + tn), "recall_deteccion": tp / (tp + fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "F1_binario": 2 * tp / (2 * tp + fp + fn)}


def retardos(v_test: pd.DataFrame, pred_anomalo: np.ndarray, inicios: dict):
    """Retardo [s] entre el inicio de la anomalía y la primera ventana marcada como anómala
    que termina después del inicio. Se reporta mediana y % de corridas detectadas."""
    v = v_test.assign(pred=pred_anomalo)
    lista, detectadas, total = [], 0, 0
    for id_sim, d in v[v.escenario != "normal"].groupby("id_simulacion"):
        total += 1
        t0 = inicios[id_sim]
        d = d[d.t_fin_s > t0].sort_values("t_fin_s")
        hit = d[d.pred]
        if len(hit):
            detectadas += 1
            lista.append(hit.t_fin_s.iloc[0] - t0)
    return {"retardo_mediana_s": float(np.median(lista)) if lista else None,
            "retardo_p90_s": float(np.percentile(lista, 90)) if lista else None,
            "corridas_detectadas_%": 100 * detectadas / total}


def main():
    import umap  # import tardío: tarda en cargar

    df = pd.read_csv(RAIZ / "data" / "dataset.csv")
    meta = json.load(open(RAIZ / "data" / "corridas.json"))["corridas"]
    inicios = {m["id_simulacion"]: m["inicio_anomalia_s"] for m in meta}

    v = ventanear(df, inicios)
    tr_all, te_all = dividir_por_corrida(v)
    tr = tr_all[tr_all.etiqueta.notna()]
    te = te_all[te_all.etiqueta.notna()]
    print(f"Ventanas: entrenamiento {len(tr)}, prueba {len(te)} (transiciones excluidas: {v.etiqueta.isna().sum()})")

    esc = StandardScaler().fit(tr[NOMBRES])
    Xtr, Xte, Xte_all = esc.transform(tr[NOMBRES]), esc.transform(te[NOMBRES]), esc.transform(te_all[NOMBRES])
    Xtr_norm = Xtr[tr.etiqueta.values == "normal"]

    res = {"ventanas_entrenamiento": len(tr), "ventanas_prueba": len(te),
           "corridas_prueba": int(te_all.id_simulacion.nunique())}

    # ---------- UMAP + kNN ----------
    reductor = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEMILLA)
    Ztr = reductor.fit_transform(Xtr)
    knn = KNeighborsClassifier(n_neighbors=7).fit(Ztr, tr.etiqueta)
    Zte = reductor.transform(Xte)
    pred = knn.predict(Zte)
    pred_all = knn.predict(reductor.transform(Xte_all))
    res["UMAP_kNN"] = {
        "accuracy": accuracy_score(te.etiqueta, pred),
        "F1_macro": f1_score(te.etiqueta, pred, average="macro"),
        "recall_por_clase": dict(zip(CLASES, recall_score(te.etiqueta, pred, labels=CLASES, average=None))),
        **metricas_binarias(te.etiqueta, pred != "normal"),
        **retardos(te_all, pred_all != "normal", inicios),
    }
    cm = confusion_matrix(te.etiqueta, pred, labels=CLASES)

    # ---------- Isolation Forest ----------
    iso = IsolationForest(n_estimators=200, random_state=SEMILLA).fit(Xtr_norm)
    umbral = np.percentile(-iso.score_samples(Xtr_norm), 95)
    res["IsolationForest"] = {
        **metricas_binarias(te.etiqueta, -iso.score_samples(Xte) > umbral),
        **retardos(te_all, -iso.score_samples(Xte_all) > umbral, inicios),
    }

    # ---------- Autoencoder (MLP 11-8-3-8-11) ----------
    ae = MLPRegressor(hidden_layer_sizes=(8, 3, 8), activation="tanh", max_iter=2000,
                      random_state=SEMILLA).fit(Xtr_norm, Xtr_norm)
    err = lambda X: np.mean((ae.predict(X) - X) ** 2, axis=1)
    umbral_ae = np.percentile(err(Xtr_norm), 95)
    res["Autoencoder"] = {
        **metricas_binarias(te.etiqueta, err(Xte) > umbral_ae),
        **retardos(te_all, err(Xte_all) > umbral_ae, inicios),
    }

    # ---------- Latencia de análisis por ventana (features + UMAP + kNN) ----------
    d0 = df[df.id_simulacion == te_all.id_simulacion.iloc[0]]
    y, u = d0.temperatura_medida_C.to_numpy()[:30], d0.calefactor.to_numpy()[:30]
    tiempos = []
    for _ in range(30):
        t = time.perf_counter()
        x = esc.transform(caracteristicas(y, u).reshape(1, -1))
        knn.predict(reductor.transform(x))
        tiempos.append(1000 * (time.perf_counter() - t))
    res["latencia_analisis_ms"] = {"mediana": float(np.median(tiempos[5:])), "max": float(np.max(tiempos[5:]))}

    (RAIZ / "resultados").mkdir(exist_ok=True)
    json.dump(res, open(RAIZ / "resultados" / "metricas_preliminares.json", "w"), indent=2, default=float)

    # ---------- Figura: espacio UMAP + matriz de confusión ----------
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    for c in CLASES:
        m = tr.etiqueta.values == c
        axs[0].scatter(Ztr[m, 0], Ztr[m, 1], s=4, alpha=0.35, color=COLORES[c])
        m = te.etiqueta.values == c
        axs[0].scatter(Zte[m, 0], Zte[m, 1], s=12, marker="x", color=COLORES[c], label=NOMBRE_CORTO[c])
    axs[0].set_title("Espacio UMAP 2D (puntos: entrenamiento, x: prueba)", fontsize=9, loc="left")
    axs[0].set_xticks([]); axs[0].set_yticks([])
    axs[0].legend(fontsize=8, markerscale=1.5)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    axs[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            axs[1].text(j, i, f"{cm[i, j]}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.6 else "black", fontsize=9)
    ticks = [NOMBRE_CORTO[c] for c in CLASES]
    axs[1].set_xticks(range(4), ticks, fontsize=8); axs[1].set_yticks(range(4), ticks, fontsize=8)
    axs[1].set_xlabel("Predicha"); axs[1].set_ylabel("Real")
    axs[1].set_title(f"UMAP + kNN, prueba (F1-macro = {res['UMAP_kNN']['F1_macro']:.2f})", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(RAIZ / "figs" / "fig_metricas_preliminares.png", dpi=200)

    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
