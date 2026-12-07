"""
Evaluación final (presentación): UMAP + kNN vs. PCA + kNN (línea base), más Isolation Forest
y Autoencoder como detectores binarios.

Condiciones idénticas para todos los métodos:
- mismas ventanas (60 s, paso 30 s) y mismas 11 características;
- mismo escalado; UMAP y PCA a 2 dimensiones; el mismo kNN (k = 7) sobre cada espacio;
- 5 repeticiones, cada una con una división 70/30 POR CORRIDA distinta (semillas 0-4).

Además:
- desempeño por clase y por severidad (terciles del parámetro de severidad de cada corrida);
- conjunto extra de SEVERIDAD BAJA (fuera del rango de entrenamiento), 20 corridas por clase;
- confusión fuga temprana vs. FDI según el tiempo desde el inicio y el signo del sesgo.

Uso:  python src/evaluacion_final.py        (~5 min)
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from features import NOMBRES, caracteristicas, ventanear
from planta import CLASES, Anomalia, ParametrosPlanta, simular

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parents[1]
REPETICIONES = [0, 1, 2, 3, 4]
SEMILLA_MODELOS = 42
NIVELES = ["baja", "media", "alta"]
METAS = {"F1_macro": 0.90, "FPR": 0.05, "recall_deteccion": 0.95, "retardo_mediana_s": 90, "latencia_ms": 500}


# ---------------------------------------------------------------- datos
def cargar_principal():
    df = pd.read_csv(RAIZ / "data" / "dataset.csv")
    meta = pd.DataFrame(json.load(open(RAIZ / "data" / "corridas.json"))["corridas"])
    return df, meta


def severidad(meta: pd.DataFrame) -> pd.Series:
    """Magnitud de severidad de cada corrida (según su clase)."""
    s = pd.Series(np.nan, index=meta.index)
    s[meta.escenario == "fuga_termica"] = meta.gamma
    s[meta.escenario == "sensor_degradado"] = meta.drift.abs()
    s[meta.escenario == "ataque_fdi"] = meta.sesgo.abs()
    return s


def niveles_severidad(meta: pd.DataFrame) -> dict:
    """Terciles de severidad dentro de cada clase -> {id_simulacion: 'baja'|'media'|'alta'}."""
    meta = meta.assign(sev=severidad(meta))
    out = {}
    for c in CLASES[1:]:
        m = meta[meta.escenario == c]
        niv = pd.qcut(m.sev, 3, labels=NIVELES)
        out.update(dict(zip(m.id_simulacion, niv.astype(str))))
    return out


def generar_baja_severidad(corridas=20, n=600, semilla=777):
    """Conjunto extra con severidades MENORES que las del dataset de entrenamiento."""
    p, rng = ParametrosPlanta(), np.random.default_rng(semilla)
    tablas, meta, i = [], [], 10_000
    for c in CLASES:
        for _ in range(corridas):
            k0 = int(rng.integers(int(0.3 * n), int(0.5 * n)))
            if c == "normal":
                a = Anomalia()
            elif c == "fuga_termica":
                a = Anomalia(c, k0, gamma=rng.uniform(0.0008, 0.002))
            elif c == "sensor_degradado":
                a = Anomalia(c, k0, drift=rng.choice([-1, 1]) * rng.uniform(0.001, 0.003),
                             sigma_final=rng.uniform(0.10, 0.25))
            else:
                a = Anomalia(c, k0, sesgo=rng.choice([-1, 1]) * rng.uniform(0.5, 1.5),
                             forma_fdi=str(rng.choice(["escalon", "rampa"])))
            d = pd.DataFrame(simular(p, n, a, rng)).drop(columns=["temperatura_sensor_C"])
            d["escenario"], d["id_simulacion"] = c, i
            tablas.append(d)
            meta.append({"id_simulacion": i, "escenario": c,
                         "inicio_anomalia_s": None if c == "normal" else a.k0 * p.Ts,
                         "gamma": a.gamma, "drift": a.drift, "sesgo": a.sesgo})
            i += 1
    return pd.concat(tablas, ignore_index=True), pd.DataFrame(meta)


def _inicios(meta):
    return {int(i): (None if pd.isna(t) else float(t)) for i, t in zip(meta.id_simulacion, meta.inicio_anomalia_s)}


def division(meta: pd.DataFrame, semilla: int, frac_test=0.3) -> set:
    rng = np.random.default_rng(semilla)
    test = []
    for c in CLASES:
        ids = meta.loc[meta.escenario == c, "id_simulacion"].to_numpy()
        test += list(rng.choice(ids, int(round(frac_test * len(ids))), replace=False))
    return set(test)


# ---------------------------------------------------------------- métricas
def binarias(etq, pred_anom):
    real = np.asarray(etq) != "normal"
    pred = np.asarray(pred_anom, bool)
    tn, fp = np.sum(~real & ~pred), np.sum(~real & pred)
    tp, fn = np.sum(real & pred), np.sum(real & ~pred)
    return {"FPR": fp / max(fp + tn, 1), "recall_deteccion": tp / max(tp + fn, 1),
            "F1_binario": 2 * tp / max(2 * tp + fp + fn, 1)}


def retardos(v_all: pd.DataFrame, pred_anom: np.ndarray, inicios: dict):
    v = v_all.assign(pred=np.asarray(pred_anom, bool))
    lista, det, tot = [], 0, 0
    for i, d in v[v.escenario != "normal"].groupby("id_simulacion"):
        tot += 1
        d = d[d.t_fin_s > inicios[i]].sort_values("t_fin_s")
        hit = d[d.pred]
        if len(hit):
            det += 1
            lista.append(hit.t_fin_s.iloc[0] - inicios[i])
    return {"retardo_mediana_s": float(np.median(lista)) if lista else np.nan,
            "corridas_detectadas": det / tot}


def latencia_ms(esc, red, knn, y, u, reps=60):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        knn.predict(red.transform(esc.transform(caracteristicas(y, u).reshape(1, -1))))
        ts.append(1000 * (time.perf_counter() - t))
    return float(np.median(ts[10:]))


# ---------------------------------------------------------------- evaluación
def evaluar():
    import umap

    df, meta = cargar_principal()
    inicios = _inicios(meta)
    nivel = niveles_severidad(meta)
    v = ventanear(df, inicios)
    v["nivel"] = v.id_simulacion.map(nivel).fillna("—")
    v["t_desde_inicio_s"] = [np.nan if inicios[i] is None else (s * 2.0 - inicios[i])
                             for i, s in zip(v.id_simulacion, v.k_ini)]
    v = v.merge(meta[["id_simulacion", "sesgo"]], on="id_simulacion")

    df_b, meta_b = generar_baja_severidad()
    inicios_b = _inicios(meta_b)
    vb_all = ventanear(df_b, inicios_b)
    vb = vb_all[vb_all.etiqueta.notna()]

    filas, ventanas_pred, extra = [], [], {}
    for rep in REPETICIONES:
        test_ids = division(meta, rep)
        tr = v[~v.id_simulacion.isin(test_ids) & v.etiqueta.notna()]
        te_all = v[v.id_simulacion.isin(test_ids)]
        te = te_all[te_all.etiqueta.notna()]

        esc = StandardScaler().fit(tr[NOMBRES].values)
        Xtr, Xte = esc.transform(tr[NOMBRES].values), esc.transform(te[NOMBRES].values)
        Xall, Xb, Xb_all = (esc.transform(d[NOMBRES].values) for d in (te_all, vb, vb_all))
        Xn = Xtr[tr.etiqueta.values == "normal"]

        reductores = {
            "UMAP + kNN": umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEMILLA_MODELOS),
            "PCA + kNN": PCA(n_components=2, random_state=SEMILLA_MODELOS),
        }
        for nombre, red in reductores.items():
            Ztr = red.fit_transform(Xtr)
            knn = KNeighborsClassifier(n_neighbors=7).fit(Ztr, tr.etiqueta)
            pred = knn.predict(red.transform(Xte))
            pred_all = knn.predict(red.transform(Xall))
            pred_b = knn.predict(red.transform(Xb))
            pred_b_all = knn.predict(red.transform(Xb_all))
            y0 = df[df.id_simulacion == te_all.id_simulacion.iloc[0]]
            fila = {"rep": rep, "metodo": nombre,
                    "F1_macro": f1_score(te.etiqueta, pred, average="macro"),
                    **binarias(te.etiqueta, pred != "normal"),
                    **retardos(te_all, pred_all != "normal", inicios),
                    "latencia_ms": latencia_ms(esc, red, knn, y0.temperatura_medida_C.values[:30], y0.calefactor.values[:30]),
                    "F1_macro_baja_sev": f1_score(vb.etiqueta, pred_b, average="macro"),
                    **{f"{k}_baja_sev": val for k, val in binarias(vb.etiqueta, pred_b != "normal").items()},
                    "retardo_mediana_s_baja_sev": retardos(vb_all, pred_b_all != "normal", inicios_b)["retardo_mediana_s"]}
            for c, r in zip(CLASES, recall_score(te.etiqueta, pred, labels=CLASES, average=None, zero_division=0)):
                fila[f"recall_{c}"] = r
            for c, r in zip(CLASES, recall_score(vb.etiqueta, pred_b, labels=CLASES, average=None, zero_division=0)):
                fila[f"recall_{c}_baja_sev"] = r
            filas.append(fila)
            ventanas_pred.append(te.assign(rep=rep, metodo=nombre, pred=pred))
            ventanas_pred.append(vb.assign(rep=rep, metodo=nombre, pred=pred_b, nivel="muy baja (extra)",
                                           t_desde_inicio_s=np.nan, sesgo=np.nan))
            if rep == 0:
                extra[nombre] = {"Ztr": Ztr, "etq_tr": tr.etiqueta.values,
                                 "Zte": red.transform(Xte), "etq_te": te.etiqueta.values,
                                 "cm": confusion_matrix(te.etiqueta, pred, labels=CLASES)}

        # detectores binarios (entrenados solo con normales; umbral = percentil 95)
        iso = IsolationForest(n_estimators=200, random_state=SEMILLA_MODELOS).fit(Xn)
        ae = MLPRegressor(hidden_layer_sizes=(8, 3, 8), activation="tanh", max_iter=2000,
                          random_state=SEMILLA_MODELOS).fit(Xn, Xn)
        puntajes = {"Isolation Forest": lambda X: -iso.score_samples(X),
                    "Autoencoder": lambda X: np.mean((ae.predict(X) - X) ** 2, axis=1)}
        for nombre, f in puntajes.items():
            u = np.percentile(f(Xn), 95)
            filas.append({"rep": rep, "metodo": nombre, "F1_macro": np.nan,
                          **binarias(te.etiqueta, f(Xte) > u),
                          **retardos(te_all, f(Xall) > u, inicios),
                          "latencia_ms": np.nan,
                          **{f"{k}_baja_sev": val for k, val in binarias(vb.etiqueta, f(Xb) > u).items()},
                          "retardo_mediana_s_baja_sev": retardos(vb_all, f(Xb_all) > u, inicios_b)["retardo_mediana_s"]})
        print(f"repetición {rep} lista")

    return pd.DataFrame(filas), pd.concat(ventanas_pred, ignore_index=True), extra


# ---------------------------------------------------------------- resumen y salidas
def resumen(res: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in res.columns if c not in ("rep", "metodo")]
    g = res.groupby("metodo", sort=False)[cols]
    return pd.concat({"media": g.mean(), "de": g.std()}, axis=1)


def tabla_meta_vs_medido(s: pd.DataFrame) -> pd.DataFrame:
    def fmt(m, kpi, pct=False, dec=2):
        mu, de = s.loc[m, ("media", kpi)], s.loc[m, ("de", kpi)]
        if np.isnan(mu):
            return "—", None
        return (f"{100*mu:.1f} ± {100*de:.1f} %" if pct else f"{mu:.{dec}f} ± {de:.{dec}f}"), mu

    filas = []
    defs = [
        ("F1-macro (4 clases)", "F1_macro", "≥ 0,90", False, 2, lambda x: x >= METAS["F1_macro"]),
        ("Tasa de falsas alarmas", "FPR", "≤ 5 %", True, 1, lambda x: x <= METAS["FPR"]),
        ("Recall de detección", "recall_deteccion", "≥ 95 %", True, 1, lambda x: x >= METAS["recall_deteccion"]),
        ("Retardo de detección (mediana) [s]", "retardo_mediana_s", "≤ 90 s", False, 0, lambda x: x <= METAS["retardo_mediana_s"]),
        ("Latencia por ventana [ms]", "latencia_ms", "≤ 500 ms", False, 1, lambda x: x <= METAS["latencia_ms"]),
    ]
    metodo_med = {
        "F1_macro": "Ventanas de prueba, división 70/30 por corrida",
        "FPR": "FP/(FP+TN) en ventanas normales de prueba",
        "recall_deteccion": "TP/(TP+FN) en ventanas anómalas de prueba",
        "retardo_mediana_s": "t_alerta − t_inicio por corrida anómala de prueba",
        "latencia_ms": "Características + reducción + kNN de 1 ventana; mediana de 50 ejecuciones",
    }
    for nombre, kpi, meta_txt, pct, dec, ok in defs:
        for m in s.index:
            txt, mu = fmt(m, kpi, pct, dec)
            if mu is None:
                continue
            filas.append({"KPI": nombre, "Meta": meta_txt, "Método": m, "Medido (media ± DE)": txt,
                          "¿Cumple?": "Sí" if ok(mu) else "No",
                          "Método de medición": metodo_med[kpi],
                          "Repeticiones": (f"50 ejecuciones × {len(REPETICIONES)} modelos" if kpi == "latencia_ms"
                                           else f"{len(REPETICIONES)} divisiones × 48 corridas de prueba")})
    return pd.DataFrame(filas)


def por_severidad(vp: pd.DataFrame) -> pd.DataFrame:
    a = vp[vp.etiqueta != "normal"].assign(acierto=lambda d: d.pred == d.etiqueta)
    return (a.groupby(["metodo", "etiqueta", "nivel"]).acierto.mean().unstack("nivel")
            [NIVELES + ["muy baja (extra)"]])


def fuga_vs_fdi(vp: pd.DataFrame) -> dict:
    principal = vp[vp.nivel != "muy baja (extra)"]
    bins = [0, 60, 120, 180, 300, 1e9]
    lab = ["0–1 min", "1–2 min", "2–3 min", "3–5 min", "> 5 min"]
    out = {}
    for m in principal.metodo.unique():
        f = principal[(principal.metodo == m) & (principal.etiqueta == "fuga_termica")].copy()
        f["tramo"] = pd.cut(f.t_desde_inicio_s, bins, labels=lab, right=False)
        tab = f.groupby("tramo", observed=False).pred.value_counts(normalize=True).unstack(fill_value=0)
        d = principal[(principal.metodo == m) & (principal.etiqueta == "ataque_fdi")]
        signo = np.where(d.sesgo > 0, "sesgo +", "sesgo −")
        fdi = d.assign(signo=signo).groupby("signo").pred.value_counts(normalize=True).unstack(fill_value=0)
        out[m] = {"fuga_por_tiempo": tab, "fdi_por_signo": fdi}
    return out


def figuras(extra, sev, conf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"normal": "#4c72b0", "fuga_termica": "#dd8452", "sensor_degradado": "#55a868", "ataque_fdi": "#c44e52"}
    NOM = {"normal": "Normal", "fuga_termica": "Fuga térmica", "sensor_degradado": "Sensor degradado", "ataque_fdi": "Ataque FDI"}
    (RAIZ / "figs").mkdir(exist_ok=True)

    # 1) espacio reducido UMAP vs PCA
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, m in zip(axs, ["UMAP + kNN", "PCA + kNN"]):
        e = extra[m]
        for c in CLASES:
            k = e["etq_tr"] == c
            ax.scatter(e["Ztr"][k, 0], e["Ztr"][k, 1], s=3, alpha=0.3, color=COL[c])
            k = e["etq_te"] == c
            ax.scatter(e["Zte"][k, 0], e["Zte"][k, 1], s=10, marker="x", color=COL[c], label=NOM[c])
        ax.set_title(m.split(" +")[0] + " (2D): puntos = entrenamiento, x = prueba", fontsize=10, loc="left")
        ax.set_xlabel("Componente 1"); ax.set_ylabel("Componente 2")
        ax.grid(alpha=0.2)
    axs[0].legend(fontsize=8, markerscale=1.5, loc="best")
    fig.tight_layout(); fig.savefig(RAIZ / "figs" / "fig_umap_vs_pca.png", dpi=200); plt.close(fig)

    # 2) matrices de confusión
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.9))
    tick = ["Normal", "Fuga", "Sensor", "FDI"]
    for ax, m in zip(axs, ["UMAP + kNN", "PCA + kNN"]):
        cm = extra[m]["cm"]; cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{100*cmn[i,j]:.0f}%", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.6 else "black", fontsize=9)
        ax.set_xticks(range(4), tick); ax.set_yticks(range(4), tick)
        ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real")
        ax.set_title(f"{m} (repetición 0)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(RAIZ / "figs" / "fig_confusion_umap_pca.png", dpi=200); plt.close(fig)

    # 3) recall por severidad
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    niveles = NIVELES + ["muy baja (extra)"]
    x = np.arange(len(niveles)); w = 0.38
    for ax, c in zip(axs, CLASES[1:]):
        for i, (m, col) in enumerate([("UMAP + kNN", "#1f4e79"), ("PCA + kNN", "#9aa5b1")]):
            vals = 100 * sev.loc[(m, c)].values
            b = ax.bar(x + (i - 0.5) * w, vals, w, color=col, label=m)
            ax.bar_label(b, fmt="%.0f", fontsize=7, padding=1)
        ax.set_xticks(x, ["Baja", "Media", "Alta", "Muy baja\n(fuera de rango)"], fontsize=8)
        ax.set_title(NOM[c], fontsize=10, loc="left"); ax.set_ylim(0, 110); ax.grid(axis="y", alpha=0.2)
    axs[0].set_ylabel("Recall de la clase [%]"); axs[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Recall por clase y severidad (5 repeticiones)", fontsize=10)
    fig.tight_layout(); fig.savefig(RAIZ / "figs" / "fig_severidad.png", dpi=200); plt.close(fig)

    # 4) fuga temprana vs FDI
    t = conf["UMAP + kNN"]["fuga_por_tiempo"].reindex(columns=CLASES, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    izq = np.zeros(len(t))
    for c in ["fuga_termica", "ataque_fdi", "normal", "sensor_degradado"]:
        ax.barh(t.index.astype(str), 100 * t[c], left=izq, color=COL[c], label=f"predicha: {NOM[c]}")
        izq += 100 * t[c].values
    ax.invert_yaxis(); ax.set_xlabel("Ventanas de fuga térmica [%]"); ax.set_ylabel("Tiempo desde el inicio")
    ax.set_title("UMAP + kNN: fuga térmica según tiempo desde su inicio", fontsize=10, loc="left")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False)
    ax.set_xlim(0, 100)
    fig.tight_layout(); fig.savefig(RAIZ / "figs" / "fig_fuga_vs_fdi.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    res, vp, extra = evaluar()
    s = resumen(res)
    sev = por_severidad(vp)
    conf = fuga_vs_fdi(vp)
    tabla = tabla_meta_vs_medido(s)

    out = RAIZ / "resultados"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "evaluacion_por_repeticion.csv", index=False, float_format="%.4f")
    s.to_csv(out / "evaluacion_resumen.csv", float_format="%.4f")
    tabla.to_csv(out / "tabla_meta_vs_medido.csv", index=False, encoding="utf-8-sig")
    sev.to_csv(out / "recall_por_severidad.csv", float_format="%.3f")
    with open(out / "fuga_vs_fdi.txt", "w", encoding="utf-8") as f:
        for m, d in conf.items():
            f.write(f"== {m}: ventanas de FUGA según tiempo desde el inicio (fracción por clase predicha)\n")
            f.write(d["fuga_por_tiempo"].round(3).to_string() + "\n\n")
            f.write(f"== {m}: ventanas de FDI según signo del sesgo\n")
            f.write(d["fdi_por_signo"].round(3).to_string() + "\n\n")
    rows = []
    for m, e in extra.items():
        for conj, Z, etq in [("entrenamiento", e["Ztr"], e["etq_tr"]), ("prueba", e["Zte"], e["etq_te"])]:
            rows.append(pd.DataFrame({"metodo": m.split(" +")[0], "conjunto": conj, "x": Z[:, 0], "y": Z[:, 1], "clase": etq}))
    pd.concat(rows).to_csv(out / "espacio_reducido_rep0.csv", index=False, float_format="%.4f")
    figuras(extra, sev, conf)

    pd.set_option("display.width", 200)
    print(tabla.to_string(index=False))
    print("\nRecall por severidad:\n", sev.round(3))
    print(f"\nListo en {time.time() - t0:.0f} s")
