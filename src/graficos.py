"""
Figuras del hito: clase normal vs. clases anómalas (temperatura real, medida y calefactor).

Uso:  python src/graficos.py   (requiere data/dataset.csv y data/corridas.json)
"""
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
COLOR_REAL, COLOR_MEDIDA, COLOR_ON = "#1f4e79", "#e07b00", "#9aa5b1"
TITULOS = {"normal": "Normal", "fuga_termica": "Fuga térmica",
           "sensor_degradado": "Sensor degradado", "ataque_fdi": "Ataque FDI"}


def _panel(ax, d, inicio, titulo):
    t = d["tiempo_s"] / 60
    ax.fill_between(t, 20, 20 + 1.2 * d["calefactor"], step="post", color=COLOR_ON, alpha=0.6,
                    label="Calefactor encendido", linewidth=0)
    ax.plot(t, d["temperatura_medida_C"], color=COLOR_MEDIDA, lw=0.9, label="T medida (controlador)")
    ax.plot(t, d["temperatura_real_C"], color=COLOR_REAL, lw=1.2, label="T real")
    ax.axhline(31, color="k", ls=":", lw=0.8)
    if inicio is not None:
        ax.axvline(inicio / 60, color="#c00000", ls="--", lw=1)
        ax.text(inicio / 60, 0.97, " inicio anomalía", color="#c00000", fontsize=8,
                transform=ax.get_xaxis_transform(), va="top")
    ax.set_title(titulo, fontsize=10, loc="left")
    ax.set_ylabel("Temperatura [°C]")
    ax.grid(alpha=0.25)


def main():
    df = pd.read_csv(RAIZ / "data" / "dataset.csv")
    meta = {m["id_simulacion"]: m for m in json.load(open(RAIZ / "data" / "corridas.json"))["corridas"]}
    hoy = date.today().strftime("%d-%m-%Y")
    (RAIZ / "figs").mkdir(exist_ok=True)

    # Primer corrida de cada clase (reproducible con la semilla)
    ejemplo = {c: df[df.escenario == c].id_simulacion.min() for c in TITULOS}

    # Figura 1 (hito): normal vs. fuga térmica
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, c in zip(axs, ["normal", "fuga_termica"]):
        i = ejemplo[c]
        _panel(ax, df[df.id_simulacion == i], meta[i]["inicio_anomalia_s"], f"{TITULOS[c]} (corrida {i})")
    axs[1].set_ylabel("")
    for ax in axs:
        ax.set_xlabel("Tiempo [min]")
    axs[0].legend(fontsize=7, loc="upper right", ncol=3)
    fig.suptitle(f"Hito 1: clase normal y clase anómala — generado el {hoy}", fontsize=10)
    fig.tight_layout()
    fig.savefig(RAIZ / "figs" / "fig_hito_normal_vs_fuga.png", dpi=200)

    # Figura 2: las 4 clases
    fig, axs = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True)
    for ax, c in zip(axs.flat, TITULOS):
        i = ejemplo[c]
        _panel(ax, df[df.id_simulacion == i], meta[i]["inicio_anomalia_s"], f"{TITULOS[c]} (corrida {i})")
        ax.set_ylim(19.5, max(36, df[df.id_simulacion == i].temperatura_real_C.max() + 1) if c == "fuga_termica" else 36)
    for ax in axs[1]:
        ax.set_xlabel("Tiempo [min]")
    axs[0, 0].legend(fontsize=7, loc="upper right", ncol=3)
    fig.suptitle(f"Las cuatro clases simuladas — generado el {hoy}", fontsize=10)
    fig.tight_layout()
    fig.savefig(RAIZ / "figs" / "fig_cuatro_clases.png", dpi=200)
    print("Figuras guardadas en figs/")


if __name__ == "__main__":
    main()
