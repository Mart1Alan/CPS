"""
Ejemplo de uso del diagnosticador en "tiempo real" (para integrar en el dashboard).

Simula una corrida nueva muestra a muestra (Ts = 2 s) y, cada 30 s, diagnostica la
última ventana de 60 s. Con --rapido no espera entre muestras.

Uso:  python src/demo_tiempo_real.py --clase ataque_fdi --rapido
"""
import argparse
import time
from collections import deque

import numpy as np

from diagnosticador import Diagnosticador
from features import CALENTAMIENTO, PASO, VENTANA
from planta import CLASES, ParametrosPlanta, anomalia_aleatoria, simular

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clase", choices=CLASES, default="fuga_termica")
    ap.add_argument("--semilla", type=int, default=123)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()

    p, n = ParametrosPlanta(), 600
    rng = np.random.default_rng(args.semilla)
    a = anomalia_aleatoria(args.clase, n, rng)
    r = simular(p, n, a, rng)  # en el dashboard esto llega muestra a muestra
    diag = Diagnosticador.cargar()

    buf_y, buf_u = deque(maxlen=VENTANA), deque(maxlen=VENTANA)
    if args.clase != "normal":
        print(f"[simulación] anomalía '{args.clase}' comienza en t = {a.k0 * p.Ts:.0f} s")
    for k in range(n):
        buf_y.append(r["temperatura_medida_C"][k])
        buf_u.append(r["calefactor"][k])
        if k + 1 >= CALENTAMIENTO + VENTANA and (k + 1 - CALENTAMIENTO - VENTANA) % PASO == 0:
            res = diag.diagnosticar(buf_y, buf_u)
            t = (k + 1) * p.Ts
            marca = "!!" if res["alerta"] else "  "
            print(f"{marca} t = {t:5.0f} s | {res['clase']:<16} | p = {max(res['probabilidades'].values()):.2f}"
                  f" | {res['latencia_ms']:.1f} ms | {res['mensaje']}")
        if not args.rapido:
            time.sleep(p.Ts)
