"""
Plan de pruebas (Entrega 1). Cada test corresponde a un caso de la tabla del informe.

Ejecutar:  python -m pytest -v tests/
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from planta import (CLASES, Anomalia, ParametrosPlanta, lazo_abierto,  # noqa: E402
                    simular, solucion_analitica_escalon)
from features import caracteristicas  # noqa: E402
from generar_dataset import generar  # noqa: E402

P = ParametrosPlanta()


def test_P1_lazo_abierto_vs_analitica():
    """P1: con el calefactor siempre encendido y sin ruido, la simulación coincide con la
    solución analítica T[k] = T_max + (T0 - T_max)(1 - alpha)^k."""
    n = 300
    sim = lazo_abierto(P, np.ones(n), T0=P.T_amb)
    ana = solucion_analitica_escalon(P, n, T0=P.T_amb)
    assert np.max(np.abs(sim - ana)) < 1e-9
    assert abs(sim[-1] - P.T_max) < 0.01          # llega al régimen de 42 °C
    k63 = np.argmax(sim >= P.T_amb + 0.632 * (P.T_max - P.T_amb))
    assert abs(k63 * P.Ts - P.tau) <= P.Ts         # constante de tiempo ≈ 49 s


def test_P2_lazo_cerrado_normal_en_banda():
    """P2: en operación normal (30 min), después del arranque, al menos 99 % de las muestras
    de temperatura real están en 31 ± 1 °C (requisito de precisión del informe)."""
    r = simular(P, 900, rng=np.random.default_rng(1))
    T = r["temperatura_real_C"][30:]
    assert np.mean(np.abs(T - P.consigna) <= 1.0) >= 0.99
    assert 0.3 < r["calefactor"][30:].mean() < 0.6


def test_P3_fuga_termica():
    """P3: la fuga térmica no altera nada antes de k0; después la temperatura supera 33 °C
    aunque el controlador apague el calefactor."""
    k0 = 200
    r = simular(P, 600, Anomalia("fuga_termica", k0, gamma=0.004), rng=np.random.default_rng(2))
    T, u = r["temperatura_real_C"], r["calefactor"]
    assert np.all(np.abs(T[30:k0] - P.consigna) < 1.5)
    assert T[-1] > 33.0
    assert u[-100:].sum() == 0


def test_P4_sensor_degradado():
    """P4: el sensor degradado aumenta el ruido de medición (>3x) y produce deriva:
    la temperatura real se aleja de la consigna aunque la medida siga cerca de 31 °C."""
    k0 = 200
    a = Anomalia("sensor_degradado", k0, drift=0.006, sigma_final=0.4)
    r = simular(P, 600, a, rng=np.random.default_rng(3))
    ruido = r["temperatura_sensor_C"] - r["temperatura_real_C"]
    assert ruido[-150:].std() > 3 * ruido[50:k0].std()
    assert abs(r["temperatura_real_C"][-100:].mean() - P.consigna) > 1.0
    assert abs(r["temperatura_medida_C"][-100:].mean() - P.consigna) < 0.5


def test_P5_ataque_fdi():
    """P5: el canal entrega y_a = y + d exactamente, sin cambiar el ruido del sensor
    (lo distingue del sensor degradado), y la temperatura real se desplaza ~ -d."""
    k0, d = 200, 3.0
    r = simular(P, 600, Anomalia("ataque_fdi", k0, sesgo=d), rng=np.random.default_rng(4))
    inyectado = r["temperatura_medida_C"] - r["temperatura_sensor_C"]
    assert np.allclose(inyectado[:k0], 0.0) and np.allclose(inyectado[k0:], d)
    ruido = r["temperatura_sensor_C"] - r["temperatura_real_C"]
    assert abs(ruido[k0:].std() - P.sigma_v) < 0.02
    assert abs((P.consigna - r["temperatura_real_C"][-100:].mean()) - d) < 0.5


def test_P6_integridad_dataset():
    """P6: el dataset tiene las columnas acordadas, 4 clases balanceadas, sin valores
    faltantes, período de muestreo de 2 s y es reproducible con la misma semilla."""
    df1, _ = generar(corridas_por_clase=3, n=200, semilla=7)
    df2, _ = generar(corridas_por_clase=3, n=200, semilla=7)
    cols = {"tiempo_s", "temperatura_real_C", "temperatura_medida_C", "calefactor",
            "temperatura_ambiente_C", "escenario", "id_simulacion", "anomalia_activa"}
    assert cols <= set(df1.columns)
    assert not df1.isna().any().any()
    conteo = df1.groupby("escenario").id_simulacion.nunique()
    assert set(conteo.index) == set(CLASES) and conteo.nunique() == 1
    assert np.allclose(df1.groupby("id_simulacion").tiempo_s.diff().dropna(), P.Ts)
    pd.testing.assert_frame_equal(df1, df2)


def test_P7_latencia_extraccion():
    """P7: extraer las características de una ventana de 60 s toma < 500 ms
    (requisito de latencia por análisis; la latencia total con UMAP se mide en metricas_preliminares.py)."""
    r = simular(P, 30, rng=np.random.default_rng(5))
    t = time.perf_counter()
    for _ in range(100):
        caracteristicas(r["temperatura_medida_C"], r["calefactor"])
    ms = 1000 * (time.perf_counter() - t) / 100
    assert ms < 500


def test_P8_diagnosticador_dashboard():
    """P8: el diagnosticador que usa el dashboard entrega una clase válida, probabilidades que
    suman 1, la coordenada 2D de la ventana y responde en < 500 ms; además se puede guardar y cargar."""
    import tempfile
    from diagnosticador import Diagnosticador
    df, meta = generar(corridas_por_clase=4, n=300, semilla=11)
    inicios = {m["id_simulacion"]: m["inicio_anomalia_s"] for m in meta}
    diag = Diagnosticador.entrenar(df, inicios)
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / "m.joblib"
        diag.guardar(ruta)
        diag = Diagnosticador.cargar(ruta)
    r = simular(P, 30, rng=np.random.default_rng(6))
    diag.diagnosticar(r["temperatura_medida_C"], r["calefactor"])  # primera llamada (compilación)
    res = diag.diagnosticar(r["temperatura_medida_C"], r["calefactor"])
    assert res["clase"] in CLASES
    assert abs(sum(res["probabilidades"].values()) - 1) < 1e-9
    assert len(res["coord_2d"]) == 2
    assert res["latencia_ms"] < 500
