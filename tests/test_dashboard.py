"""Comportamiento del reloj, ventanas y controles del dashboard local."""
import json
import sys
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dashboard import Sesion, crear_servidor


class Reloj:
    ahora = 0.0

    def __call__(self):
        return self.ahora


class DiagnosticoPrueba:
    def __init__(self):
        self.ventanas = []

    def diagnosticar(self, y, u):
        self.ventanas.append((y.copy(), u.copy()))
        return {"clase": "normal", "alerta": False, "mensaje": "Operación normal",
                "probabilidades": {"normal": 1.0}, "latencia_ms": 1.0}


@pytest.fixture
def corrida():
    reloj, diag = Reloj(), DiagnosticoPrueba()
    return Sesion(diag, reloj), reloj, diag


def test_ventanas_y_sin_muestras_futuras(corrida):
    sesion, reloj, diag = corrida
    assert sesion.estado()["serie"]["tiempo_s"] == []
    sesion.accion("iniciar")
    reloj.ahora = 116
    assert sesion.estado()["muestras"] == 59
    assert diag.ventanas == []
    reloj.ahora = 118
    estado = sesion.estado()
    assert estado["muestras"] == 60
    assert len(diag.ventanas) == 1
    np.testing.assert_equal(diag.ventanas[0][0], sesion.datos["temperatura_medida_C"][30:60])
    reloj.ahora = 178
    assert sesion.estado()["muestras"] == 90
    assert len(diag.ventanas) == 3
    np.testing.assert_equal(diag.ventanas[1][0], sesion.datos["temperatura_medida_C"][45:75])
    np.testing.assert_equal(diag.ventanas[2][0], sesion.datos["temperatura_medida_C"][60:90])


def test_pausa_continuacion_y_reinicio(corrida):
    sesion, reloj, diag = corrida
    sesion.accion("iniciar")
    reloj.ahora = 10
    assert sesion.accion("pausar")["muestras"] == 6
    reloj.ahora = 100
    assert sesion.estado()["muestras"] == 6
    sesion.accion("iniciar")
    reloj.ahora = 102
    assert sesion.estado()["muestras"] == 7
    estado = sesion.accion("reiniciar", "fuga_termica", 30)
    assert estado["muestras"] == 0
    assert estado["diagnostico"] is None
    sesion.accion("iniciar")
    reloj.ahora = 105
    assert sesion.estado()["muestras"] == 46
    assert len(diag.ventanas) == 0


def test_fin_de_corrida(corrida):
    sesion, reloj, diag = corrida
    sesion.accion("reiniciar", "normal", 30)
    sesion.accion("iniciar")
    reloj.ahora = 1000
    estado = sesion.estado()
    assert estado["estado"] == "finalizada"
    assert estado["muestras"] == 600
    assert len(diag.ventanas) == 37
    assert sesion.accion("iniciar")["estado"] == "finalizada"


@pytest.mark.parametrize("accion,clase,velocidad", [
    ("borrar", "normal", 1), ("reiniciar", "desconocida", 1),
    ("reiniciar", "normal", 0), ("reiniciar", "normal", True),
])
def test_control_invalido_no_modifica_la_corrida(corrida, accion, clase, velocidad):
    sesion, _, _ = corrida
    with pytest.raises(ValueError):
        sesion.accion(accion, clase, velocidad)
    assert sesion.estado()["estado"] == "lista"


def test_http_y_origen(corrida):
    sesion, _, _ = corrida
    servidor = crear_servidor(sesion, 0)
    hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
    hilo.start()
    base = f"http://127.0.0.1:{servidor.server_port}"
    try:
        with urlopen(base) as r:
            assert b'<html lang="es">' in r.read()
        with urlopen(base + "/api/estado") as r:
            assert json.load(r)["muestras"] == 0
        datos = json.dumps({"accion": "iniciar"}).encode()
        with urlopen(Request(base + "/api/control", data=datos, headers={"Origin": base})) as r:
            assert json.load(r)["estado"] == "en_curso"
        with pytest.raises(HTTPError) as err:
            urlopen(Request(base + "/api/control", data=datos, headers={"Origin": "https://ejemplo.com"}))
        assert err.value.code == 403
        with pytest.raises(HTTPError) as err:
            urlopen(Request(base + "/api/control", data=b'[]'))
        assert err.value.code == 400
    finally:
        servidor.shutdown()
        servidor.server_close()
        hilo.join()


def test_api_umap_expone_el_fondo_sin_ejecutar_diagnosticos(corrida):
    import pandas as pd
    sesion, _, diag = corrida
    puntos = [{"x": 1.25, "y": -2.0, "clase": "normal"},
              {"x": 3.5, "y": 4.0, "clase": "ataque_fdi"}]
    diag.fondo_2d = lambda: pd.DataFrame(puntos)
    servidor = crear_servidor(sesion, 0)
    hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
    hilo.start()
    try:
        with urlopen(f"http://127.0.0.1:{servidor.server_port}/api/umap") as r:
            assert json.load(r) == {"puntos": puntos}
        del diag.fondo_2d
        with pytest.raises(HTTPError) as err:
            urlopen(f"http://127.0.0.1:{servidor.server_port}/api/umap")
        assert err.value.code == 503
        with urlopen(f"http://127.0.0.1:{servidor.server_port}/api/estado") as r:
            assert json.load(r)["estado"] == "lista"
        assert diag.ventanas == []
        assert sesion.estado()["muestras"] == 0
    finally:
        servidor.shutdown()
        servidor.server_close()
        hilo.join()


def test_reloj_continuo_independiente_de_las_muestras(corrida):
    sesion, reloj, _ = corrida
    sesion.accion("iniciar")
    reloj.ahora = 1.5
    estado = sesion.estado()
    assert estado["tiempo_simulado_s"] == 1.5
    assert estado["muestras"] == 1
    sesion.accion("pausar")
    reloj.ahora = 10
    assert sesion.estado()["tiempo_simulado_s"] == 1.5
    sesion.accion("iniciar")
    reloj.ahora = 10.5
    estado = sesion.estado()
    assert estado["tiempo_simulado_s"] == 2
    assert estado["muestras"] == 2
    assert sesion.accion("reiniciar", "normal", 30)["tiempo_simulado_s"] == 0
    sesion.accion("iniciar")
    reloj.ahora = 10.55
    estado = sesion.estado()
    assert estado["tiempo_simulado_s"] == pytest.approx(1.5)
    assert estado["muestras"] == 1


def test_reloj_cubre_el_ultimo_intervalo_de_muestreo(corrida):
    sesion, reloj, _ = corrida
    sesion.accion("iniciar")
    reloj.ahora = 1198
    estado = sesion.estado()
    assert estado["muestras"] == 600
    assert estado["estado"] == "en_curso"
    sesion.accion("pausar")
    reloj.ahora = 1300
    assert sesion.estado()["tiempo_simulado_s"] == 1198
    sesion.accion("iniciar")
    reloj.ahora = 1302
    estado = sesion.estado()
    assert estado["tiempo_simulado_s"] == estado["duracion_s"] == 1200
    assert estado["estado"] == "finalizada"


class DiagnosticoSecuencia:
    def __init__(self, clases):
        self.clases = iter(clases)

    def diagnosticar(self, y, u):
        clase = next(self.clases, "normal")
        return {"clase": clase, "alerta": clase != "normal", "mensaje": clase,
                "probabilidades": {clase: .8}, "latencia_ms": 1.0}


def test_historial_agrupa_cambia_y_cierra():
    reloj = Reloj()
    diag = DiagnosticoSecuencia(["ataque_fdi", "ataque_fdi", "fuga_termica", "normal"])
    sesion = Sesion(diag, reloj)
    sesion.accion("iniciar")
    reloj.ahora = 148
    estado = sesion.estado()
    assert len(estado["alertas"]) == 1
    assert estado["alertas"][0]["inicio_s"] == 118
    assert estado["alertas"][0]["fin_s"] is None
    reloj.ahora = 208
    eventos = sesion.estado()["alertas"]
    assert len(eventos) == 2
    assert eventos[0]["fin_s"] == 178
    assert eventos[0]["motivo_cierre"] == "cambio_diagnostico"
    assert eventos[0]["duracion_s"] == 60
    assert eventos[1]["fin_s"] == 208
    assert eventos[1]["motivo_cierre"] == "operacion_normal"
    assert eventos[1]["duracion_s"] == 30


def test_historial_pausa_y_conserva_eventos_al_reiniciar():
    reloj = Reloj()
    sesion = Sesion(DiagnosticoSecuencia(["fuga_termica"]), reloj)
    sesion.accion("reiniciar", "fuga_termica", 1)
    assert sesion.estado()["corrida_id"] == 1
    sesion.accion("iniciar")
    reloj.ahora = 130
    sesion.accion("pausar")
    reloj.ahora = 200
    assert sesion.estado()["alertas"][0]["duracion_s"] == 12
    estado = sesion.accion("reiniciar", "normal", 1)
    assert estado["corrida_id"] == 2
    assert len(estado["alertas"]) == 1
    assert estado["alertas"][0]["motivo_cierre"] == "reinicio"
    assert estado["alertas"][0]["fin_s"] == 130
    estado["alertas"][0]["clase"] = "alterada"
    assert sesion.estado()["alertas"][0]["clase"] == "fuga_termica"


def test_fin_de_corrida_no_se_registra_como_recuperacion():
    reloj = Reloj()
    sesion = Sesion(DiagnosticoSecuencia(["normal"] * 36 + ["fuga_termica"]), reloj)
    sesion.accion("iniciar")
    reloj.ahora = 1200
    estado = sesion.estado()
    assert estado["alertas"][0]["fin_s"] == 1200
    assert estado["alertas"][0]["motivo_cierre"] == "fin_corrida"
    assert estado["diagnostico"]["alerta"] is True


def test_csv_incluye_todos_los_eventos_y_encabezados():
    import csv
    import io
    reloj = Reloj()
    sesion = Sesion(DiagnosticoSecuencia(["ataque_fdi", "normal"]), reloj)
    vacio = list(csv.DictReader(io.StringIO(sesion.exportar_alertas().decode("utf-8-sig"))))
    assert vacio == []
    sesion.accion("iniciar")
    reloj.ahora = 148
    contenido = sesion.exportar_alertas()
    filas = list(csv.DictReader(io.StringIO(contenido.decode("utf-8-sig"))))
    assert len(filas) == 1
    assert filas[0]["clase"] == "ataque_fdi"
    assert float(filas[0]["inicio_s"]) == 118
    assert float(filas[0]["fin_s"]) == 148
    assert filas[0]["motivo_cierre"] == "operacion_normal"
    assert filas[0]["registrada_en"].endswith("+00:00")
    servidor = crear_servidor(sesion, 0)
    hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
    hilo.start()
    try:
        with urlopen(f"http://127.0.0.1:{servidor.server_port}/api/alertas.csv") as r:
            assert "attachment" in r.headers["Content-Disposition"]
            assert r.headers["Content-Type"].startswith("text/csv")
            assert r.read() == contenido
    finally:
        servidor.shutdown()
        servidor.server_close()
        hilo.join()


@pytest.mark.parametrize("velocidad,segundos_reales", [(1, 1200), (10, 120), (30, 40)])
def test_duracion_completa_por_velocidad(corrida, velocidad, segundos_reales):
    sesion, reloj, _ = corrida
    sesion.accion("reiniciar", "normal", velocidad)
    sesion.accion("iniciar")
    reloj.ahora = segundos_reales - .01
    estado = sesion.estado()
    assert estado["estado"] == "en_curso"
    assert estado["tiempo_simulado_s"] < 1200
    reloj.ahora = segundos_reales
    estado = sesion.estado()
    assert estado["tiempo_simulado_s"] == estado["duracion_s"] == 1200
    assert estado["estado"] == "finalizada"
    assert estado["muestras"] == 600


def test_registro_de_latencias_y_edad_de_muestra(corrida):
    sesion, reloj, _ = corrida
    assert sesion.estado()["edad_muestra_ms"] is None
    sesion.accion("iniciar")
    reloj.ahora = 1.5
    estado = sesion.estado()
    assert estado["edad_muestra_ms"] == 0
    assert estado["ultima_muestra"]["retraso_adquisicion_ms"] == 1500
    reloj.ahora = 118
    estado = sesion.estado()
    assert len(estado["analisis"]) == 1
    assert estado["analisis"][0]["latencia_ms"] == 1
    assert estado["analisis"][0]["fin_ventana_s"] == 118
    primero = estado["analisis"][0]["id"]
    assert len(sesion.estado()["analisis"]) == 1
    sesion.accion("pausar")
    assert sesion.estado()["edad_muestra_ms"] is None
    sesion.accion("reiniciar", "normal", 1)
    assert len(sesion.estado()["analisis"]) == 1
    sesion.accion("iniciar")
    reloj.ahora = 236
    assert sesion.estado()["analisis"][-1]["id"] != primero
    otra = Sesion(DiagnosticoPrueba(), Reloj())
    assert otra.instancia_id != sesion.instancia_id
