import json
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dashboard import Sesion, crear_servidor
from registro_servicio import RegistroServicio


class Diagnostico:
    def diagnosticar(self, y, u):
        return {"clase": "ataque_fdi", "alerta": True, "mensaje": "FDI",
                "probabilidades": {"ataque_fdi": 1.0}, "latencia_ms": 2.0}


class Reloj:
    ahora = 0.0

    def __call__(self):
        return self.ahora


def esperar(condicion):
    limite = time.monotonic() + 3
    while time.monotonic() < limite:
        if condicion():
            return
        threading.Event().wait(.01)
    assert condicion()


def test_adquisicion_avanza_sin_consultas_al_panel(tmp_path):
    registro = RegistroServicio(tmp_path)
    sesion = Sesion(Diagnostico(), registro=registro, automatico=True)
    sesion.accion("reiniciar", "normal", 30)
    sesion.iniciar_productor()
    try:
        sesion.accion("iniciar")
        esperar(lambda: sesion.n >= 4)
        with sesion.lock:
            muestras = list(sesion.adquisiciones)
        assert len(muestras) >= 4
        assert len({m["id"] for m in muestras}) == len(muestras)
        assert all(m["adquirida_en"].endswith("+00:00") for m in muestras)
        assert any(m["periodo_real_ms"] > 0 for m in muestras[1:])
    finally:
        sesion.cerrar()
    eventos = [json.loads(linea) for linea in (tmp_path / "eventos.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(e["tipo"] == "muestra" for e in eventos) >= 4


def test_diagnostico_lento_no_bloquea_adquisicion_y_se_descarta_si_reinicia():
    class Lento(Diagnostico):
        entro = threading.Event()
        liberar = threading.Event()

        def diagnosticar(self, y, u):
            self.entro.set()
            self.liberar.wait(3)
            return super().diagnosticar(y, u)

    reloj, diag = Reloj(), Lento()
    sesion = Sesion(diag, reloj, automatico=True)
    sesion.iniciar_productor()
    try:
        sesion.accion("iniciar")
        reloj.ahora = 118
        sesion.despertar.set()
        assert diag.entro.wait(3)
        reloj.ahora = 120
        sesion.despertar.set()
        esperar(lambda: sesion.n >= 61)
        sesion.accion("reiniciar", "fuga_termica", 1)
        diag.liberar.set()
        esperar(lambda: sesion.cola.unfinished_tasks == 0)
        assert sesion.estado()["analisis"] == []
    finally:
        diag.liberar.set()
        sesion.cerrar()


@pytest.mark.parametrize("reiniciar", [False, True])
def test_error_de_diagnostico_solo_detiene_su_corrida(reiniciar):
    class FalloControlado(Diagnostico):
        def __init__(self):
            self.entro = threading.Event()
            self.liberar = threading.Event()

        def diagnosticar(self, y, u):
            self.entro.set()
            assert self.liberar.wait(3)
            raise ValueError("Fallo controlado del diagnóstico")

    reloj, diag = Reloj(), FalloControlado()
    sesion = Sesion(diag, reloj, automatico=True)
    sesion.iniciar_productor()
    try:
        sesion.accion("iniciar")
        reloj.ahora = 118
        sesion.despertar.set()
        assert diag.entro.wait(3)
        anterior = sesion.clave_corrida
        if reiniciar:
            nueva = sesion.accion("reiniciar", "fuga_termica", 1)
            assert nueva["ejecucion_id"] != anterior
            sesion.accion("iniciar")
        diag.liberar.set()
        esperar(lambda: sesion.cola.unfinished_tasks == 0)
        if reiniciar:
            estado = sesion.estado()
            assert sesion.error is None
            assert estado["ejecucion_id"] == nueva["ejecucion_id"]
            assert estado["estado"] == "en_curso"
            assert estado["diagnostico"] is None
            assert estado["analisis"] == []
            assert estado["alertas"] == []
        else:
            with pytest.raises(RuntimeError, match="Falló la adquisición o el diagnóstico"):
                sesion.estado()
            assert not sesion.activa
    finally:
        diag.liberar.set()
        sesion.cerrar()


def test_recupera_corrida_pausada_alertas_y_analisis(tmp_path):
    reloj = Reloj()
    registro = RegistroServicio(tmp_path)
    sesion = Sesion(Diagnostico(), reloj, registro=registro)
    sesion.accion("iniciar")
    reloj.ahora = 118
    sesion.estado()
    anterior = sesion.accion("pausar")
    recuperada = Sesion(Diagnostico(), reloj, registro=RegistroServicio(tmp_path)).estado()
    assert recuperada["estado"] == "pausada"
    assert recuperada["muestras"] == anterior["muestras"] == 60
    assert recuperada["tiempo_simulado_s"] == anterior["tiempo_simulado_s"]
    assert recuperada["analisis"] == anterior["analisis"]
    assert recuperada["alertas"] == anterior["alertas"]
    assert recuperada["ultima_muestra"] == anterior["ultima_muestra"]
    assert recuperada["instancia_id"] != anterior["instancia_id"]


def test_archiva_ensayos_y_rechaza_rutas_fuera_del_registro(tmp_path):
    registro = RegistroServicio(tmp_path)
    primero = {"version": 1, "id": "ensayo-uno", "informe": {"sondeos": []}}
    segundo = {"version": 1, "id": "ensayo-dos", "informe": {"sondeos": []}}
    registro.guardar_medicion(primero)
    registro.guardar_medicion(segundo)
    with pytest.raises(ValueError):
        registro.guardar_medicion({**segundo, "id": "../fuera"})
    assert registro.cargar_medicion() == segundo
    assert json.loads((tmp_path / "ensayos/ensayo-uno.json").read_text(encoding="utf-8")) == primero


def test_api_guarda_y_recupera_ensayo(tmp_path):
    registro = RegistroServicio(tmp_path)
    servidor = crear_servidor(Sesion(Diagnostico(), registro=registro), 0)
    hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
    hilo.start()
    base = f"http://127.0.0.1:{servidor.server_port}"
    copia = {"version": 1, "id": "ensayo-http", "informe": {"sondeos": []}}
    try:
        with urlopen(Request(base + "/api/medicion", data=json.dumps(copia).encode())) as r:
            assert json.load(r)["guardada"] is True
        with urlopen(base + "/api/medicion") as r:
            assert json.load(r)["medicion"] == copia
        with pytest.raises(HTTPError) as err:
            urlopen(Request(base + "/api/medicion", data=json.dumps(copia).encode(), headers={"Origin": "https://ejemplo.com"}))
        assert err.value.code == 403
    finally:
        servidor.shutdown()
        servidor.server_close()
        hilo.join()
