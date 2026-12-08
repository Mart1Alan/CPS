import json
import sys
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dashboard import Sesion, crear_servidor
from registro_servicio import RegistroServicio
from test_dashboard import DiagnosticoPrueba, Reloj


@pytest.mark.parametrize('minutos', [30, 40])
@pytest.mark.parametrize('velocidad', [1, 10, 30])
def test_duracion_configurable_termina_con_muestras_y_ventanas_correctas(minutos, velocidad):
    reloj, diag = Reloj(), DiagnosticoPrueba()
    sesion = Sesion(diag, reloj)
    inicial = sesion.accion('reiniciar', 'normal', velocidad, minutos)
    assert inicial['duracion_s'] == minutos * 60
    assert inicial['total_muestras'] == minutos * 30
    assert inicial['consigna_C'] == 31
    assert inicial['periodo_muestreo_s'] == 2
    sesion.accion('iniciar')
    reloj.ahora = minutos * 60 / velocidad - .01
    assert sesion.estado()['estado'] == 'en_curso'
    reloj.ahora = minutos * 60 / velocidad
    final = sesion.estado()
    assert final['estado'] == 'finalizada'
    assert final['tiempo_simulado_s'] == minutos * 60
    assert final['muestras'] == minutos * 30
    assert len(diag.ventanas) == (minutos * 30 - 60) // 15 + 1
    assert all(len(y) == len(u) == 30 for y, u in diag.ventanas)


@pytest.mark.parametrize('valor', [True, False, 0, -20, 21, 600, '30', 30.0, float('nan')])
def test_rechaza_duracion_invalida_sin_modificar_corrida(valor):
    sesion = Sesion(DiagnosticoPrueba(), Reloj())
    antes = sesion.estado()
    with pytest.raises(ValueError):
        sesion.accion('reiniciar', 'normal', 1, valor)
    assert sesion.estado() == antes


def test_configuracion_y_senales_se_conservan_al_recuperar(tmp_path):
    reloj = Reloj()
    registro = RegistroServicio(tmp_path)
    sesion = Sesion(DiagnosticoPrueba(), reloj, registro=registro)
    sesion.accion('reiniciar', 'sensor_degradado', 10, 40)
    sesion.accion('iniciar')
    reloj.ahora = 12
    antes = sesion.accion('pausar')
    recuperada = Sesion(DiagnosticoPrueba(), reloj, registro=RegistroServicio(tmp_path))
    estado = recuperada.estado()
    assert estado['estado'] == 'pausada'
    assert estado['duracion_min'] == 40
    assert estado['total_muestras'] == 1200
    assert estado['serie'] == antes['serie']
    for campo in sesion.datos:
        np.testing.assert_equal(recuperada.datos[campo], sesion.datos[campo])
    assert recuperada.accion('reiniciar', 'normal', 1)['duracion_min'] == 40


def test_recupera_registro_anterior_sin_duracion(tmp_path):
    registro = RegistroServicio(tmp_path)
    sesion = Sesion(DiagnosticoPrueba(), Reloj(), registro=registro)
    sesion.accion('iniciar')
    copia = registro.cargar_sesion()
    copia.pop('duracion_min')
    registro.guardar_sesion(copia)
    recuperada = Sesion(DiagnosticoPrueba(), Reloj(), registro=registro).estado()
    assert recuperada['duracion_min'] == 20
    assert recuperada['total_muestras'] == 600


def test_api_aplica_y_valida_duracion():
    sesion = Sesion(DiagnosticoPrueba(), Reloj())
    servidor = crear_servidor(sesion, 0)
    hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
    hilo.start()
    base = f'http://127.0.0.1:{servidor.server_port}'
    try:
        datos = {'accion': 'reiniciar', 'duracion_min': 30}
        with urlopen(Request(base + '/api/control', data=json.dumps(datos).encode())) as r:
            assert json.load(r)['total_muestras'] == 900
        with pytest.raises(HTTPError) as err:
            urlopen(Request(base + '/api/control', data=json.dumps({**datos, 'duracion_min': 1}).encode()))
        assert err.value.code == 400
        assert sesion.estado()['duracion_min'] == 30
    finally:
        servidor.shutdown()
        servidor.server_close()
        hilo.join()


def test_reiniciar_sin_muestras_cambia_la_ejecucion_para_limpiar_kpis():
    sesion = Sesion(DiagnosticoPrueba(), Reloj())
    anterior = sesion.estado()
    nueva = sesion.accion('reiniciar')
    assert nueva['corrida_id'] == anterior['corrida_id']
    assert nueva['ejecucion_id'] != anterior['ejecucion_id']


def test_fin_y_ejecucion_se_conservan_al_recuperar(tmp_path):
    from datetime import datetime
    reloj = Reloj()
    registro = RegistroServicio(tmp_path)
    sesion = Sesion(DiagnosticoPrueba(), reloj, registro=registro)
    sesion.accion('iniciar')
    reloj.ahora = 1200
    anterior = sesion.estado()
    assert datetime.fromisoformat(anterior['finalizada_en']).tzinfo is not None
    recuperada = Sesion(DiagnosticoPrueba(), reloj, registro=registro).estado()
    assert recuperada['finalizada_en'] == anterior['finalizada_en']
    assert recuperada['ejecucion_id'] == anterior['ejecucion_id']
