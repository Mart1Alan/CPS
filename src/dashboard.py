"""Panel local S5. Ejecutar: python src/dashboard.py (http://127.0.0.1:8501)."""
import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from diagnosticador import Diagnosticador, RUTA_MODELO
from features import PASO, VENTANA
from planta import CLASES, ParametrosPlanta, anomalia_aleatoria, simular


class Sesion:
    """Una corrida local compartida por las pestañas del panel.

    El reloj de pared controla la reproducción; el diagnóstico conserva la ventana
    y el paso de la demo existente. Pausar no consume tiempo simulado.
    """

    def __init__(self, diagnosticador, reloj=time.monotonic):
        self.diag = diagnosticador
        self.reloj = reloj
        self.lock = threading.Lock()
        self._reiniciar("normal", 1)

    def _reiniciar(self, clase, velocidad):
        self.p = ParametrosPlanta()
        self.clase, self.velocidad = clase, velocidad
        rng = np.random.default_rng(123)
        self.datos = simular(self.p, 600, anomalia_aleatoria(clase, 600, rng), rng)
        self.n = 0
        self.resultado = None
        self.activa = False
        self.transcurrido = 0.0
        self.ancla = self.reloj()

    def _avanzar(self):
        if not self.activa:
            return
        ahora = self.reloj()
        self.transcurrido += max(0, ahora - self.ancla) * self.velocidad
        self.ancla = ahora
        objetivo = min(len(self.datos["tiempo_s"]), math.floor(self.transcurrido / self.p.Ts) + 1)
        for k in range(self.n, objetivo):
            if k >= VENTANA and (k + 1) % PASO == 0:
                self.resultado = self.diag.diagnosticar(
                    self.datos["temperatura_medida_C"][k + 1 - VENTANA:k + 1],
                    self.datos["calefactor"][k + 1 - VENTANA:k + 1],
                )
                self.resultado = {**self.resultado, "tiempo_s": float(self.datos["tiempo_s"][k])}
        self.n = objetivo
        if self.n == len(self.datos["tiempo_s"]):
            self.activa = False

    def accion(self, accion, clase="normal", velocidad=1):
        with self.lock:
            if accion not in {"iniciar", "pausar", "reiniciar"}:
                raise ValueError("Acción desconocida")
            if clase not in CLASES or isinstance(velocidad, bool) or velocidad not in (1, 10, 30):
                raise ValueError("Escenario o velocidad no válidos")
            self._avanzar()
            if accion == "reiniciar":
                self._reiniciar(clase, velocidad)
            elif accion == "iniciar" and self.n < len(self.datos["tiempo_s"]):
                self.ancla = self.reloj()
                self.activa = True
            elif accion == "pausar":
                self.activa = False
            return self._estado()

    def estado(self):
        with self.lock:
            self._avanzar()
            return self._estado()

    def _estado(self):
        n = self.n
        return {
            "escenario": self.clase,
            "velocidad": self.velocidad,
            "estado": "finalizada" if n == len(self.datos["tiempo_s"]) else (
                "en_curso" if self.activa else "pausada" if n else "lista"),
            "muestras": n,
            "total_muestras": len(self.datos["tiempo_s"]),
            "periodo_muestreo_s": self.p.Ts,
            "consigna_C": self.p.consigna,
            "serie": {clave: self.datos[clave][:n].tolist() for clave in (
                "tiempo_s", "temperatura_medida_C", "calefactor")},
            "diagnostico": self.resultado,
        }


def crear_servidor(sesion, puerto=8501):
    pagina = Path(__file__).with_name("dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def responder(self, status, contenido, tipo="application/json; charset=utf-8"):
            cuerpo = contenido if isinstance(contenido, bytes) else json.dumps(contenido, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self):
            if self.path == "/":
                self.responder(200, pagina, "text/html; charset=utf-8")
            elif self.path == "/api/estado":
                try:
                    self.responder(200, sesion.estado())
                except Exception:
                    self.log_error("Error al actualizar el diagnóstico")
                    self.responder(500, {"error": "No se pudo actualizar el diagnóstico. Revisa la consola del servidor."})
            else:
                self.responder(404, {"error": "Ruta desconocida"})

        def do_POST(self):
            if self.path != "/api/control":
                self.responder(404, {"error": "Ruta desconocida"})
                return
            # El control se admite únicamente desde el propio panel local.
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                self.responder(403, {"error": "Origen no permitido"})
                return
            try:
                tamano = int(self.headers.get("Content-Length", "0"))
                if not 0 < tamano <= 1024:
                    raise ValueError("Petición no válida")
                datos = json.loads(self.rfile.read(tamano))
                if not isinstance(datos, dict):
                    raise ValueError("Petición no válida")
                self.responder(200, sesion.accion(datos.get("accion"), datos.get("escenario", "normal"), datos.get("velocidad", 1)))
            except (ValueError, TypeError):
                self.responder(400, {"error": "Acción, escenario o velocidad no válidos"})
            except Exception:
                self.log_error("Error al controlar la corrida")
                self.responder(500, {"error": "No se pudo completar la acción. Revisa la consola del servidor."})

    return ThreadingHTTPServer(("127.0.0.1", puerto), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--puerto", type=int, default=8501)
    args = ap.parse_args()
    if not RUTA_MODELO.exists():
        ap.exit(1, "Falta el modelo. Ejecuta primero: python src/diagnosticador.py\n")
    print("Cargando y preparando el diagnosticador…", flush=True)
    servidor = crear_servidor(Sesion(Diagnosticador.cargar()), args.puerto)
    print(f"Dashboard S5: http://127.0.0.1:{servidor.server_port} (Ctrl+C para salir)", flush=True)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        servidor.server_close()
