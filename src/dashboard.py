"""Panel local S5. Ejecutar: python src/dashboard.py (http://127.0.0.1:8501)."""
import argparse
import csv
import io
from datetime import datetime, timezone
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from diagnosticador import Diagnosticador, RUTA_MODELO
from features import CALENTAMIENTO, PASO, VENTANA
from planta import CLASES, ParametrosPlanta, anomalia_aleatoria, simular


class Sesion:
    """Corrida con pausa y diagnóstico por ventanas."""

    def __init__(self, diagnosticador, reloj=time.monotonic):
        self.diag = diagnosticador
        self.reloj = reloj
        self.lock = threading.Lock()
        self.alertas = []
        self.alerta_actual = None
        self.corrida_id = 0
        self._reiniciar("normal", 1)

    def _reiniciar(self, clase, velocidad):
        if self.corrida_id == 0 or self.n > 0:
            self.corrida_id += 1
        self.p = ParametrosPlanta()
        self.clase, self.velocidad = clase, velocidad
        rng = np.random.default_rng(123)
        self.datos = simular(self.p, 600, anomalia_aleatoria(clase, 600, rng), rng)
        self.duracion = len(self.datos["tiempo_s"]) * self.p.Ts
        self.n = 0
        self.resultado = None
        self.activa = False
        self.transcurrido = 0.0
        self.ancla = self.reloj()

    def _avanzar(self):
        if not self.activa:
            return
        ahora = self.reloj()
        self.transcurrido = min(self.duracion, self.transcurrido + max(0, ahora - self.ancla) * self.velocidad)
        self.ancla = ahora
        objetivo = min(len(self.datos["tiempo_s"]), math.floor(self.transcurrido / self.p.Ts) + 1)
        for k in range(self.n, objetivo):
            if k + 1 >= CALENTAMIENTO + VENTANA and (k + 1 - CALENTAMIENTO - VENTANA) % PASO == 0:
                self.resultado = self.diag.diagnosticar(
                    self.datos["temperatura_medida_C"][k + 1 - VENTANA:k + 1],
                    self.datos["calefactor"][k + 1 - VENTANA:k + 1],
                )
                self.resultado = {**self.resultado, "tiempo_s": float(self.datos["tiempo_s"][k])}
                self._registrar_alerta(self.resultado)
        self.n = objetivo
        if self.transcurrido >= self.duracion:
            self._cerrar_alerta(self.duracion, "fin_corrida")
            self.activa = False

    def _cerrar_alerta(self, tiempo, motivo):
        if self.alerta_actual is None:
            return
        self.alerta_actual.update(fin_s=tiempo, motivo_cierre=motivo)
        self.alerta_actual = None

    def _registrar_alerta(self, resultado):
        actual = self.alerta_actual
        if actual is not None and (not resultado["alerta"] or actual["clase"] != resultado["clase"]):
            motivo = "cambio_diagnostico" if resultado["alerta"] else "operacion_normal"
            self._cerrar_alerta(resultado["tiempo_s"], motivo)
        if not resultado["alerta"]:
            return
        if self.alerta_actual is None:
            self.alerta_actual = {
                "id": len(self.alertas) + 1,
                "corrida_id": self.corrida_id,
                "escenario": self.clase,
                "velocidad": self.velocidad,
                "clase": resultado["clase"],
                "inicio_s": resultado["tiempo_s"],
                "fin_s": None,
                "motivo_cierre": None,
                "registrada_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self.alertas.append(self.alerta_actual)
        self.alerta_actual["probabilidad"] = resultado["probabilidades"][resultado["clase"]]

    def _historial(self):
        return [{**a, "duracion_s": max(0.0, (a["fin_s"] if a["fin_s"] is not None else self.transcurrido) - a["inicio_s"])}
                for a in self.alertas]

    def exportar_alertas(self):
        with self.lock:
            self._avanzar()
            salida = io.StringIO(newline="")
            campos = ["id", "corrida_id", "escenario", "velocidad", "clase", "inicio_s", "fin_s",
                      "duracion_s", "probabilidad", "motivo_cierre", "registrada_en"]
            escritor = csv.DictWriter(salida, fieldnames=campos)
            escritor.writeheader()
            escritor.writerows(self._historial())
            return salida.getvalue().encode("utf-8-sig")

    def accion(self, accion, clase="normal", velocidad=1):
        with self.lock:
            if accion not in {"iniciar", "pausar", "reiniciar"}:
                raise ValueError("Acción desconocida")
            if clase not in CLASES or isinstance(velocidad, bool) or velocidad not in (1, 10, 30):
                raise ValueError("Escenario o velocidad no válidos")
            self._avanzar()
            if accion == "reiniciar":
                self._cerrar_alerta(self.transcurrido, "reinicio")
                self._reiniciar(clase, velocidad)
            elif accion == "iniciar" and self.transcurrido < self.duracion:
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
            "corrida_id": self.corrida_id,
            "alertas": self._historial(),
            "escenario": self.clase,
            "velocidad": self.velocidad,
            "estado": "finalizada" if self.transcurrido >= self.duracion else (
                "en_curso" if self.activa else "pausada" if n else "lista"),
            "tiempo_simulado_s": self.transcurrido,
            "duracion_s": self.duracion,
            "muestras": n,
            "total_muestras": len(self.datos["tiempo_s"]),
            "periodo_muestreo_s": self.p.Ts,
            "calentamiento_muestras": CALENTAMIENTO,
            "ventana_muestras": VENTANA,
            "primer_diagnostico_muestras": CALENTAMIENTO + VENTANA,
            "consigna_C": self.p.consigna,
            "serie": {clave: self.datos[clave][:n].tolist() for clave in (
                "tiempo_s", "temperatura_medida_C", "calefactor")},
            "diagnostico": self.resultado,
        }


def crear_servidor(sesion, puerto=8501):
    pagina = Path(__file__).with_name("dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def responder(self, status, contenido, tipo="application/json; charset=utf-8", descarga=None):
            cuerpo = contenido if isinstance(contenido, bytes) else json.dumps(contenido, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.send_header("Cache-Control", "no-store")
            if descarga:
                self.send_header("Content-Disposition", f'attachment; filename="{descarga}"')
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self):
            if self.path == "/":
                self.responder(200, pagina, "text/html; charset=utf-8")
            elif self.path == "/api/alertas.csv":
                self.responder(200, sesion.exportar_alertas(), "text/csv; charset=utf-8", "historial-alertas-s5.csv")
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
