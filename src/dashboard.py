"""Panel local S5. Ejecutar: python src/dashboard.py."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from diagnosticador import Diagnosticador, RUTA_MODELO
from registro_servicio import RegistroServicio
from sesion_monitor import Sesion


def crear_servidor(sesion, puerto=8501):
    pagina = Path(__file__).with_name("dashboard.html")
    metricas_js = Path(__file__).with_name("metricas_servicio.js")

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
                self.responder(200, pagina.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/metricas_servicio.js":
                self.responder(200, metricas_js.read_bytes(), "application/javascript; charset=utf-8")
            elif self.path == "/api/medicion":
                try:
                    self.responder(200, {"medicion": sesion.registro.cargar_medicion() if sesion.registro else None})
                except (OSError, ValueError):
                    self.responder(500, {"error": "No se pudo recuperar el ensayo guardado."})
            elif self.path == "/api/alertas.csv":
                self.responder(200, sesion.exportar_alertas(), "text/csv; charset=utf-8", "historial-alertas-s5.csv")
            elif self.path == "/api/umap":
                try:
                    puntos = sesion.diag.fondo_2d()[["x", "y", "clase"]].to_dict(orient="records")
                    self.responder(200, {"puntos": puntos})
                except Exception:
                    self.log_error("No se pudo cargar el mapa UMAP")
                    self.responder(503, {"error": "Mapa UMAP no disponible."})
            elif self.path == "/api/estado":
                try:
                    self.responder(200, sesion.estado())
                except Exception:
                    self.log_error("Error al actualizar el diagnóstico")
                    self.responder(500, {"error": "No se pudo actualizar el diagnóstico. Revisa la consola del servidor."})
            else:
                self.responder(404, {"error": "Ruta desconocida"})

        def do_POST(self):
            if self.path not in {"/api/control", "/api/medicion"}:
                self.responder(404, {"error": "Ruta desconocida"})
                return
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                self.responder(403, {"error": "Origen no permitido"})
                return
            try:
                tamano = int(self.headers.get("Content-Length", "0"))
                limite = 2 * 1024 * 1024 if self.path == "/api/medicion" else 1024
                if not 0 < tamano <= limite:
                    raise ValueError("Petición no válida")
                datos = json.loads(self.rfile.read(tamano))
                if not isinstance(datos, dict):
                    raise ValueError("Petición no válida")
                if self.path == "/api/medicion":
                    if not sesion.registro:
                        self.responder(503, {"error": "Guardado local no disponible."})
                        return
                    sesion.registro.guardar_medicion(datos)
                    self.responder(200, {"guardada": True})
                    return
                self.responder(200, sesion.accion(datos.get("accion"), datos.get("escenario", "normal"), datos.get("velocidad", 1), datos.get("duracion_min")))
            except (ValueError, TypeError):
                self.responder(400, {"error": "Acción, escenario, velocidad o duración no válidos"})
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
    registro = RegistroServicio(Path(__file__).resolve().parents[1] / "registros")
    sesion = Sesion(Diagnosticador.cargar(), registro=registro, automatico=True)
    servidor = crear_servidor(sesion, args.puerto)
    sesion.iniciar_productor()
    print(f"Dashboard S5: http://127.0.0.1:{servidor.server_port} (Ctrl+C para salir)", flush=True)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sesion.cerrar()
        servidor.server_close()
