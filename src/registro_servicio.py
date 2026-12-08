"""Registros locales del monitor y sus ensayos."""
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path


class RegistroServicio:
    def __init__(self, carpeta):
        self.carpeta = Path(carpeta)
        self.carpeta.mkdir(parents=True, exist_ok=True)
        (self.carpeta / "ensayos").mkdir(exist_ok=True)
        self.lock = threading.Lock()

    def _escribir(self, ruta, datos):
        temporal = ruta.with_suffix(ruta.suffix + ".tmp")
        temporal.write_text(json.dumps(datos, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporal.replace(ruta)

    def _leer(self, ruta):
        if not ruta.exists():
            return None
        return json.loads(ruta.read_text(encoding="utf-8"))

    def evento(self, tipo, datos):
        entrada = {"tipo": tipo, "registrado_en": datetime.now(timezone.utc).isoformat(), "datos": datos}
        with self.lock, (self.carpeta / "eventos.jsonl").open("a", encoding="utf-8") as archivo:
            archivo.write(json.dumps(entrada, ensure_ascii=False, allow_nan=False) + "\n")

    def guardar_sesion(self, datos):
        with self.lock:
            self._escribir(self.carpeta / "sesion.json", datos)

    def cargar_sesion(self):
        with self.lock:
            return self._leer(self.carpeta / "sesion.json")

    def guardar_medicion(self, datos):
        if not isinstance(datos, dict) or datos.get("version") != 1:
            raise ValueError("Formato de medición no válido")
        identificador = datos.get("id", "")
        if not isinstance(identificador, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", identificador):
            raise ValueError("Identificador de medición no válido")
        informe = datos.get("informe")
        if not isinstance(informe, dict) or not isinstance(informe.get("sondeos"), list):
            raise ValueError("Registros de medición no válidos")
        if len(informe["sondeos"]) > 20000:
            raise ValueError("Demasiados registros en el ensayo")
        with self.lock:
            self._escribir(self.carpeta / "ensayos" / (identificador + ".json"), datos)
            self._escribir(self.carpeta / "ultima_medicion.json", datos)

    def cargar_medicion(self):
        with self.lock:
            return self._leer(self.carpeta / "ultima_medicion.json")
