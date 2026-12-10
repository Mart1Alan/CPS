"""Adquisición y diagnóstico del monitor térmico."""
import csv
import io
import logging
import math
import queue
import threading
import time
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np

from features import CALENTAMIENTO, PASO, VENTANA
from planta import CLASES, ParametrosPlanta, anomalia_aleatoria, simular


class Sesion:
    def __init__(self, diagnosticador, reloj=time.monotonic, registro=None, automatico=False):
        self.diag, self.reloj, self.registro = diagnosticador, reloj, registro
        self.automatico = automatico
        self.lock = threading.RLock()
        self.parar = threading.Event()
        self.despertar = threading.Event()
        self.cola = queue.Queue()
        self.hilos = []
        self.error = None
        self.instancia_id = uuid4().hex
        self.analisis, self.alertas = [], []
        self.alerta_actual = None
        self.corrida_id = 0
        self.ultimo_guardado = -math.inf
        self._reiniciar("normal", 1)
        anterior = registro.cargar_sesion() if registro else None
        if anterior:
            self._restaurar(anterior)

    def _reiniciar(self, clase, velocidad, duracion_min=20):
        if self.corrida_id == 0 or self.n > 0:
            self.corrida_id += 1
        self.error = None
        self.clave_corrida = uuid4().hex
        self.p = ParametrosPlanta()
        self.clase, self.velocidad = clase, velocidad
        self.duracion_min = duracion_min
        total = int(duracion_min * 60 / self.p.Ts)
        rng = np.random.default_rng(123)
        self.datos = simular(self.p, total, anomalia_aleatoria(clase, total, rng), rng)
        self.duracion = len(self.datos["tiempo_s"]) * self.p.Ts
        self.n = 0
        self.resultado = None
        self.finalizada_en = None
        self.activa = False
        self.transcurrido = 0.0
        self.ancla = self.reloj()
        self.adquisiciones = []
        self.ultima_mono = None

    def _tiempo_actual(self, ahora=None):
        ahora = self.reloj() if ahora is None else ahora
        return min(self.duracion, self.transcurrido + max(0, ahora - self.ancla) * self.velocidad) if self.activa else self.transcurrido

    def _evento(self, tipo, datos):
        if self.registro:
            self.registro.evento(tipo, datos)

    def _guardar(self, forzar=False):
        ahora = self.reloj()
        if not self.registro or (not forzar and ahora - self.ultimo_guardado < 1):
            return
        self.registro.guardar_sesion({
            "version": 1, "instancia_id": self.instancia_id, "corrida_id": self.corrida_id,
            "ejecucion_id": self.clave_corrida, "finalizada_en": self.finalizada_en,
            "clase": self.clase, "velocidad": self.velocidad, "duracion_min": self.duracion_min, "n": self.n,
            "transcurrido": self._tiempo_actual(ahora), "resultado": self.resultado,
            "analisis": self.analisis, "alertas": self.alertas,
            "alerta_actual_id": self.alerta_actual["id"] if self.alerta_actual else None,
            "adquisiciones": self.adquisiciones,
        })
        self.ultimo_guardado = ahora

    def _restaurar(self, anterior):
        if anterior.get("version") != 1 or anterior.get("clase") not in CLASES:
            raise ValueError("Registro de sesión incompatible")
        self._reiniciar(anterior["clase"], anterior["velocidad"], anterior.get("duracion_min", 20))
        for nombre in ("corrida_id", "n", "resultado", "analisis", "alertas", "adquisiciones"):
            setattr(self, nombre, anterior[nombre])
        self.clave_corrida = anterior.get("ejecucion_id", self.clave_corrida)
        self.finalizada_en = anterior.get("finalizada_en")
        self.transcurrido = min(self.duracion, float(anterior["transcurrido"]))
        self.alerta_actual = next((a for a in self.alertas if a["id"] == anterior.get("alerta_actual_id")), None)
        self.activa = False
        self.ancla = self.reloj()
        self.ultima_mono = None

    def _avanzar(self):
        if not self.activa:
            return
        ahora = self.reloj()
        self.transcurrido = self._tiempo_actual(ahora)
        self.ancla = ahora
        objetivo = min(len(self.datos["tiempo_s"]), math.floor(self.transcurrido / self.p.Ts) + 1)
        for k in range(self.n, objetivo):
            capturada = self.reloj()
            prevista = ahora - (self.transcurrido - k * self.p.Ts) / self.velocidad
            muestra = {
                "id": f"{self.instancia_id}:{self.corrida_id}:{k}", "corrida_id": self.corrida_id,
                "velocidad": self.velocidad, "tiempo_simulado_s": k * self.p.Ts,
                "adquirida_en": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "periodo_real_ms": None if self.ultima_mono is None else max(0, capturada - self.ultima_mono) * 1000,
                "retraso_adquisicion_ms": max(0, capturada - prevista) * 1000,
            }
            self.ultima_mono = capturada
            self.adquisiciones.append(muestra)
            self._evento("muestra", muestra)
            self.n = k + 1
            if self.n >= CALENTAMIENTO + VENTANA and (self.n - CALENTAMIENTO - VENTANA) % PASO == 0:
                tarea = (self.clave_corrida, k, self.datos["temperatura_medida_C"][k + 1 - VENTANA:k + 1].copy(),
                         self.datos["calefactor"][k + 1 - VENTANA:k + 1].copy())
                if self.automatico:
                    self.cola.put(tarea)
                else:
                    self._aplicar_resultado(tarea, self.diag.diagnosticar(tarea[2], tarea[3]))
        if self.transcurrido >= self.duracion:
            self.finalizada_en = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            self._cerrar_alerta(self.duracion, "fin_corrida")
            self.activa = False
        self._guardar(not self.activa)

    def _aplicar_resultado(self, tarea, resultado):
        if tarea[0] != self.clave_corrida or self.parar.is_set():
            return
        self.resultado = {**resultado, "tiempo_s": float(self.datos["tiempo_s"][tarea[1]])}
        analisis = {"id": f"{self.instancia_id}:{len(self.analisis) + 1}", "corrida_id": self.corrida_id,
                    "escenario": self.clase, "velocidad": self.velocidad,
                    "fin_ventana_s": self.resultado["tiempo_s"], "latencia_ms": resultado["latencia_ms"],
                    "registrada_en": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        self.analisis.append(analisis)
        self._evento("diagnostico", analisis)
        self._registrar_alerta(self.resultado)
        if self.transcurrido >= self.duracion:
            self._cerrar_alerta(self.duracion, "fin_corrida")
        self._guardar(True)

    def iniciar_productor(self):
        if not self.automatico or self.hilos:
            return
        self.hilos = [threading.Thread(target=self._productor, daemon=True), threading.Thread(target=self._diagnosticos, daemon=True)]
        for hilo in self.hilos:
            hilo.start()

    def _fallo(self, clave_corrida=None):
        with self.lock:
            if self.parar.is_set() or (clave_corrida is not None and clave_corrida != self.clave_corrida):
                return
            logging.exception("Error en adquisición o diagnóstico")
            self.transcurrido = self._tiempo_actual()
            self.activa = False
            self.error = "Falló la adquisición o el diagnóstico; revisa el registro del servidor."

    def _productor(self):
        while not self.parar.is_set():
            try:
                with self.lock:
                    self._avanzar()
                    restante = (self.n * self.p.Ts - self._tiempo_actual()) / self.velocidad if self.activa else .2
                self.despertar.wait(max(.001, min(.2, restante)))
                self.despertar.clear()
            except Exception:
                self._fallo()
                self.parar.wait(.2)

    def _diagnosticos(self):
        while not self.parar.is_set():
            try:
                tarea = self.cola.get(timeout=.2)
            except queue.Empty:
                continue
            try:
                with self.lock:
                    vigente = tarea[0] == self.clave_corrida
                if vigente:
                    resultado = self.diag.diagnosticar(tarea[2], tarea[3])
                    with self.lock:
                        self._aplicar_resultado(tarea, resultado)
            except Exception:
                self._fallo(tarea[0])
            finally:
                self.cola.task_done()

    def cerrar(self):
        self.parar.set()
        self.despertar.set()
        for hilo in self.hilos:
            hilo.join(timeout=3)
        with self.lock:
            self.transcurrido = self._tiempo_actual()
            self.activa = False
            self._guardar(True)

    def _cerrar_alerta(self, tiempo, motivo):
        if self.alerta_actual is not None:
            self.alerta_actual.update(fin_s=tiempo, motivo_cierre=motivo)
            self._evento("cierre_alerta", self.alerta_actual)
            self.alerta_actual = None

    def _registrar_alerta(self, resultado):
        actual = self.alerta_actual
        if actual is not None and (not resultado["alerta"] or actual["clase"] != resultado["clase"]):
            self._cerrar_alerta(resultado["tiempo_s"], "cambio_diagnostico" if resultado["alerta"] else "operacion_normal")
        if resultado["alerta"]:
            if self.alerta_actual is None:
                self.alerta_actual = {"id": len(self.alertas) + 1, "corrida_id": self.corrida_id, "escenario": self.clase,
                    "velocidad": self.velocidad, "clase": resultado["clase"], "inicio_s": resultado["tiempo_s"],
                    "fin_s": None, "motivo_cierre": None, "registrada_en": datetime.now(timezone.utc).isoformat()}
                self.alertas.append(self.alerta_actual)
            self.alerta_actual["probabilidad"] = resultado["probabilidades"][resultado["clase"]]

    def _historial(self):
        return [{**a, "duracion_s": max(0, (a["fin_s"] if a["fin_s"] is not None else self._tiempo_actual()) - a["inicio_s"])} for a in self.alertas]

    def exportar_alertas(self):
        with self.lock:
            if not self.automatico:
                self._avanzar()
            salida = io.StringIO(newline="")
            campos = ["id", "corrida_id", "escenario", "velocidad", "clase", "inicio_s", "fin_s", "duracion_s", "probabilidad", "motivo_cierre", "registrada_en"]
            escritor = csv.DictWriter(salida, fieldnames=campos)
            escritor.writeheader()
            escritor.writerows(self._historial())
            return salida.getvalue().encode("utf-8-sig")

    def accion(self, accion, clase="normal", velocidad=1, duracion_min=None):
        with self.lock:
            duracion_min = self.duracion_min if duracion_min is None else duracion_min
            if type(duracion_min) is not int or duracion_min not in (20, 30, 40):
                raise ValueError("La duración debe ser 20, 30 o 40 minutos")
            if accion not in {"iniciar", "pausar", "reiniciar"} or clase not in CLASES or isinstance(velocidad, bool) or velocidad not in (1, 10, 30):
                raise ValueError("Acción, escenario o velocidad no válidos")
            if not self.automatico:
                self._avanzar()
            if accion == "reiniciar":
                self._cerrar_alerta(self._tiempo_actual(), "reinicio")
                self._reiniciar(clase, velocidad, duracion_min)
            elif accion == "iniciar" and self.transcurrido < self.duracion:
                if not self.activa:
                    self.ancla = self.reloj()
                    self.ultima_mono = None
                self.activa = True
            elif accion == "pausar":
                self.transcurrido = self._tiempo_actual()
                self.activa = False
            self._guardar(True)
            self.despertar.set()
            return self._estado()

    def estado(self):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if not self.automatico:
                self._avanzar()
            return self._estado()

    def _estado(self):
        ultima = dict(self.adquisiciones[-1]) if self.adquisiciones else None
        edad = max(0, self.reloj() - self.ultima_mono) * 1000 if self.activa and self.ultima_mono is not None else None
        return {"corrida_id": self.corrida_id, "alertas": self._historial(), "instancia_id": self.instancia_id,
            "ejecucion_id": self.clave_corrida, "finalizada_en": self.finalizada_en,
            "analisis": [dict(a) for a in self.analisis], "edad_muestra_ms": edad, "ultima_muestra": ultima,
            "adquisiciones": [dict(a) for a in self.adquisiciones],
            "escenario": self.clase, "velocidad": self.velocidad, "duracion_min": self.duracion_min,
            "estado": "finalizada" if self.transcurrido >= self.duracion else "en_curso" if self.activa else "pausada" if self.n else "lista",
            "tiempo_simulado_s": self._tiempo_actual(), "duracion_s": self.duracion, "muestras": self.n,
            "total_muestras": len(self.datos["tiempo_s"]), "periodo_muestreo_s": self.p.Ts,
            "calentamiento_muestras": CALENTAMIENTO, "ventana_muestras": VENTANA,
            "primer_diagnostico_muestras": CALENTAMIENTO + VENTANA, "consigna_C": self.p.consigna,
            "serie": {c: self.datos[c][:self.n].tolist() for c in ("tiempo_s", "temperatura_medida_C", "calefactor")},
            "diagnostico": self.resultado}
