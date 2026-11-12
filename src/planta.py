"""
Modelo de la planta: cámara térmica con calefactor ON/OFF (proyecto S5).

Modelo discreto (período de muestreo Ts):

    T[k+1] = T[k] + alpha * (T_amb - T[k]) + beta * u[k] + q[k] + w[k]   (planta)
    y[k]   = T[k] + s[k] + v[k] + d[k]                                  (sensor + canal)
    u[k]   = ON/OFF con histéresis sobre y[k]                            (controlador)

    q[k] : calor extra de una fuga térmica (0 en operación normal)
    s[k] : deriva del sensor degradado      (0 en operación normal)
    v[k] : ruido del sensor, N(0, sigma_v[k]^2)
    d[k] : dato falso inyectado por un ataque FDI en el canal (0 sin ataque)
    w[k] : ruido de proceso, N(0, sigma_w^2)

Equivalencia física (modelo de primer orden C dT/dt = P u - (T - T_amb)/R):
    alpha = Ts / (R C),  beta = Ts P / C
"""
from dataclasses import dataclass, field

import numpy as np

CLASES = ["normal", "fuga_termica", "sensor_degradado", "ataque_fdi"]


@dataclass
class ParametrosPlanta:
    Ts: float = 2.0            # s, período de muestreo
    T_amb: float = 22.0        # °C, temperatura ambiente
    consigna: float = 31.0     # °C, temperatura deseada
    histeresis: float = 0.5    # °C, enciende en 30,5 y apaga en 31,5
    alpha: float = 0.04        # 1/muestra, pérdidas térmicas
    beta: float = 0.8          # °C/muestra, aporte del calefactor encendido
    sigma_v: float = 0.05      # °C, ruido del sensor
    sigma_w: float = 0.02      # °C, ruido de proceso (perturbaciones no modeladas)

    @property
    def tau(self) -> float:
        """Constante de tiempo equivalente [s]."""
        return -self.Ts / np.log(1.0 - self.alpha)

    @property
    def T_max(self) -> float:
        """Temperatura de régimen con el calefactor siempre encendido [°C]."""
        return self.T_amb + self.beta / self.alpha


@dataclass
class Anomalia:
    """Describe una anomalía que comienza en la muestra k0."""
    clase: str = "normal"
    k0: int = 10**9
    # fuga térmica: q[k] = gamma * (k - k0)   [°C/muestra^2]
    gamma: float = 0.0
    # sensor degradado: s[k] = drift * (k - k0); sigma crece hasta sigma_final en n_rampa muestras
    drift: float = 0.0
    sigma_final: float = 0.05
    n_rampa_ruido: int = 100
    # ataque FDI: d[k] = sesgo (escalón) o rampa que llega a 'sesgo' en n_rampa_fdi muestras
    sesgo: float = 0.0
    forma_fdi: str = "escalon"
    n_rampa_fdi: int = 60
    params: dict = field(default_factory=dict)


def lazo_abierto(p: ParametrosPlanta, u: np.ndarray, T0: float) -> np.ndarray:
    """Simula la planta sin ruido y con entrada dada (para validar contra la solución analítica)."""
    T = np.empty(len(u) + 1)
    T[0] = T0
    for k in range(len(u)):
        T[k + 1] = T[k] + p.alpha * (p.T_amb - T[k]) + p.beta * u[k]
    return T


def solucion_analitica_escalon(p: ParametrosPlanta, n: int, T0: float) -> np.ndarray:
    """Respuesta exacta a u[k] = 1: T[k] = T_max + (T0 - T_max)(1 - alpha)^k."""
    k = np.arange(n + 1)
    return p.T_max + (T0 - p.T_max) * (1.0 - p.alpha) ** k


def simular(p: ParametrosPlanta, n: int, anomalia: Anomalia | None = None,
            rng: np.random.Generator | None = None, T0: float | None = None) -> dict:
    """Simula el lazo cerrado (planta + sensor + canal + controlador ON/OFF) durante n muestras."""
    rng = rng or np.random.default_rng()
    a = anomalia or Anomalia()
    T0 = p.T_amb if T0 is None else T0

    T = np.empty(n)            # temperatura real
    y = np.empty(n)            # temperatura recibida por el controlador
    y_sin_ataque = np.empty(n) # lectura del sensor antes del canal (para verificar FDI)
    u = np.empty(n, dtype=int)
    activa = np.zeros(n, dtype=int)

    T_k, u_prev = T0, 1
    on_th, off_th = p.consigna - p.histeresis, p.consigna + p.histeresis
    for k in range(n):
        dk = k - a.k0
        on = dk >= 0
        activa[k] = int(on and a.clase != "normal")

        # --- sensor ---
        s_k, sigma_k = 0.0, p.sigma_v
        if a.clase == "sensor_degradado" and on:
            s_k = a.drift * dk
            sigma_k = p.sigma_v + (a.sigma_final - p.sigma_v) * min(1.0, dk / a.n_rampa_ruido)
        y_sensor = T_k + s_k + rng.normal(0.0, sigma_k)

        # --- canal (ataque FDI) ---
        d_k = 0.0
        if a.clase == "ataque_fdi" and on:
            d_k = a.sesgo if a.forma_fdi == "escalon" else a.sesgo * min(1.0, dk / a.n_rampa_fdi)
        y_k = y_sensor + d_k

        # --- controlador ON/OFF con histéresis ---
        if y_k <= on_th:
            u_k = 1
        elif y_k >= off_th:
            u_k = 0
        else:
            u_k = u_prev

        T[k], y[k], y_sin_ataque[k], u[k] = T_k, y_k, y_sensor, u_k

        # --- planta ---
        q_k = a.gamma * dk if (a.clase == "fuga_termica" and on) else 0.0
        T_k = T_k + p.alpha * (p.T_amb - T_k) + p.beta * u_k + q_k + rng.normal(0.0, p.sigma_w)
        u_prev = u_k

    return {
        "tiempo_s": np.arange(n) * p.Ts,
        "temperatura_real_C": T,
        "temperatura_medida_C": y,
        "temperatura_sensor_C": y_sin_ataque,
        "calefactor": u,
        "temperatura_ambiente_C": np.full(n, p.T_amb),
        "anomalia_activa": activa,
    }


def anomalia_aleatoria(clase: str, n: int, rng: np.random.Generator) -> Anomalia:
    """Muestra parámetros de severidad e instante de inicio dentro de rangos definidos."""
    k0 = int(rng.integers(int(0.30 * n), int(0.50 * n)))
    if clase == "normal":
        return Anomalia()
    if clase == "fuga_termica":
        return Anomalia(clase, k0, gamma=rng.uniform(0.002, 0.006))
    if clase == "sensor_degradado":
        return Anomalia(clase, k0, drift=rng.choice([-1, 1]) * rng.uniform(0.003, 0.008),
                        sigma_final=rng.uniform(0.25, 0.6))
    if clase == "ataque_fdi":
        return Anomalia(clase, k0, sesgo=rng.choice([-1, 1]) * rng.uniform(1.5, 4.0),
                        forma_fdi=str(rng.choice(["escalon", "rampa"])))
    raise ValueError(clase)
