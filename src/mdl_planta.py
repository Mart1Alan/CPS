import sys
from pathlib import Path
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from planta import ParametrosPlanta, simular

# ==========================================
#Alan martin
# ==========================================
p = ParametrosPlanta()
rng = np.random.default_rng(42)

# Ensayo en lazo abierto con u = 1 constante (p. ej., 250 muestras)
n_ab = 250
T_ab = np.empty(n_ab)
u_ab = np.ones(n_ab, dtype=int)
T_ab[0] = p.T_amb

for k in range(n_ab - 1):
    w = rng.normal(0.0, p.sigma_w)
    T_ab[k + 1] = T_ab[k] + p.alpha * (p.T_amb - T_ab[k]) + p.beta * u_ab[k] + w

# Estimación por mínimos cuadrados lineales: dT = alpha*(T_amb - T) + beta*u
X = np.column_stack([p.T_amb - T_ab[:-1], u_ab[:-1]])
dT = T_ab[1:] - T_ab[:-1]
alpha_est, beta_est = np.linalg.lstsq(X, dT, rcond=None)[0]

# Validación independiente en bucle cerrado (clase «normal»)
res = simular(p, n=600, rng=rng)
T_real = res["temperatura_real_C"]
u_ctrl = res["calefactor"]

T_pred = np.empty_like(T_real)
T_pred[0] = T_real[0]
for k in range(len(u_ctrl) - 1):
    T_pred[k + 1] = T_pred[k] + alpha_est * (p.T_amb - T_pred[k]) + beta_est * u_ctrl[k]

rmse = np.sqrt(np.mean((T_real - T_pred) ** 2))
print(f"alpha_est = {alpha_est:.6f}, beta_est = {beta_est:.6f}, RMSE = {rmse:.4f} °C")