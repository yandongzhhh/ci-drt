import numpy as np
from .base_kernel import BaseKernel


class HavriliakNegamiKernel(BaseKernel):
    """Generalized Havriliak-Negami (HN) kernel for asymmetric dispersive relaxation.

    Impedance basis: Q_HN(s) = (1 + (s * tau)^alpha)^(-beta), with 0 < alpha, beta <= 1.
    Special cases:
      - beta = 1.0: symmetric Cole-Cole / Zarc kernel
      - alpha = 1.0: asymmetric Davidson-Cole kernel
      - alpha = beta = 1.0: ideal Debye (RC) kernel
    """

    def __init__(self, alpha: float = 0.85, beta: float = 0.85, sub_points: int = 200):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.sub_points = int(sub_points)

    def _hn_log_weights(self, x: np.ndarray) -> np.ndarray:
        """Compute normalized HN distribution weights g_HN(x) * dx over x = ln(tau / tau_j)."""
        y_a = np.exp(self.alpha * x)
        sin_a = np.sin(np.pi * self.alpha)
        cos_a = np.cos(np.pi * self.alpha)
        theta = np.arctan2(sin_a, y_a + cos_a)  # in [0, pi], branch-cut free
        denom = np.power(y_a**2 + 2.0 * y_a * cos_a + 1.0 + 1e-15, 0.5 * self.beta)
        g = (1.0 / np.pi) * np.power(y_a, self.beta) * np.sin(self.beta * theta) / denom
        g = np.maximum(g, 0.0)
        dx = x[1] - x[0]
        w = g * dx
        s = np.sum(w)
        if s > 1e-12:
            w = w / s
        return w

    def build_design_matrix(self, t_f: np.ndarray, tau_grid: np.ndarray, dl: float) -> np.ndarray:
        n_t, n_tau = len(t_f), len(tau_grid)
        x = np.linspace(-8.0, 8.0, self.sub_points)
        weights = self._hn_log_weights(x)
        exp_x = np.exp(x)  # (sub_points,)

        G = np.zeros((n_t, n_tau))
        for j in range(n_tau):
            tau_sub = tau_grid[j] * exp_x
            G[:, j] = (np.exp(-t_f[:, None] / tau_sub[None, :]) @ weights) * dl
        return G

    def predict_Z(
        self, f: np.ndarray, r0: float, gamma: np.ndarray, tau: np.ndarray, dl: float
    ) -> np.ndarray:
        omega = 2.0 * np.pi * f
        z = r0 + np.zeros_like(f, dtype=complex)
        for i in range(len(tau)):
            if gamma[i] > 1e-8:
                z += (gamma[i] * dl) / np.power(1.0 + np.power(1j * omega * tau[i], self.alpha), self.beta)
        return z

    def predict_V_relaxation(
        self, t_array: np.ndarray, r0: float, gamma: np.ndarray, tau: np.ndarray, dl: float
    ) -> np.ndarray:
        n_t, n_tau = len(t_array), len(tau)
        x = np.linspace(-8.0, 8.0, self.sub_points)
        weights = self._hn_log_weights(x)
        exp_x = np.exp(x)

        G = np.zeros((n_t, n_tau))
        for j in range(n_tau):
            tau_sub = tau[j] * exp_x
            G[:, j] = (1.0 - np.exp(-t_array[:, None] / tau_sub[None, :])) @ weights
        return r0 + G.dot(gamma * dl)
