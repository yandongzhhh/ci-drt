import numpy as np
from .base_kernel import BaseKernel


class DebyeKernel(BaseKernel):
    """Parameter-free localized Debye basis kernel (narrow Gaussian limit, epsilon -> inf)."""

    def build_design_matrix(
        self, t_f: np.ndarray, tau_grid: np.ndarray, dl: float
    ) -> np.ndarray:
        return np.exp(-t_f[:, None] / tau_grid[None, :]) * dl

    def predict_Z(
        self,
        f: np.ndarray,
        r0: float,
        gamma: np.ndarray,
        tau: np.ndarray,
        dl: float,
    ) -> np.ndarray:
        omega = 2.0 * np.pi * f
        nz = gamma > 1e-8
        if not np.any(nz):
            return r0 + np.zeros_like(f, dtype=complex)
        return r0 + np.sum(
            (gamma[nz] * dl)[None, :] / (1.0 + 1j * omega[:, None] * tau[nz][None, :]),
            axis=1,
        )

    def predict_V_relaxation(
        self,
        t_array: np.ndarray,
        r0: float,
        gamma: np.ndarray,
        tau: np.ndarray,
        dl: float,
    ) -> np.ndarray:
        nz = gamma > 1e-8
        if not np.any(nz):
            return np.full_like(t_array, r0, dtype=np.float64)
        G = 1.0 - np.exp(-t_array[:, None] / tau[nz][None, :])
        return r0 + G @ (gamma[nz] * dl)
