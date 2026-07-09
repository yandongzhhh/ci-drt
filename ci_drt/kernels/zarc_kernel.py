import numpy as np
from .base_kernel import BaseKernel

class ZarcKernel(BaseKernel):
    """Zarc kernel for handling highly dispersive RC elements."""
    def __init__(self, phi: float = 0.85, sub_points: int = 200):
        self.phi = phi
        self.sub_points = sub_points
        
    def build_design_matrix(self, t_f: np.ndarray, tau_grid: np.ndarray, dl: float) -> np.ndarray:
        n_t, n_tau = len(t_f), len(tau_grid)
        G = np.zeros((n_t, n_tau))
        sin_phi_pi = np.sin(self.phi * np.pi)
        cos_phi_pi = np.cos(self.phi * np.pi)
        
        for j in range(n_tau):
            tj = tau_grid[j]
            ln_tau_sub = np.linspace(np.log(tj) - 8, np.log(tj) + 8, self.sub_points)
            x = ln_tau_sub - np.log(tj)
            den = np.cosh(self.phi * x) + cos_phi_pi + 1e-12
            weights = sin_phi_pi / (2 * np.pi * den)
            dx = ln_tau_sub[1] - ln_tau_sub[0]
            weights = weights * dx
            
            kernel_resp = np.zeros(n_t)
            for m in range(len(ln_tau_sub)):
                kernel_resp += weights[m] * np.exp(-t_f / np.exp(ln_tau_sub[m]))
            
            G[:, j] = kernel_resp * dl
        return G

    def predict_Z(self, f: np.ndarray, r0: float, gamma: np.ndarray, tau: np.ndarray, dl: float) -> np.ndarray:
        omega = 2 * np.pi * f
        z = r0 + np.zeros_like(f, dtype=complex)
        for i in range(len(tau)):
            if gamma[i] > 1e-8:
                z += (gamma[i] * dl) / (1 + (1j * omega * tau[i])**self.phi)
        return z

    def predict_V_relaxation(self, t_array: np.ndarray, r0: float, gamma: np.ndarray, tau: np.ndarray, dl: float) -> np.ndarray:
        n_t, n_tau = len(t_array), len(tau)
        G = np.zeros((n_t, n_tau))
        sin_phi_pi = np.sin(self.phi * np.pi)
        cos_phi_pi = np.cos(self.phi * np.pi)
        
        for j in range(n_tau):
            tj = tau[j]
            ln_tau_sub = np.linspace(np.log(tj) - 8, np.log(tj) + 8, self.sub_points)
            x = ln_tau_sub - np.log(tj)
            den = np.cosh(self.phi * x) + cos_phi_pi + 1e-12
            weights = sin_phi_pi / (2 * np.pi * den)
            dx = ln_tau_sub[1] - ln_tau_sub[0]
            weights = weights * dx
            
            for m in range(len(ln_tau_sub)):
                G[:, j] += weights[m] * (1.0 - np.exp(-t_array / np.exp(ln_tau_sub[m])))
        return r0 + G.dot(gamma * dl)
