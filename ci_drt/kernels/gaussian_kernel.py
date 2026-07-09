import numpy as np
from .base_kernel import BaseKernel

class GaussianKernel(BaseKernel):
    """Standard Gaussian kernel for discrete-like dispersion."""
    def __init__(self, epsilon: float = 2.5):
        self.epsilon = epsilon
        
    def build_design_matrix(self, t_f: np.ndarray, tau_grid: np.ndarray, dl: float) -> np.ndarray:
        n_t, n_tau = len(t_f), len(tau_grid)
        G = np.zeros((n_t, n_tau))
        sigma = 1 / (self.epsilon * np.sqrt(2))
        for j in range(n_tau):
            tj = tau_grid[j]
            ln_tau_sub = np.linspace(np.log(tj) - 3*sigma, np.log(tj) + 3*sigma, 11)
            weights = np.exp(-(self.epsilon * (ln_tau_sub - np.log(tj)))**2)
            weights /= (np.sum(weights) + 1e-12)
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
                z += (gamma[i] * dl) / (1 + 1j * omega * tau[i])
        return z

    def predict_V_relaxation(self, t_array: np.ndarray, r0: float, gamma: np.ndarray, tau: np.ndarray, dl: float) -> np.ndarray:
        n_t, n_tau = len(t_array), len(tau)
        G = np.zeros((n_t, n_tau))
        sigma = 1 / (self.epsilon * np.sqrt(2))
        for j in range(n_tau):
            tj = tau[j]
            ln_tau_sub = np.linspace(np.log(tj) - 3*sigma, np.log(tj) + 3*sigma, 11)
            tau_sub = np.exp(ln_tau_sub)
            weights = np.exp(-(self.epsilon * (ln_tau_sub - np.log(tj)))**2)
            weights /= np.sum(weights)
            for m in range(len(tau_sub)): 
                G[:, j] += weights[m] * (1.0 - np.exp(-t_array / tau_sub[m]))
        return r0 + G.dot(gamma * dl)
