import numpy as np

class BaseKernel:
    """Base class for DRT dispersion kernels."""
    def build_design_matrix(self, t_f: np.ndarray, tau_grid: np.ndarray, dl: float) -> np.ndarray:
        raise NotImplementedError
        
    def predict_Z(self, f: np.ndarray, r0: float, gamma: np.ndarray, tau: np.ndarray, dl: float) -> np.ndarray:
        raise NotImplementedError

    def predict_V_relaxation(self, t_array: np.ndarray, r0: float, gamma: np.ndarray, tau: np.ndarray, dl: float) -> np.ndarray:
        raise NotImplementedError
