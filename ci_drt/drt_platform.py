import numpy as np
from scipy import optimize
import scipy.linalg
from typing import Tuple, Optional
from .kernels import BaseKernel, GaussianKernel

class DRT_Analyzer:
    """
    Current Interruption - Distribution of Relaxation Times (CI-DRT) Inversion Engine.
    
    This core analyzer performs time-domain deconvolution of electrochemical relaxation signals.
    Key computational features:
    - Sub-sample Phase Alignment: Computationally compensates for hardware synchronization delays.
    - L-Curve Bias Correction: Dynamically optimizes the regularization penalty for robust high-frequency tracking.
    - Modular Architecture: Natively supports arbitrary basis functions (e.g., Gaussian, Zarc kernels).
    """
    def __init__(self, n_tau: int = 500, kernel: BaseKernel = None):
        self.n_tau = n_tau
        if kernel is None:
            self.kernel = GaussianKernel(epsilon=2.5)
        else:
            self.kernel = kernel

    def _solve_nnls_weighted(self, G, b, L, area_row, area_val, reg_lambda, area_weight=40.0):
        A = np.vstack([G, np.sqrt(reg_lambda) * L, area_weight * area_row])
        b_aug = np.concatenate([b, np.zeros(self.n_tau), [area_weight * area_val]])
        sol, _ = optimize.nnls(A, b_aug)
        res = np.linalg.norm(G @ sol - b)
        reg = np.linalg.norm(L @ sol)
        return sol, res, reg

    def compute_drt_from_step(self, t: np.ndarray, i_sig: np.ndarray, v_sig: np.ndarray, epsilon: float = None):
        if epsilon is not None and hasattr(self.kernel, 'epsilon'):
            self.kernel.epsilon = epsilon
            
        # 1. Physical Anchoring
        di = np.diff(i_sig); step_idx = np.argmax(np.abs(di))
        delta_I = np.abs(i_sig[step_idx-1] - i_sig[step_idx+1])
        if delta_I < 1e-6: delta_I = 1.0
        v_pre = np.mean(v_sig[max(0, step_idx-10):step_idx])
        v_final = np.mean(v_sig[-200:])
        idx_after = np.where(t > t[step_idx])[0]
        v_post_1 = v_sig[idx_after[0]]
        dv_pol_total = np.abs(v_post_1 - v_final)
        r0_hard = np.abs(v_pre - v_post_1) / delta_I
        
        # 2. Normalization
        t_raw = t[idx_after] - t[step_idx]
        b_norm = np.abs(v_sig[idx_after] - v_final) / (dv_pol_total + 1e-12)
        dt = np.median(np.diff(t))
        tau_grid = np.logspace(np.log10(dt * 0.5), np.log10(t_raw[-1] * 5.0), self.n_tau)
        dl = np.log(tau_grid[1] / tau_grid[0])
        
        # 3. Sub-sample Phase Alignment
        idx_scan = np.unique(np.linspace(0, len(t_raw)-1, 300).astype(int))
        b_scan = b_norm[idx_scan]
        dt_subs = np.linspace(0.0, 1.0, 11) # High-resolution phase scan
        best_dt, min_res = 0.5, float('inf')
        
        L_eye = np.eye(self.n_tau); area_row = np.ones((1, self.n_tau)) * dl
        
        for dts in dt_subs:
            G_s = self.kernel.build_design_matrix(t_raw[idx_scan] + dts*dt, tau_grid, dl)
            _, res, _ = self._solve_nnls_weighted(G_s, b_scan, L_eye, area_row, 1.0, 1e-9)
            if res < min_res: min_res = res; best_dt = dts

        # 4. L-Curve Bias Correction
        G_final_scan = self.kernel.build_design_matrix(t_raw[idx_scan] + best_dt*dt, tau_grid, dl)
        L_reg = np.zeros((self.n_tau, self.n_tau))
        for i in range(1, self.n_tau - 1): L_reg[i, i-1] = 1/dl**2; L_reg[i, i] = -2/dl**2; L_reg[i, i+1] = 1/dl**2
        
        lams = np.logspace(-12, -2, 16)
        res_list, reg_list = [], []
        for l in lams:
            _, res, reg = self._solve_nnls_weighted(G_final_scan, b_scan, L_reg, area_row, 1.0, l)
            res_list.append(res); reg_list.append(reg)
            
        lx, ly = np.log10(np.array(res_list)+1e-12), np.log10(np.array(reg_list)+1e-12)
        p1, p2 = np.array([lx[0], ly[0]]), np.array([lx[-1], ly[-1]])
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        dists = [np.abs(dx * (p1[1] - ly[i]) - (p1[0] - lx[i]) * dy) for i in range(len(lams))]
        # Bias Correction: Select the inflection point and shift 1 step towards weaker regularization.
        best_idx = max(0, np.argmax(dists) - 1) 
        best_lambda = lams[best_idx]
        
        # 5. Final Inversion
        idx_full = np.unique(np.concatenate([np.arange(min(len(t_raw), 500)), np.unique(np.logspace(0, np.log10(len(t_raw)-1), 4000).astype(int))]))
        G_full = self.kernel.build_design_matrix(t_raw[idx_full] + best_dt*dt, tau_grid, dl)
        sol_norm, _, _ = self._solve_nnls_weighted(G_full, b_norm[idx_full], L_reg, area_row, 1.0, best_lambda, area_weight=60.0)
        
        gamma_final = sol_norm * (dv_pol_total / delta_I)
        
        kernel_instance = self.kernel
        class ResultWrapper:
            def __init__(self, r0, gamma, tau, dl, lam, dt_s, kernel):
                self.r0, self.gamma, self.tau, self.dl, self.best_lambda, self.dt_sub = r0, gamma, tau, dl, lam, dt_s
                self.kernel = kernel
            
            def predict_Z(self, f):
                return self.kernel.predict_Z(f, self.r0, self.gamma, self.tau, self.dl)

            def predict_V_relaxation(self, t_array):
                """Reconstruct time-domain relaxation term (R0 + G*gamma)"""
                return self.kernel.predict_V_relaxation(t_array, self.r0, self.gamma, self.tau, self.dl)

        return tau_grid, gamma_final, ResultWrapper(r0_hard, gamma_final, tau_grid, dl, best_lambda, best_dt, kernel_instance)
