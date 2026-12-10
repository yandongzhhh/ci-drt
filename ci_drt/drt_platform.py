from typing import Optional, Tuple

import numpy as np
from scipy import linalg, optimize

from .kernels import BaseKernel, DebyeKernel


def _second_diff_matrix(n_tau: int, dl: float) -> np.ndarray:
    """Construct second-order discrete curvature regularization matrix L."""
    L = np.zeros((n_tau, n_tau), dtype=np.float64)
    inv_dl2 = 1.0 / (dl ** 2)
    idx = np.arange(1, n_tau - 1)
    L[idx, idx - 1] = inv_dl2
    L[idx, idx] = -2.0 * inv_dl2
    L[idx, idx + 1] = inv_dl2
    return L


def _estimate_noise_std_robust(y: np.ndarray) -> float:
    """Drift-immune noise standard deviation estimator from first differences (MAD)."""
    if len(y) < 4:
        return 0.0
    dy = np.diff(y)
    mad = float(np.median(np.abs(dy - np.median(dy))))
    return (mad / 0.67448975) / np.sqrt(2.0)


class ResultWrapper:
    """Container for CI-DRT inversion results and forward EIS/voltage transforms."""

    def __init__(
        self,
        r0: float,
        gamma: np.ndarray,
        tau: np.ndarray,
        dl: float,
        best_lambda: float,
        dt_sub: float,
        kernel: BaseKernel,
        lams: np.ndarray,
        lx: np.ndarray,
        ly: np.ndarray,
        lam_chord: float,
        guarded: bool,
    ):
        self.r0 = r0
        self.gamma = gamma
        self.tau = tau
        self.dl = dl
        self.best_lambda = best_lambda
        self.dt_sub = dt_sub
        self.kernel = kernel
        self.lams = lams
        self.lx = lx
        self.ly = ly
        self.lam_chord = lam_chord
        self.guarded = guarded

    def predict_Z(self, f: np.ndarray) -> np.ndarray:
        """Forward-transform DRT into complex impedance Z(f)."""
        return self.kernel.predict_Z(f, self.r0, self.gamma, self.tau, self.dl)

    def predict_V_relaxation(self, t_array: np.ndarray) -> np.ndarray:
        """Reconstruct normalized time-domain step relaxation (R0 + G*gamma)."""
        return self.kernel.predict_V_relaxation(
            t_array, self.r0, self.gamma, self.tau, self.dl
        )


class DRT_Analyzer:
    """Current Interruption - Distribution of Relaxation Times (CI-DRT) Inversion Engine.

    Core computational features:
    - Parameter-free localized Debye basis by default (narrow Gaussian limit), with a
      modular kernel interface supporting Gaussian, Zarc, and Havriliak-Negami kernels.
    - Proportional pre-step (10%) and steady-state tail (2%) baseline anchoring.
    - Sub-sample phase calibration compensating asynchronous switching jitter.
    - Scale-invariant DC polarization energy anchor (w_p = 3 * ||G||_F).
    - Operator-norm spectrum-anchored L-curve regularization with continuous relaxation
      and a drift-immune Morozov discrepancy noise-floor safeguard.
    """

    def __init__(
        self,
        n_tau: int = 500,
        kernel: Optional[BaseKernel] = None,
        n_tau_scan: int = 120,
        relax_factor: float = 4.5,
        noise_guard_mult: float = 1.00,
    ):
        self.n_tau = int(n_tau)
        self.kernel = DebyeKernel() if kernel is None else kernel
        self.n_tau_scan = int(n_tau_scan)
        self.relax_factor = float(relax_factor)
        self.noise_guard_mult = float(noise_guard_mult)

    @staticmethod
    def _solve_nnls_scale_inv(
        G: np.ndarray, b: np.ndarray, L: np.ndarray, area_row: np.ndarray, lam: float
    ) -> Tuple[np.ndarray, float, float]:
        n_tau = G.shape[1]
        w_area = max(10.0, 3.0 * float(np.linalg.norm(G, "fro")))
        A = np.vstack([G, np.sqrt(lam) * L, w_area * area_row])
        b_aug = np.concatenate([b, np.zeros(n_tau), [w_area]])
        sol, _ = optimize.nnls(A, b_aug)
        res = float(np.linalg.norm(G @ sol - b))
        reg = float(np.linalg.norm(L @ sol))
        return sol, res, reg

    def compute_drt_from_step(
        self,
        t: np.ndarray,
        i_sig: np.ndarray,
        v_sig: np.ndarray,
        epsilon: Optional[float] = None,
        reg_lambda: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, ResultWrapper]:
        """Invert a single current-interruption voltage relaxation transient into DRT."""
        if epsilon is not None and hasattr(self.kernel, "epsilon"):
            self.kernel.epsilon = epsilon

        # 1. Proportional Physical Anchoring & Robust Noise Floor Estimation
        di = np.diff(i_sig)
        step_idx = int(np.argmax(np.abs(di)))
        delta_I = abs(i_sig[step_idx - 1] - i_sig[step_idx + 1])
        if delta_I < 1e-6:
            delta_I = 1.0

        n_pre_win = max(1, min(step_idx, max(5, int(0.10 * step_idx))))
        v_pre = float(np.mean(v_sig[step_idx - n_pre_win : step_idx]))

        idx_after = np.where(t > t[step_idx])[0]
        n_post = len(idx_after)
        n_tail_win = max(10, min(1000, int(0.02 * n_post)))
        v_tail = v_sig[idx_after[-n_tail_win:]]
        v_final = float(np.mean(v_tail))

        v_post_1 = float(v_sig[idx_after[0]])
        dv_pol_total = abs(v_post_1 - v_final)
        r0_hard = abs(v_pre - v_post_1) / delta_I

        sigma_v = _estimate_noise_std_robust(v_tail)
        sigma_b = sigma_v / (dv_pol_total + 1e-12)

        t_raw = t[idx_after] - t[step_idx]
        b_norm = np.abs(v_sig[idx_after] - v_final) / (dv_pol_total + 1e-12)
        dt = float(np.median(np.diff(t)))

        idx_scan = np.unique(
            np.concatenate(
                [
                    np.arange(min(n_post, 60)),
                    np.unique(
                        np.logspace(0, np.log10(max(1, n_post - 1)), 280).astype(int)
                    ),
                ]
            )
        )
        t_scan_base = t_raw[idx_scan]
        b_scan = b_norm[idx_scan]
        n_scan = len(b_scan)

        n_tau_s = min(self.n_tau_scan, self.n_tau)
        tau_scan = np.logspace(np.log10(dt * 0.5), np.log10(t_raw[-1] * 5.0), n_tau_s)
        dl_scan = float(np.log(tau_scan[1] / tau_scan[0]))
        L_eye_s = np.eye(n_tau_s)
        L_reg_s = _second_diff_matrix(n_tau_s, dl_scan)
        area_s = np.ones((1, n_tau_s)) * dl_scan

        # 2. Sub-sample Phase Alignment
        best_dt, min_res = 0.5, float("inf")
        for dts in np.linspace(0.0, 1.0, 11):
            G_p = self.kernel.build_design_matrix(
                t_scan_base + dts * dt, tau_scan, dl_scan
            )
            _, res_p, _ = self._solve_nnls_scale_inv(G_p, b_scan, L_eye_s, area_s, 1e-9)
            if res_p < min_res:
                min_res = res_p
                best_dt = float(dts)

        # 3. Spectrum-Anchored L-Curve & Morozov Noise-Floor Safeguard
        G_scan = self.kernel.build_design_matrix(
            t_scan_base + best_dt * dt, tau_scan, dl_scan
        )
        g_norm2 = float(linalg.svdvals(G_scan)[0] ** 2)
        l_norm2 = float(linalg.svdvals(L_reg_s)[0] ** 2)
        lam_scale = max(g_norm2 / max(l_norm2, 1e-12), 1e-12)

        lam_max = lam_scale * 1.0
        lam_min = lam_scale * 1e-10
        lams_scan = np.logspace(np.log10(lam_min), np.log10(lam_max), 25)

        res_list, reg_list = [], []
        for lam in lams_scan:
            _, r_val, reg_val = self._solve_nnls_scale_inv(
                G_scan, b_scan, L_reg_s, area_s, float(lam)
            )
            res_list.append(r_val)
            reg_list.append(reg_val)

        lx = np.log10(np.array(res_list) + 1e-12)
        ly = np.log10(np.array(reg_list) + 1e-12)
        p1, p2 = np.array([lx[0], ly[0]]), np.array([lx[-1], ly[-1]])
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        dists = np.abs(dx * (p1[1] - ly) - (p1[0] - lx) * dy)
        lam_chord = float(lams_scan[int(np.argmax(dists))])

        guarded = False
        if reg_lambda is None:
            lam_cand = max(lam_min, lam_chord / self.relax_factor)
            _, r_cand, _ = self._solve_nnls_scale_inv(
                G_scan, b_scan, L_reg_s, area_s, lam_cand
            )
            rmse_cand = r_cand / np.sqrt(n_scan)
            if sigma_b > 1e-5 and rmse_cand < self.noise_guard_mult * sigma_b:
                guarded = True
                rmses = np.array(res_list) / np.sqrt(n_scan)
                safe_idxs = np.where(
                    (lams_scan >= lam_cand) & (rmses >= self.noise_guard_mult * sigma_b)
                )[0]
                best_lam_scan = (
                    float(lams_scan[safe_idxs[0]]) if len(safe_idxs) > 0 else lam_chord
                )
            else:
                best_lam_scan = lam_cand
        else:
            best_lam_scan = float(reg_lambda)

        # 4. Final High-Resolution Inversion
        tau_full = np.logspace(np.log10(dt * 0.5), np.log10(t_raw[-1] * 5.0), self.n_tau)
        dl_full = float(np.log(tau_full[1] / tau_full[0]))
        L_reg_f = _second_diff_matrix(self.n_tau, dl_full)
        area_f = np.ones((1, self.n_tau)) * dl_full

        idx_full = np.unique(
            np.concatenate(
                [
                    np.arange(min(n_post, 500)),
                    np.unique(
                        np.logspace(0, np.log10(max(1, n_post - 1)), 4000).astype(int)
                    ),
                ]
            )
        )
        scale_factor = (len(idx_full) / len(idx_scan)) * (n_tau_s / self.n_tau)
        lam_final = (
            best_lam_scan * scale_factor if reg_lambda is None else float(reg_lambda)
        )

        G_full = self.kernel.build_design_matrix(
            t_raw[idx_full] + best_dt * dt, tau_full, dl_full
        )
        sol_norm, _, _ = self._solve_nnls_scale_inv(
            G_full, b_norm[idx_full], L_reg_f, area_f, lam_final
        )
        gamma_final = sol_norm * (dv_pol_total / delta_I)

        wrapper = ResultWrapper(
            r0=r0_hard,
            gamma=gamma_final,
            tau=tau_full,
            dl=dl_full,
            best_lambda=lam_final,
            dt_sub=best_dt,
            kernel=self.kernel,
            lams=lams_scan * scale_factor,
            lx=lx,
            ly=ly,
            lam_chord=lam_chord * scale_factor,
            guarded=guarded,
        )
        return tau_full, gamma_final, wrapper
