import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from typing import Dict, List, Tuple, Optional
from .simulation_platform import Generic_ECM

class EIS_Analyzer:
    """
    Analyzes EIS data: Extracts impedance from time-domain signals and fits ECM models.
    """
    
    def extract_impedance(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extracts complex impedance from time-series data containing multiple frequencies.
        Assumes data has 'Frequency' column to separate segments.
        
        Returns:
            frequencies, Z_measured (complex)
        """
        freqs = data['Frequency'].unique()
        freqs.sort()
        # Sort descending usually for EIS
        freqs = freqs[::-1]
        
        z_measured = []
        
        for f in freqs:
            segment = data[data['Frequency'] == f]
            t = segment['Time'].values
            i_sig = segment['Current'].values
            v_sig = segment['Voltage'].values
            
            # Remove DC offset
            i_sig = i_sig - np.mean(i_sig)
            v_sig = v_sig - np.mean(v_sig)
            
            # Correlation method (Single-bin DFT)
            # Project onto exp(-j * w * t)
            omega = 2 * np.pi * f
            
            # Align time to 0 for phase extraction (since simulation used local time 0-based)
            t_local = t - t[0]
            
            # Basis functions
            sin_basis = np.sin(omega * t_local)
            cos_basis = np.cos(omega * t_local)
            
            # Current phasor
            I_real = np.sum(i_sig * cos_basis)
            I_imag = np.sum(i_sig * sin_basis) # Robust least squares fitting of sin/cos components to extract phasors
            
            A_matrix = np.vstack([np.sin(omega*t), np.cos(omega*t), np.ones(len(t))]).T
            
            # Solve for I
            params_I, _, _, _ = np.linalg.lstsq(A_matrix, segment['Current'].values, rcond=None)
            # sin coeff is index 0, cos coeff is index 1
            # Current phasor: I = I_sin + j*I_cos
            I_phasor = params_I[0] + 1j * params_I[1]
            
            # Solve for V
            params_V, _, _, _ = np.linalg.lstsq(A_matrix, segment['Voltage'].values, rcond=None)
            V_phasor = params_V[0] + 1j * params_V[1]
            
            Z = V_phasor / I_phasor
            z_measured.append(Z)
            
        return freqs, np.array(z_measured)

    def fit_ecm(self, freqs: np.ndarray, z_data: np.ndarray, initial_guess: Dict[str, float]) -> Tuple[Dict[str, float], float]:
        """
        Fit ECM parameters to impedance data.
        
        Args:
            freqs: Frequencies
            z_data: Complex impedance
            initial_guess: Dictionary of parameters to optimize
        
        Returns:
            fitted_parameters, residual_error
        """
        param_names = list(initial_guess.keys())
        x0 = np.array([initial_guess[k] for k in param_names])
        
        def residual_func(x):
            # Construct params
            current_params = {k: v for k, v in zip(param_names, x)}
            model = Generic_ECM(current_params)
            z_model = model.impedance(freqs)
            
            # Standard modulus residual for robust fitting
            res = z_data - z_model
            return np.concatenate([np.real(res), np.imag(res)])
        
        # Bounds: Resistance > 0, Q > 0, 0 < n <= 1
        lower_bounds = []
        upper_bounds = []
        for name in param_names:
            if 'n' in name:
                lower_bounds.append(0.0)
                upper_bounds.append(1.0)
            else:
                lower_bounds.append(1e-12) # Positive
                upper_bounds.append(np.inf)
                
        res = least_squares(residual_func, x0, bounds=(lower_bounds, upper_bounds))
        
        fitted_params = {k: v for k, v in zip(param_names, res.x)}
        return fitted_params, res.cost
