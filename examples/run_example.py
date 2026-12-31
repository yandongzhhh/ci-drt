import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

# Add parent directory to path to import ci_drt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ci_drt import DRT_Analyzer, DebyeKernel, GaussianKernel, ZarcKernel, HavriliakNegamiKernel
from ci_drt.simulation_platform import Generic_ECM, StepSineGenerator

def main():
    # 1. Generate simulated step relaxation data
    print("Generating simulated relaxation data...")
    # Generate a simple 3-RC circuit (discrete components)
    params = {
        'R0': 0.05,
        'R1': 0.1, 'Q1': 1e-4, 'n1': 1.0,  # HF: 1.59 kHz
        'R2': 0.2, 'Q2': 1e-2, 'n2': 1.0,  # MF: 15.9 Hz
        'R3': 0.3, 'Q3': 1.0,  'n3': 1.0   # LF: 0.159 Hz
    }
    model = Generic_ECM(params)
    
    duration = 5.0
    fs = 100000  # 100 kHz
    n_points = int(duration * fs)
    t = np.linspace(0, duration, n_points, endpoint=False)
    
    # Current step: from 1A to 0A at t=0.5s
    step_idx = int(0.5 * fs)
    i_sig = np.zeros(n_points)
    i_sig[:step_idx] = 1.0 # 1A before interruption, 0A after
    
    # Calculate exact voltage relaxation
    v_sig = np.zeros(n_points)
    R_tot = params['R0'] + params['R1'] + params['R2'] + params['R3']
    v_sig[:step_idx] = 1.0 * R_tot
    
    t_after = t[step_idx:] - t[step_idx]
    v_after = np.zeros_like(t_after)
    for i in range(1, 4):
        tau = params[f'R{i}'] * params[f'Q{i}']
        v_after += params[f'R{i}'] * 1.0 * np.exp(-t_after / tau)
    v_sig[step_idx:] = v_after
    
    # Add noise
    v_sig += np.random.normal(0, 5e-4, size=n_points) # 50 dB SNR
    
    # 2. Run CI-DRT Inversion
    print("Running CI-DRT inversion...")
    
    # Initialize Analyzer. By default (v2.0.0), it uses the parameter-free DebyeKernel
    # with autonomous spectrum-anchored L-curve + Morozov noise-floor regularization.
    # For parametric dispersive models, plug in ZarcKernel or HavriliakNegamiKernel:
    # analyzer = DRT_Analyzer(n_tau=500, kernel=ZarcKernel(phi=0.85))
    # analyzer = DRT_Analyzer(n_tau=500, kernel=HavriliakNegamiKernel(alpha=0.85, beta=0.85))

    analyzer = DRT_Analyzer(n_tau=500)
    tau_grid, gamma_eval, res_wrapper = analyzer.compute_drt_from_step(
        t=t, 
        i_sig=i_sig, 
        v_sig=v_sig
    )
    
    # 3. Plot Results
    print("Plotting results...")
    plt.figure(figsize=(8, 5))
    plt.semilogx(tau_grid, gamma_eval, 'r-', linewidth=2, label='CI-DRT Extracted')
    
    # Plot true peaks
    for i in range(1, 4):
        tau_true = params[f'R{i}'] * params[f'Q{i}']
        plt.axvline(tau_true, color='k', linestyle='--', alpha=0.5, 
                    label='True $\\tau$' if i == 1 else "")
    
    plt.xlabel('Relaxation Time $\\tau$ [s]')
    plt.ylabel(r'Distribution $\gamma(\tau)$ [$\Omega$]')
    plt.title('CI-DRT Extraction from Step Relaxation')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    out_path = os.path.join(os.path.dirname(__file__), 'example_drt.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Done! Plot saved to {out_path}")

if __name__ == "__main__":
    main()
