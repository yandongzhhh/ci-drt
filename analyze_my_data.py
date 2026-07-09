import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

# Import the core algorithm
from ci_drt.drt_platform import DRT_Analyzer

# =====================================================================
# 1. USER SETTINGS - Edit these lines to match your experiment!
# =====================================================================

# Path to your CSV file. It must have columns: 'Time', 'Current', 'Voltage'
DATA_FILE = "data/sample_data.csv" 

# The algorithm needs to know roughly how many time constants to search for.
# 200 is a safe default for high resolution.
N_TAU = 200 

# Regularization parameter (how smooth the curve should be). 
# If your data is very noisy, you might increase this (e.g., 1e-10).
# If your peaks are merging, you might decrease it (e.g., 1e-13).
REG_LAMBDA = 4.5e-12 


# =====================================================================
# 2. ALGORITHM - Do not change below unless you know what you're doing
# =====================================================================
def main():
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: Could not find the data file '{DATA_FILE}'.")
        print("Please check the path in the USER SETTINGS section.")
        return

    print("Loading experimental data...")
    # Read the CSV file
    df = pd.read_csv(DATA_FILE)
    
    t = df['Time'].values
    i_sig = df['Current'].values
    v_sig = df['Voltage'].values
    
    print("Running CI-DRT Inversion (this usually takes 1-5 seconds)...")
    analyzer = DRT_Analyzer(n_tau=N_TAU)
    
    try:
        # Run the core algorithm
        tau_grid, gamma_eval, res_wrapper = analyzer.compute_drt_from_step(
            t=t, 
            i_sig=i_sig, 
            v_sig=v_sig
        )
    except Exception as e:
        print(f"Error during inversion: {e}")
        print("Please ensure your data contains a clear current step (e.g., Interruption).")
        return
        
    print("Inversion Successful! Generating plots...")
    
    # Predict the Nyquist plot frequencies (e.g., 0.1Hz to 100kHz)
    f_eis = np.logspace(-1, 5, 60)
    Z_eis = res_wrapper.predict_Z(f_eis)
    
    # ----------------------- Plotting -----------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: DRT Distribution
    axes[0].semilogx(tau_grid, gamma_eval, 'b-', linewidth=2)
    axes[0].set_xlabel(r'Relaxation Time $\tau$ [s]', fontsize=12)
    axes[0].set_ylabel(r'Distribution $\gamma(\tau)$ [$\Omega$]', fontsize=12)
    axes[0].set_title('Extracted DRT Profile', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Reconstructed Nyquist Plot
    axes[1].plot(Z_eis.real, -Z_eis.imag, 'r-o', markersize=4, linewidth=1.5)
    axes[1].set_xlabel(r"Z' [$\Omega$]", fontsize=12)
    axes[1].set_ylabel(r"-Z'' [$\Omega$]", fontsize=12)
    axes[1].set_title('Reconstructed EIS (Nyquist)', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].axis('equal') # Keep aspect ratio square for Nyquist
    
    plt.tight_layout()
    
    # Save the output figure
    out_img = DATA_FILE.replace('.csv', '_results.png')
    plt.savefig(out_img, dpi=300)
    print(f"Result image saved to: {out_img}")
    
    # Save the numeric DRT data to CSV
    out_csv = DATA_FILE.replace('.csv', '_DRT.csv')
    pd.DataFrame({'Tau_s': tau_grid, 'Gamma_Ohm': gamma_eval}).to_csv(out_csv, index=False)
    print(f"DRT numeric data saved to: {out_csv}")
    
    plt.show()

if __name__ == "__main__":
    main()
