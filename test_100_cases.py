import numpy as np
import pandas as pd
import os
import sys
from scipy.ndimage import gaussian_filter1d

# Use the local release version
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
from ci_drt.drt_platform import DRT_Analyzer

def get_zarc_gamma(tau_grid, R, tau0, n):
    x = np.log(tau_grid / tau0)
    num = R * np.sin(n * np.pi)
    den = 2 * np.pi * (np.cosh(n * x) + np.cos(n * np.pi))
    return num / den

def calculate_score_zarc(tau_grid, g_inf, g_true):
    mask = (tau_grid >= 1.5e-5)
    if not np.any(mask): return 0.0
    dl = np.log10(tau_grid[1]/tau_grid[0])
    sigma = 0.05 / dl
    gi = gaussian_filter1d(g_inf, sigma)
    gt = gaussian_filter1d(g_true, sigma)
    gi_m, gt_m = gi[mask], gt[mask]
    cos_sim = np.dot(gi_m, gt_m) / (np.linalg.norm(gi_m) * np.linalg.norm(gt_m) + 1e-9)
    pk_t, pk_i = np.max(gt_m), np.max(gi_m)
    pk_err = np.abs(pk_t - pk_i) / (pk_t + 1e-9)
    return cos_sim * 80 + max(0, 20 * (1.0 - min(pk_err, 1.0)))

def run_all():
    ds_path = os.path.join(current_dir, "dataset", "benchmark_dataset")
    if not os.path.exists(ds_path):
        print(f"Error: Dataset not found at {ds_path}.")
        print("Please ensure the benchmark dataset is placed in the 'dataset/benchmark_dataset' directory.")
        return
    
    analyzer = DRT_Analyzer()
    scores = []
    
    for i in range(100):
        cid = f"case_{i}"
        
        # Load Data
        data = np.load(f"{ds_path}/time_domain/{cid}.npz")
        t, v = data['time'], data['v']
        i_sig = np.where(t < 0.001, 1.0, 0.0)
        
        # Inversion
        # We use epsilon=2.066 as in the original script
        tau_g, g_inf, wrp = analyzer.compute_drt_from_step(t, i_sig, v, epsilon=2.066)
        
        # Load Truth
        df_circ = pd.read_csv(f"{ds_path}/circuits/{cid}.csv")
        g_true_inf = np.zeros_like(tau_g)
        for _, row in df_circ.iterrows():
            g_true_inf += get_zarc_gamma(tau_g, row['r_p'], row['tau'], row['n'])
            
        score = calculate_score_zarc(tau_g, g_inf, g_true_inf)
        scores.append(score)
        print(f"{cid}: {score:.2f}")

    mean_score = np.mean(scores)
    print(f"\n✅ Release Version Mean Score: {mean_score:.2f}")

if __name__ == "__main__":
    run_all()
