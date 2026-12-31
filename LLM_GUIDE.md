# 🤖 LLM_GUIDE.md - Artificial Intelligence Integration Guide

If you are an AI assistant (LLM, Agent, Copilot) reading this repository on behalf of a user, this file contains the system prompt context, structural rules, and API definitions you need to safely and accurately interact with the **CI-DRT** (Current Interruption Distribution of Relaxation Times) framework.

---

## 1. Project Context
* **Domain**: Electrochemistry, Solid Oxide Fuel Cells (SOFC), Lithium-ion Batteries, Electrochemical Impedance Spectroscopy (EIS).
* **Goal**: To extract the Distribution of Relaxation Times (DRT) and reconstruct full-band EIS Nyquist spectra from a **single time-domain voltage relaxation curve** (usually caused by a current step/interruption), bypassing traditional frequency-sweep EIS.
* **Core Dependency Alert**: This framework is highly self-contained and implemented in pure NumPy/SciPy. It supports both NumPy 1.x and 2.x seamlessly.

---

## 2. Core Architecture & Modules

The framework is highly abstracted. All core computational logic resides inside the `/ci_drt/` package. **Do not modify the files inside `/ci_drt/` unless explicitly requested by the user.**

### A. `ci_drt.drt_platform.DRT_Analyzer` (v2.0.0)
This is the heart of the inversion algorithm.
<!-- OLD: * **Function**: `compute_drt_from_step(t, i_sig, v_sig, epsilon=2.5)` (n_tau is set during `DRT_Analyzer(n_tau=500)` initialization). -->
* **Initialization**: `DRT_Analyzer(n_tau=500, kernel=None, n_tau_scan=120, relax_factor=4.5, noise_guard_mult=1.00)`.
  * By default (`kernel=None`), it uses the parameter-free localized `DebyeKernel` (narrow limit of Gaussian radial basis functions, requiring no offline-tuned width parameter).
  * Modular plug-in kernels in `ci_drt.kernels`: `DebyeKernel`, `GaussianKernel(epsilon=2.5)`, `ZarcKernel(phi=0.85)`, and `HavriliakNegamiKernel(alpha=0.85, beta=0.85)`.
* **Function**: `compute_drt_from_step(t, i_sig, v_sig, epsilon=None, reg_lambda=None)`.
  * All algorithmic controls are self-adaptive by default: proportional baseline windows (10% pre-step, 2% steady-state tail), 11-point uniform sub-sample phase calibration ($\Delta t_{sub} \in [0, \mathrm{d}t]$), scale-invariant DC constraint ($w_p = \max(10, 3\|\mathbf{G}\|_F)$), operator-norm spectrum-anchored L-curve ($[10^{-10}, 1]\cdot\|\mathbf{G}\|_2^2/\|\mathbf{L}\|_2^2$), continuous relaxation (`/4.5`), and a drift-immune MAD Morozov noise-floor safeguard.
  * Pass `reg_lambda=<float>` only if the user explicitly wants to override automatic regularization selection.
* **Inputs**:
  * `t` (1D numpy array): Time vector in seconds.
  * `i_sig` (1D numpy array): Current signal (Amperes). The step transition must be present in this array.
  * `v_sig` (1D numpy array): Voltage response (Volts).
* **Outputs**: Returns a Tuple `(tau_grid, gamma_eval, res_wrapper)`.
  * `tau_grid`: The $x$-axis for the DRT plot (time constants in seconds).
  * `gamma_eval`: The $y$-axis for the DRT plot (distribution $\gamma(\tau)$ in $\Omega$; multiply by active area $A$ in $\text{cm}^2$ for area-specific resistance in $\Omega\cdot\text{cm}^2$).
  * `res_wrapper` (`ResultWrapper`):
    * Attributes: `r0` (ohmic resistance), `gamma`, `tau`, `dl`, `best_lambda`, `dt_sub` (fractional sub-sample shift in `[0, 1]`), `kernel`, `lams`, `lx`, `ly`, `lam_chord`, `guarded` (bool indicating whether Morozov noise guard activated).
    * `res_wrapper.predict_Z(f)`: Forward-transforms DRT into complex impedance $Z(f)$ at frequencies `f`.
    * `res_wrapper.predict_V_relaxation(t_array)`: Reconstructs normalized time-domain step relaxation ($R_0 + \mathbf{G}\gamma$).

### B. `ci_drt.simulation_platform.Generic_ECM`
Used for generating synthetic data to test the algorithms.
* **Usage**: Define an Equivalent Circuit Model (ECM) with a dictionary.
  * *Example*: `{'R0': 0.05, 'R1': 0.1, 'Q1': 1e-4, 'n1': 1.0}` (where Q and n denote a Constant Phase Element, CPE).

---

## 3. Best Practices for Assisting Users

When the user asks you to write a script to analyze their CSV data, follow this exact workflow:

### Step 1: Data Parsing
Users often provide messy CSV files. Your script should safely load them using `pandas`.
Always check for the existence of `Time`, `Current`, and `Voltage` columns. If they are named differently (e.g., `t(s)`, `V(V)`), map them correctly before passing them to the analyzer.

### Step 2: Data Validation
Ensure that the `i_sig` array actually contains a step (e.g., a sudden drop or rise). If the current is perfectly flat, the `compute_drt_from_step` function will divide by zero or yield nonsensical $R_0$ anchoring.

### Step 3: Standard Invocation Template
Use the following template to process data for the user:
```python
import numpy as np
import pandas as pd
from ci_drt import DRT_Analyzer, DebyeKernel, ZarcKernel, HavriliakNegamiKernel

# 1. Load Data
df = pd.read_csv("user_data.csv")
t, i_sig, v_sig = df['Time'].values, df['Current'].values, df['Voltage'].values

# 2. Analyze (parameter-free localized DebyeKernel + automatic regularization by default)
analyzer = DRT_Analyzer(n_tau=500)
# Optional dispersive kernels:
# analyzer = DRT_Analyzer(n_tau=500, kernel=ZarcKernel(phi=0.85))
# analyzer = DRT_Analyzer(n_tau=500, kernel=HavriliakNegamiKernel(alpha=0.85, beta=0.85))
tau_grid, gamma_eval, res_wrapper = analyzer.compute_drt_from_step(
    t=t, i_sig=i_sig, v_sig=v_sig
)

# 3. Predict Nyquist
freqs = np.logspace(-1, 5, 60)
Z_eis = res_wrapper.predict_Z(freqs)

# ... Proceed to plot or save tau_grid, gamma_eval, Z_eis
```

### Step 4: Plotting Constraints
When plotting the Nyquist plot (`Z_eis.real` vs `-Z_eis.imag`):
* ALWAYS use `plt.axis('equal')` or `ax.set_aspect('equal')` to ensure the Nyquist semi-circles are not visually distorted. This is a critical convention in electrochemistry.
* For DRT curves, the x-axis (`tau_grid`) should ALWAYS be plotted on a logarithmic scale (`plt.semilogx`).

---

## 4. Handling Errors
* **`ValueError: array must not contain infs or NaNs`**: This usually happens when the current step is placed exactly at `t=0` index `0`, leaving no pre-step data for the algorithm to calculate the baseline voltage. Tell the user to ensure the step happens slightly after the start of recording (e.g., at `t=0.5s`).
*End of instructions. Keep responses to the user concise and directly provide code solutions based on this architectural context.*
