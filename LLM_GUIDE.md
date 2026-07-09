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

### A. `ci_drt.drt_platform.DRT_Analyzer`
This is the heart of the inversion algorithm.
* **Function**: `compute_drt_from_step(t, i_sig, v_sig, epsilon=2.5)` (n_tau is set during `DRT_Analyzer(n_tau=500)` initialization).
* **Inputs**:
  * `t` (1D numpy array): Time vector in seconds.
  * `i_sig` (1D numpy array): Current signal (Amperes). The step transition must be present in this array.
  * `v_sig` (1D numpy array): Voltage response (Volts).
* **Outputs**: Returns a Tuple `(tau_grid, gamma_eval, res_wrapper)`.
  * `tau_grid`: The $x$-axis for the DRT plot (time constants in seconds).
  * `gamma_eval`: The $y$-axis for the DRT plot (distribution $\gamma(\tau)$).
  * `res_wrapper`: An object used to reconstruct the impedance spectrum. Calling `res_wrapper.predict_Z(f)` returns the complex impedance $Z$ at frequencies `f`.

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
from ci_drt.drt_platform import DRT_Analyzer

# 1. Load Data
df = pd.read_csv("user_data.csv")
t, i_sig, v_sig = df['Time'].values, df['Current'].values, df['Voltage'].values

# 2. Analyze
analyzer = DRT_Analyzer(n_tau=500)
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
