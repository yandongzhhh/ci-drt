# CI-DRT (Current Interruption Distribution of Relaxation Times)

The **CI-DRT** framework provides an open-source inversion engine for extracting the Distribution of Relaxation Times (DRT) and reconstructing full-band impedance spectra directly from time-domain voltage relaxation signals (e.g., current interruption tests).

CI-DRT enables rapid electrochemical characterization by bypassing the sequential frequency sweeps required in traditional Electrochemical Impedance Spectroscopy (EIS). This repository contains the core algorithms and implementation templates for processing experimental relaxation data.

---

## 1. Installation

We recommend using **uv** for reproducible environment management.

**1.1 Install uv**
Follow the official documentation at [https://docs.astral.sh/uv/](https://docs.astral.sh/uv/) or execute:
- macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Windows: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

**1.2 Clone and Setup Environment**
Clone the repository and synchronize the dependencies using the provided lockfile:
```bash
<!-- OLD: git clone https://github.com/[YourUsername]/ci-drt.git -->
git clone https://github.com/yandongzhhh/ci-drt.git
cd ci-drt
uv sync
```
*Note: `uv sync` utilizes the `uv.lock` file to guarantee exact dependency versions for strict reproducibility.*

---

## 2. Data Preparation

Experimental relaxation curves from electrochemical workstations (e.g., Biologic, Gamry, Arbin) must be exported and formatted as a CSV file. The algorithm requires exactly three columns: Time, Current, and Voltage.

Format the exported `.csv` file (e.g., `my_experiment.csv`) with the following headers:
```text
Time,Current,Voltage
0.0, 1.0, 3.20
0.1, 1.0, 3.20
...
0.5, 0.0, 3.01   <-- Step transition (interruption)
0.6, 0.0, 3.05
...
```
* **Time**: Time vector in seconds (s).
* **Current**: Applied current in Amperes (A), containing the defined step.
* **Voltage**: Measured system response in Volts (V).

---

## 3. Execution

A template script (`analyze_my_data.py`) is provided for routine analysis.

1. Open `analyze_my_data.py` and assign the path of the target CSV file to the `DATA_FILE` variable:
   ```python
   # --- USER SETTINGS ---
   DATA_FILE = "data/my_experiment.csv"
   ```
2. Execute the script via the configured virtual environment:
   ```bash
   uv run python analyze_my_data.py
   ```

The script generates:
- A plot of the raw voltage relaxation curve.
- The extracted DRT distribution profile.
- The reconstructed EIS Nyquist plot.

Results are automatically saved to the source directory.

---

## 4. Advanced Usage: Modular Kernels

<!-- OLD: The CI-DRT solver implements a modular kernel architecture. While the default inversion employs a standard `GaussianKernel` (suitable for discrete time constants), highly dispersive systems (e.g., porous electrodes) may be analyzed by substituting the `ZarcKernel` to physically constrain the inversion: -->
The CI-DRT solver (v2.0.0) implements a modular kernel architecture. By default, `DRT_Analyzer` uses the parameter-free localized `DebyeKernel` (the narrow limit of Gaussian radial basis functions, requiring no offline-tuned kernel width). When a parametric dispersion model is desired, `GaussianKernel`, symmetric `ZarcKernel`, or asymmetric `HavriliakNegamiKernel` can be substituted directly:

```python
from ci_drt import DRT_Analyzer, DebyeKernel, ZarcKernel, HavriliakNegamiKernel

# Default parameter-free localized Debye basis
analyzer = DRT_Analyzer(n_tau=500)

# Or substitute a parametric dispersive kernel
analyzer_zarc = DRT_Analyzer(n_tau=500, kernel=ZarcKernel(phi=0.85))
analyzer_hn = DRT_Analyzer(n_tau=500, kernel=HavriliakNegamiKernel(alpha=0.85, beta=0.85))

# Execute inversion
tau, gamma, res = analyzer.compute_drt_from_step(t, i_sig, v_sig)
```
Custom kernels can be developed by inheriting from the `BaseKernel` class located in `ci_drt.kernels`.

---

## 5. Self-Adaptive Algorithmic Controls (v2.0.0)

<!-- OLD: The algorithm dynamically infers the sampling frequency from the input time array `t`. However, specific empirical constraints are hardcoded in `ci_drt/drt_platform.py` to ensure numerical stability. These parameters may require manual adjustment for edge cases: -->
<!-- OLD: 1. **Matrix Downsampling (`idx_full`)**: To mitigate memory overflow during Non-Negative Least Squares (NNLS) optimization, the relaxation tail is downsampled to ~4500 points. The algorithm preserves the initial 500 points for high-frequency resolution and logarithmically samples the remainder of the tail. -->
<!-- OLD: 2. **Baseline Averaging Windows (`v_pre`, `v_final`)**: The physical series resistance ($R_0$) is anchored by calculating the pre-step voltage (mean of the preceding 10 points) and the steady-state relaxed voltage (mean of the final 200 points). -->
The v2.0.0 solver in `ci_drt/drt_platform.py` removes empirical hardcoded hyperparameters and adapts automatically to arbitrary sampling rates and trace lengths:

1. **Proportional Baseline Anchoring (`v_pre`, `v_final`)**:
   Pre-step ($V_{pre}$) and steady-state ($V_{ocv}$) baselines are averaged over proportional windows (**10%** of pre-step samples and **2%** of post-step tail samples) rather than fixed sample counts.
2. **Scale-Invariant DC Constraint (`w_area`)**:
   Total DC polarization conservation is embedded directly in the NNLS objective with a Frobenius-norm-scaled weight $w_p = \max(10, 3\|\mathbf{G}\|_F)$.
3. **Spectrum-Anchored L-Curve & Morozov Noise-Floor Guard**:
   The regularization search window is anchored to the operator-norm ratio $[10^{-10}, 1]\cdot\|\mathbf{G}\|_2^2/\|\mathbf{L}\|_2^2$. From the global chord corner $\lambda_{\text{chord}}$, a continuous relaxation ($\lambda_{\text{chord}}/4.5$) is tested against a drift-immune first-difference MAD noise floor $\hat{\sigma}_n$ estimated from the 2\% tail; if the candidate residual falls below $\hat{\sigma}_n$, a Morozov safeguard raises $\lambda$ to prevent noise amplification.
4. **Two-Stage Coarse-to-Fine Inversion**:
   An 11-point uniform sub-sample phase scan ($\Delta t_{sub} \in [0, \mathrm{d}t]$) and L-curve search run on a logarithmically subsampled coarse grid ($M_{\text{scan}} \approx 340$, $N_{\text{scan}} = 120$), followed by the high-resolution NNLS solve ($M_{\text{full}} \approx 4500$, $N = 500$) with $\lambda_{\text{final}} = \lambda_{\text{scan}}(M_{\text{full}}/M_{\text{scan}})(N_{\text{scan}}/N)$.

---

## 6. AI Assistant / LLM Integration

For users employing AI coding assistants (e.g., ChatGPT, Claude, GitHub Copilot) to develop custom data pipelines based on this framework, we provide a dedicated **`LLM_GUIDE.md`**. Including the contents of this document in your LLM prompt supplies the model with the necessary architectural context, API conventions, and physical constraints required to generate robust integration code.

---

## 7. Demonstration

### Quick Start (Simulated Case)
A built-in simulated dataset is provided to verify the installation and execution environment:
```bash
uv run python examples/run_example.py
```
This command performs CI-DRT inversion on synthetic data, displaying the resulting DRT profile and Nyquist plot to confirm algorithmic functionality.

### 100-Case Benchmark Dataset
To reproduce the large-scale validation results presented in our publication (`test_100_cases.py`), you must acquire the 1.5GB benchmark dataset hosted on Zenodo:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21276234.svg)](https://doi.org/10.5281/zenodo.21276234)

1. Download the benchmark dataset archive from the Zenodo link above.
2. Extract the contents so that the data resides in `dataset/benchmark_dataset/` within this repository.
3. Execute the validation suite:
   ```bash
   uv run python test_100_cases.py
   ```

---

## Citation
If you utilize this framework in your research, please cite:
[Citation to be updated upon publication]
