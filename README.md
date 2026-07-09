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
git clone https://github.com/[YourUsername]/ci-drt.git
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

The CI-DRT solver implements a modular kernel architecture. While the default inversion employs a standard `GaussianKernel` (suitable for discrete time constants), highly dispersive systems (e.g., porous electrodes) may be analyzed by substituting the `ZarcKernel` to physically constrain the inversion:

```python
from ci_drt import DRT_Analyzer, ZarcKernel

# Initialize with a custom Zarc kernel (phi governs dispersion width)
my_kernel = ZarcKernel(phi=0.85)
analyzer = DRT_Analyzer(n_tau=500, kernel=my_kernel)

# Execute inversion
tau, gamma, res = analyzer.compute_drt_from_step(t, i_sig, v_sig)
```
Custom kernels can be developed by inheriting from the `BaseKernel` class located in `ci_drt.kernels`.

---

## 5. Algorithmic Parameters and Edge Cases

The algorithm dynamically infers the sampling frequency from the input time array `t`. However, specific empirical constraints are hardcoded in `ci_drt/drt_platform.py` to ensure numerical stability. These parameters may require manual adjustment for edge cases:

1. **Matrix Downsampling (`idx_full`)**: 
   To mitigate memory overflow during Non-Negative Least Squares (NNLS) optimization, the relaxation tail is downsampled to ~4500 points. The algorithm preserves the initial 500 points for high-frequency resolution and logarithmically samples the remainder of the tail.
   * *Adjustment*: For extremely high sampling rates where the critical high-frequency transient exceeds 500 points, the threshold parameter in `idx_full` may be increased.

2. **Baseline Averaging Windows (`v_pre`, `v_final`)**: 
   The physical series resistance ($R_0$) is anchored by calculating the pre-step voltage (mean of the preceding 10 points) and the steady-state relaxed voltage (mean of the final 200 points).
   * *Adjustment*: If the pre-step baseline exhibits high noise, increase the 10-point averaging window. If the test concludes prematurely before reaching a steady state, reduce the `-200:` index slice to align with the valid plateau region.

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
