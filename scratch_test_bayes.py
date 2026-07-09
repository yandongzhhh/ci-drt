import numpy as np
import matplotlib.pyplot as plt
from bayes_drt2.inversion import Inverter

n_tau = 200
epsilon = 2.066
tau_grid = np.logspace(-4, 2, n_tau)
gamma_final = np.exp(-(np.log(tau_grid) - np.log(0.1))**2 / 2) # mock data
gamma_final = gamma_final / np.sum(gamma_final) * 1.0 # sum to 1 ohm

inv = Inverter(basis_freq=1/(2*np.pi*tau_grid))
inv.distributions['DRT'].update({'tau': tau_grid, 'epsilon': epsilon})
inv.distribution_fits['DRT'] = {'mu': gamma_final, 'coef': gamma_final}
inv.fit_type = 'ridge'
inv.frequencies = np.arange(10)
for attr in ['R_inf', 'L_ser', 'inductance', 'R_ser', 'capacitance']: 
    setattr(inv, attr, 0.0)

gamma_eval = inv.predict_distribution(tau=tau_grid)
freqs = np.logspace(-2, 4, 30)
z_bayes = inv.predict_Z(freqs)

# Pure numpy implementation:
# 1. DRT evaluation (RBF matrix)
# bayes-drt2 uses radial basis functions: Phi_m(ln tau) = exp(- (epsilon * (ln tau - ln tau_m))^2 )
ln_tau = np.log(tau_grid)
Phi = np.exp(-(epsilon * (ln_tau[:, None] - ln_tau[None, :]))**2)
gamma_eval_np = Phi @ gamma_final

# 2. Z prediction (discrete integration)
# Actually, bayes_drt2 might just do the analytical integral of the RBF, 
# OR it does a high-density discrete sum. Let's try discrete sum first.
# Z_RC(f) = sum_k gamma_eval(tau_k) * (1 / (1 + j w tau_k)) * d(ln_tau) ? No, gamma_final are the coefficients.
# Z = A @ gamma_final, where A is the RBF integrated in freq domain.
# Since calculating the exact Voigt/RBF frequency domain is complex, 
# let's just dense sample tau to 1000 points, evaluate gamma_eval_np, and do a simple Riemann sum.
ln_tau_dense = np.linspace(ln_tau[0]-2, ln_tau[-1]+2, 1000)
tau_dense = np.exp(ln_tau_dense)
Phi_dense = np.exp(-(epsilon * (ln_tau_dense[:, None] - ln_tau[None, :]))**2)
gamma_dense = Phi_dense @ gamma_final
d_ln_tau = ln_tau_dense[1] - ln_tau_dense[0]

w = 2 * np.pi * freqs
Z_np_dense = np.zeros(len(freqs), dtype=complex)
for i, ww in enumerate(w):
    Z_np_dense[i] = np.sum(gamma_dense / (1 + 1j * ww * tau_dense)) * d_ln_tau

print("Gamma diff max:", np.max(np.abs(gamma_eval - gamma_eval_np)))
print("Z diff max:", np.max(np.abs(z_bayes - Z_np_dense)))
