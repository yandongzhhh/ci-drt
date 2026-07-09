import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

class Generic_ECM:
    """
    Generic Equivalent Circuit Model.
    Structure: R0 + (R1 // CPE1) + (R2 // CPE2) ...
    """
    def __init__(self, parameters: Dict[str, float]):
        self.parameters = parameters
        
    def impedance(self, frequencies: np.ndarray) -> np.ndarray:

        omega = 2 * np.pi * frequencies
        j = 1j
        Z = np.zeros_like(frequencies, dtype=complex)
        if 'R0' in self.parameters:
            Z += self.parameters['R0']
        i = 1
        while True:
            r_key = f'R{i}'; q_key = f'Q{i}'; n_key = f'n{i}'
            if r_key in self.parameters and q_key in self.parameters and n_key in self.parameters:
                R = self.parameters[r_key]; Q = self.parameters[q_key]; n = self.parameters[n_key]
                Z += 1.0 / (1.0/R + Q * (j * omega)**n)
                i += 1
            else:
                break
        return Z
        
    def draw_circuit(self):
        """
        Draw the equivalent circuit using schemdraw and return the drawing object.
        """
        import schemdraw
        import schemdraw.elements as elm
        
        d = schemdraw.Drawing()
        d += elm.Dot()
        if 'R0' in self.parameters:
            d += elm.Resistor().right().label(f"$R_0$")
        
        i = 1
        while True:
            r_key = f'R{i}'; q_key = f'Q{i}'; n_key = f'n{i}'
            if r_key in self.parameters:
                d += elm.Line().right().length(1.5)
                d.push()
                d += elm.Line().up().length(1.0)
                d += elm.Resistor().right().label(f"$R_{i}$")
                d += elm.Line().down().length(1.0)
                d.pop()
                d += elm.Line().down().length(1.0)
                d += elm.Capacitor().right().label(f"$CPE_{i}$")
                d += elm.Line().up().length(1.0)
                d += elm.Line().right().length(1.5)
                i += 1
            else:
                break
        d += elm.Dot()
        return d



class GeneratorBase:
    version = "base"
    description = "Base class for signal generators"

class StepSineGenerator(GeneratorBase):
    version = "1.0"
    description = "Traditional sequential step-sine sweep. High SNR, slow."
    def __init__(self, sampling_rate: float = 10000.0):
        self.sampling_rate = sampling_rate
    def generate_response(self, ecm, frequencies, amplitude_amp, bias_amp, cycles_per_freq=5, noise_level=0.0):
        full_time, full_current, full_voltage, full_freq_labels, full_true_z = [], [], [], [], []
        current_time_offset = 0.0
        Z_values = ecm.impedance(frequencies)
        for i, (f, Z) in enumerate(zip(frequencies, Z_values)):
            period = 1.0 / f; duration = period * cycles_per_freq
            total_points = max(int(duration * self.sampling_rate), 50 * cycles_per_freq)
            t_local = np.linspace(0, duration, total_points, endpoint=False)
            omega = 2 * np.pi * f
            i_ac = amplitude_amp * np.sin(omega * t_local)
            current_signal = bias_amp + i_ac
            # DC bias approximation
            total_R = sum([v for k,v in ecm.parameters.items() if k.startswith('R')])
            v_bias = total_R * bias_amp
            v_ac = np.abs(Z) * amplitude_amp * np.sin(omega * t_local + np.angle(Z))
            voltage_signal = v_bias + v_ac
            if noise_level > 0: voltage_signal += np.random.normal(0, noise_level, size=len(voltage_signal))
            full_time.append(t_local + current_time_offset); full_current.append(current_signal); full_voltage.append(voltage_signal)
            full_freq_labels.append(np.full(total_points, f)); full_true_z.append(np.full(total_points, Z))
            current_time_offset += duration
        return pd.DataFrame({'Time': np.concatenate(full_time), 'Current': np.concatenate(full_current), 'Voltage': np.concatenate(full_voltage), 'Frequency': np.concatenate(full_freq_labels), 'True_Z': np.concatenate(full_true_z)})
