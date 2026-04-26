#!/usr/bin/env python3
"""
Resonance Frequency Prediction and Verification
================================================

Based on the discovery that 13.5Hz is a critical frequency (likely due to
resonance with MS component tau_facil = 85ms), we systematically predict
and test other potential resonance frequencies.

Theoretical predictions:
-----------------------
Each synaptic time constant could create a resonance when the input period
matches the time constant.

f_resonance = 1000 / tau (Hz, with tau in ms)

Predicted resonances:
1. DD: tau_rec=248ms → 4.0Hz (Theta low)
2. DD: tau_facil=133ms → 7.5Hz (Theta high)  
3. SuM: tau_rec=350ms → 2.9Hz (Delta)
4. SuM: tau_facil=45ms → 22.2Hz (Beta high)
5. MS: tau_rec=180ms → 5.6Hz (Theta)
6. MS: tau_facil=85ms → 11.8Hz (Alpha/Beta border) ← close to 13.5Hz!
7. MC: tau_rec=480ms → 2.1Hz (Delta)
8. MC: tau_facil=25ms → 40Hz (Gamma high)
9. MD: tau_rec=3977ms → 0.25Hz (very slow)
10. MD: tau_facil=27ms → 37Hz (Gamma)
11. Lateral inh: decay=10ms → 100Hz (too fast)

We will test: 2-45Hz range in strategic steps to capture all predicted peaks.
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - works in any environment

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.gridspec as gridspec
from scipy.signal import find_peaks

print("="*70)
print("RESONANCE FREQUENCY PREDICTION & VERIFICATION")
print("="*70)

# ============================================================================
# SYNAPSE CLASSES (complete implementation)
# ============================================================================

class TsodyksMarkramSynapse:
    """Complete TM synapse."""
    
    def __init__(self, tau_rec, tau_facil, U, name="synapse"):
        self.tau_rec = float(tau_rec)
        self.tau_facil = float(tau_facil)
        self.U = float(U)
        self.name = name
        self.reset()
        
    def reset(self):
        self.x = 1.0
        self.u = self.U
        self.last_time = 0.0
    
    def stimulate(self, time):
        dt = time - self.last_time
        if dt > 0:
            self.x = 1 - (1 - self.x) * np.exp(-dt / self.tau_rec)
            self.u = self.U + (self.u - self.U) * np.exp(-dt / self.tau_facil)
        
        response = self.u * self.x
        self.x = self.x * (1 - self.u)
        self.u = self.u + self.U * (1 - self.u)
        self.last_time = time
        return response
    
    def get_current(self, spike_occurred, current_time, dt):
        if spike_occurred:
            return self.stimulate(current_time)
        else:
            if current_time > self.last_time:
                dt_since = current_time - self.last_time
                self.x = 1 - (1 - self.x) * np.exp(-dt_since / self.tau_rec)
                self.u = self.U + (self.u - self.U) * np.exp(-dt_since / self.tau_facil)
            return 0.0


class DecomposedPDSynapse:
    """3-component PD."""
    
    def __init__(self, frequency):
        self.frequency = frequency
        self.components = {
            'SuM': TsodyksMarkramSynapse(350.0, 45.0, 0.28, "SuM"),
            'MS': TsodyksMarkramSynapse(180.0, 85.0, 0.18, "MS"),
            'MC': TsodyksMarkramSynapse(480.0, 25.0, 0.38, "MC")
        }
        self.weights = self.get_frequency_weights(frequency)
        
    def get_frequency_weights(self, frequency):
        weights = {}
        weights['SuM'] = np.exp(-((frequency - 8)**2) / (2 * 5**2))
        weights['MS'] = 0.2 + 0.8 * (1 / (1 + np.exp(-(frequency - 25) / 5)))
        weights['MC'] = 0.3 + 0.7 * min(frequency / 40, 1.0)
        total = sum(weights.values())
        for key in weights:
            weights[key] /= total
        return weights
    
    def reset(self):
        for comp in self.components.values():
            comp.reset()
    
    def get_current(self, spike_occurred, current_time, dt):
        if spike_occurred:
            response = 0.0
            for comp_name, synapse in self.components.items():
                comp_response = synapse.stimulate(current_time)
                response += self.weights[comp_name] * comp_response
            return response
        else:
            for synapse in self.components.values():
                if current_time > synapse.last_time:
                    dt_since = current_time - synapse.last_time
                    synapse.x = 1 - (1 - synapse.x) * np.exp(-dt_since / synapse.tau_rec)
                    synapse.u = synapse.U + (synapse.u - synapse.U) * np.exp(-dt_since / synapse.tau_facil)
            return 0.0


class LateralInhibition:
    """Shunting lateral inhibition."""
    
    def __init__(self, frequency):
        self.decay_time = 10.0
        self.delay = 0.8
        self.strength = 0.3 + 0.2 * (frequency / 40.0)
        self.shunting_factor = 2.0
        
    def get_inhibition(self, recent_activity):
        if len(recent_activity) == 0:
            return 0.0
        return self.strength * np.mean(recent_activity)


class GranuleCellPopulation:
    """GC population."""
    
    def __init__(self, n_cells=1000, input_probability=0.1, frequency=20):
        self.n_cells = n_cells
        self.frequency = frequency
        
        self.V_rest = -70.0
        self.V_thresh = -50.0
        self.tau_m = 20.0
        self.refractory_period = 2.0
        
        self.V = np.full(n_cells, self.V_rest)
        self.last_spike_time = np.full(n_cells, -1000.0)
        self.spike_counts = np.zeros(n_cells)
        
        self.connects_DD = np.random.random(n_cells) < input_probability
        self.connects_MD = np.random.random(n_cells) < input_probability
        self.connects_PD = np.random.random(n_cells) < input_probability * 0.5
        
        self.weights_DD = np.random.lognormal(0, 0.3, n_cells) * self.connects_DD
        self.weights_MD = np.random.lognormal(0, 0.3, n_cells) * self.connects_MD
        self.weights_PD = np.random.lognormal(0, 0.3, n_cells) * self.connects_PD
        
        self.synapses_DD = [TsodyksMarkramSynapse(248, 133, 0.20, f"DD_{i}") 
                           for i in range(n_cells)]
        self.synapses_MD = [TsodyksMarkramSynapse(3977, 27, 0.30, f"MD_{i}") 
                           for i in range(n_cells)]
        self.synapses_PD = [DecomposedPDSynapse(frequency) 
                           for i in range(n_cells)]
        
    def update(self, synaptic_inputs, dt, current_time, inhibitory_input=0.0):
        refractory = (current_time - self.last_spike_time) < self.refractory_period
        leak = -(self.V - self.V_rest) / self.tau_m
        dV = (leak + synaptic_inputs * 50.0 - inhibitory_input) * dt
        self.V += dV
        spiked = (self.V >= self.V_thresh) & ~refractory
        self.V[spiked] = self.V_rest
        self.last_spike_time[spiked] = current_time
        self.spike_counts[spiked] += 1
        return spiked
    
    def reset(self):
        self.V = np.full(self.n_cells, self.V_rest)
        self.last_spike_time = np.full(self.n_cells, -1000.0)
        self.spike_counts = np.zeros(self.n_cells)
        for i in range(self.n_cells):
            self.synapses_DD[i].reset()
            self.synapses_MD[i].reset()
            self.synapses_PD[i].reset()


class DetailedDGNetwork:
    """Network for resonance testing."""
    
    def __init__(self, n_granule_cells=1000, frequency=20, input_probability=0.1):
        self.n_gc = n_granule_cells
        self.frequency = frequency
        self.population = GranuleCellPopulation(n_granule_cells, input_probability, frequency)
        self.lateral_inhibition = LateralInhibition(frequency)
    
    def simulate_pattern(self, pattern, duration=500, dt=1.0):
        """Quick simulation for CV measurement."""
        self.population.reset()
        
        spike_times = []
        active_cells = set()
        dd_activity_buffer = []
        
        input_schedule = self._create_input_schedule(pattern, duration, dt)
        
        for step, t in enumerate(np.arange(0, duration, dt)):
            synaptic_inputs = np.zeros(self.population.n_cells)
            
            if 'DD' in input_schedule and step in input_schedule['DD']:
                for i in range(self.population.n_cells):
                    if self.population.connects_DD[i]:
                        current = self.population.synapses_DD[i].get_current(True, t, dt)
                        synaptic_inputs[i] += current * self.population.weights_DD[i]
                        dd_activity_buffer.append(current * self.population.weights_DD[i])
            
            if 'MD' in input_schedule and step in input_schedule['MD']:
                for i in range(self.population.n_cells):
                    if self.population.connects_MD[i]:
                        current = self.population.synapses_MD[i].get_current(True, t, dt)
                        synaptic_inputs[i] += current * self.population.weights_MD[i]
            
            if 'PD' in input_schedule and step in input_schedule['PD']:
                for i in range(self.population.n_cells):
                    if self.population.connects_PD[i]:
                        current = self.population.synapses_PD[i].get_current(True, t, dt)
                        synaptic_inputs[i] += current * self.population.weights_PD[i]
            
            for i in range(self.population.n_cells):
                if self.population.connects_DD[i]:
                    self.population.synapses_DD[i].get_current(False, t, dt)
                if self.population.connects_MD[i]:
                    self.population.synapses_MD[i].get_current(False, t, dt)
                if self.population.connects_PD[i]:
                    self.population.synapses_PD[i].get_current(False, t, dt)
            
            lateral_inh = self.lateral_inhibition.get_inhibition(dd_activity_buffer[-100:])
            gc_spiked = self.population.update(synaptic_inputs, dt, t, lateral_inh)
            
            if gc_spiked.any():
                for idx in np.where(gc_spiked)[0]:
                    spike_times.append((t, idx))
                    active_cells.add(idx)
        
        return {
            'spike_times': spike_times,
            'n_active': len(active_cells)
        }
    
    def _create_input_schedule(self, pattern, duration, dt):
        schedule = {}
        for pathway in ['DD', 'MD', 'PD']:
            if pathway in pattern:
                times = pattern[pathway]
                steps = [int(t / dt) for t in times if t < duration]
                schedule[pathway] = set(steps)
        return schedule


def generate_pattern(frequency, n_pulses=10, jitter=1.0):
    """Generate input pattern."""
    interval = 1000.0 / frequency
    phase_offsets = {'DD': 0, 'MD': 3, 'PD': 1.5}
    pattern = {'DD': [], 'MD': [], 'PD': []}
    
    for i in range(n_pulses):
        base_time = i * interval + 50
        for pathway in ['DD', 'MD', 'PD']:
            phase = phase_offsets[pathway]
            pattern[pathway].append(base_time + phase + np.random.randn() * jitter)
    
    return pattern


# ============================================================================
# RESONANCE PREDICTION
# ============================================================================

def predict_resonance_frequencies():
    """Calculate predicted resonance frequencies from time constants."""
    
    predictions = []
    
    # DD pathway
    predictions.append({
        'pathway': 'DD',
        'parameter': 'tau_rec',
        'tau_ms': 248,
        'predicted_freq': 1000/248,
        'band': 'Theta low'
    })
    predictions.append({
        'pathway': 'DD',
        'parameter': 'tau_facil',
        'tau_ms': 133,
        'predicted_freq': 1000/133,
        'band': 'Theta high'
    })
    
    # SuM component
    predictions.append({
        'pathway': 'PD-SuM',
        'parameter': 'tau_rec',
        'tau_ms': 350,
        'predicted_freq': 1000/350,
        'band': 'Delta'
    })
    predictions.append({
        'pathway': 'PD-SuM',
        'parameter': 'tau_facil',
        'tau_ms': 45,
        'predicted_freq': 1000/45,
        'band': 'Beta high'
    })
    
    # MS component
    predictions.append({
        'pathway': 'PD-MS',
        'parameter': 'tau_rec',
        'tau_ms': 180,
        'predicted_freq': 1000/180,
        'band': 'Theta'
    })
    predictions.append({
        'pathway': 'PD-MS',
        'parameter': 'tau_facil',
        'tau_ms': 85,
        'predicted_freq': 1000/85,
        'band': 'Alpha/Beta'  # This one! 11.8Hz → observed 13.5Hz
    })
    
    # MC component
    predictions.append({
        'pathway': 'PD-MC',
        'parameter': 'tau_rec',
        'tau_ms': 480,
        'predicted_freq': 1000/480,
        'band': 'Delta'
    })
    predictions.append({
        'pathway': 'PD-MC',
        'parameter': 'tau_facil',
        'tau_ms': 25,
        'predicted_freq': 1000/25,
        'band': 'Gamma'
    })
    
    # MD pathway
    predictions.append({
        'pathway': 'MD',
        'parameter': 'tau_facil',
        'tau_ms': 27,
        'predicted_freq': 1000/27,
        'band': 'Gamma'
    })
    
    return predictions


def create_frequency_grid(predictions, resolution='medium'):
    """Create smart frequency grid based on predictions."""
    
    if resolution == 'coarse':
        # Just test predicted frequencies
        freqs = sorted(list(set([p['predicted_freq'] for p in predictions 
                                if 2 <= p['predicted_freq'] <= 45])))
    elif resolution == 'medium':
        # Test predicted ± 20%
        freqs = []
        for p in predictions:
            f = p['predicted_freq']
            if 2 <= f <= 45:
                freqs.extend([f*0.8, f, f*1.2])
        freqs = sorted(list(set(freqs)))
    elif resolution == 'fine':
        # Dense grid in 2-45Hz
        freqs = list(np.arange(2, 10, 0.5))  # Delta-Theta: 0.5Hz steps
        freqs.extend(list(np.arange(10, 25, 1)))  # Alpha-Beta: 1Hz steps
        freqs.extend(list(np.arange(25, 45, 2)))  # Gamma: 2Hz steps
    
    return sorted(freqs)


# ============================================================================
# RESONANCE SCAN
# ============================================================================

def run_resonance_scan(n_trials=100, resolution='medium'):
    """Scan frequencies to find resonance peaks."""
    
    print("\nPredicting resonance frequencies from synaptic time constants...")
    print("-" * 70)
    
    predictions = predict_resonance_frequencies()
    
    print("\nTheoretical predictions:")
    print(f"{'Pathway':<12} {'Parameter':<12} {'Tau (ms)':<10} {'Freq (Hz)':<10} {'Band':<15}")
    print("-" * 70)
    for p in predictions:
        if 2 <= p['predicted_freq'] <= 45:
            print(f"{p['pathway']:<12} {p['parameter']:<12} {p['tau_ms']:<10.0f} "
                  f"{p['predicted_freq']:<10.2f} {p['band']:<15}")
    
    # Create frequency grid
    frequencies = create_frequency_grid(predictions, resolution)
    
    print(f"\n{resolution.upper()} resolution scan:")
    print(f"Testing {len(frequencies)} frequencies from {min(frequencies):.1f} to {max(frequencies):.1f}Hz")
    print(f"N = {n_trials} trials per frequency")
    print(f"Estimated time: ~{len(frequencies) * n_trials * 0.2 / 60:.1f} min")
    print("-" * 70)
    
    results = []
    
    for i, freq in enumerate(frequencies):
        print(f"\n[{i+1}/{len(frequencies)}] {freq:.2f}Hz:")
        
        trials_active = []
        
        for trial in range(n_trials):
            print(f"  Trial {trial+1}/{n_trials}...", end=' ', flush=True)
            
            net = DetailedDGNetwork(
                n_granule_cells=1000,
                frequency=freq,
                input_probability=0.1
            )
            
            pattern = generate_pattern(freq, 10, 1.0)
            result = net.simulate_pattern(pattern, duration=500, dt=1.0)
            
            trials_active.append(result['n_active'])
            print(f"{result['n_active']}/1000")
        
        # Statistics
        mean_active = np.mean(trials_active)
        std_active = np.std(trials_active)
        cv = std_active / mean_active if mean_active > 0 else 1.0
        
        results.append({
            'frequency': freq,
            'n_active_mean': mean_active,
            'n_active_std': std_active,
            'n_active_cv': cv,
            'trials': trials_active
        })
        
        print(f"  Summary: {mean_active:.1f}±{std_active:.1f}, CV={cv:.3f}")
    
    return results, predictions


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_resonance_analysis(results, predictions, timestamp):
    """Create comprehensive resonance analysis figure."""
    
    print("\nCreating resonance analysis figure...")
    
    import pandas as pd
    df = pd.DataFrame(results)
    
    fig = plt.figure(figsize=(18, 8))
    gs = gridspec.GridSpec(2, 2, hspace=0.3, wspace=0.3)
    
    fig.suptitle('Synaptic Resonance Frequency Analysis\n' +
                 'Testing predicted resonances from time constants',
                 fontsize=14, fontweight='bold')
    
    freqs = df['frequency'].values
    cvs = df['n_active_cv'].values
    
    # Find peaks in CV
    peaks, properties = find_peaks(cvs, height=0.15, distance=5)
    
    # Panel A: CV across all frequencies with predictions
    ax1 = fig.add_subplot(gs[0, :])
    
    ax1.plot(freqs, cvs, 'o-', linewidth=2, markersize=6, 
            color='steelblue', label='Observed CV')
    
    # Mark observed peaks
    if len(peaks) > 0:
        ax1.plot(freqs[peaks], cvs[peaks], 'v', markersize=12, 
                color='red', label='Observed resonances')
        for peak_idx in peaks:
            ax1.text(freqs[peak_idx], cvs[peak_idx] + 0.02, 
                    f'{freqs[peak_idx]:.1f}Hz',
                    ha='center', fontsize=9, fontweight='bold')
    
    # Mark predictions
    colors = plt.cm.Set3(np.linspace(0, 1, len(predictions)))
    for i, pred in enumerate(predictions):
        if 2 <= pred['predicted_freq'] <= 45:
            ax1.axvline(x=pred['predicted_freq'], color=colors[i], 
                       linestyle='--', alpha=0.5, linewidth=1.5,
                       label=f"{pred['pathway']}-{pred['parameter'][:3]}")
    
    ax1.set_xlabel('Frequency (Hz)', fontsize=12)
    ax1.set_ylabel('CV (Trial-to-Trial Variability)', fontsize=12)
    ax1.set_title('A. Resonance Scan: Observed vs Predicted', fontweight='bold', fontsize=12)
    ax1.legend(fontsize=8, ncol=3, loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0.2, color='gray', linestyle=':', alpha=0.5, label='High variability')
    
    # Panel B: Active cells
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.errorbar(freqs, df['n_active_mean'], yerr=df['n_active_std'],
                fmt='o-', linewidth=2, markersize=6, capsize=3, color='green')
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Active GCs')
    ax2.set_title('B. Active Cells', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Mark frequency bands
    bands = [
        (2, 4, 'Delta', 'lightgray'),
        (4, 8, 'Theta', 'lightyellow'),
        (8, 13, 'Alpha', 'lightgreen'),
        (13, 30, 'Beta', 'lightblue'),
        (30, 45, 'Gamma', 'lightcoral')
    ]
    for fmin, fmax, name, color in bands:
        ax2.axvspan(fmin, fmax, alpha=0.2, color=color, label=name)
    ax2.legend(fontsize=8)
    
    # Panel C: Prediction accuracy
    ax3 = fig.add_subplot(gs[1, 1])
    
    # For each prediction, find closest observed peak
    prediction_accuracy = []
    for pred in predictions:
        pred_freq = pred['predicted_freq']
        if 2 <= pred_freq <= 45:
            if len(peaks) > 0:
                # Find closest peak
                distances = np.abs(freqs[peaks] - pred_freq)
                closest_peak_idx = peaks[np.argmin(distances)]
                closest_peak_freq = freqs[closest_peak_idx]
                error = closest_peak_freq - pred_freq
                prediction_accuracy.append({
                    'pathway': f"{pred['pathway']}-{pred['parameter'][:3]}",
                    'predicted': pred_freq,
                    'observed': closest_peak_freq,
                    'error': error,
                    'error_pct': abs(error) / pred_freq * 100
                })
    
    if len(prediction_accuracy) > 0:
        pathways = [p['pathway'] for p in prediction_accuracy]
        errors = [p['error'] for p in prediction_accuracy]
        
        bars = ax3.barh(range(len(pathways)), errors, 
                       color=['red' if e < 0 else 'green' for e in errors])
        ax3.set_yticks(range(len(pathways)))
        ax3.set_yticklabels(pathways, fontsize=8)
        ax3.set_xlabel('Error (Observed - Predicted) Hz')
        ax3.set_title('C. Prediction Accuracy', fontweight='bold')
        ax3.axvline(x=0, color='black', linestyle='-', linewidth=1)
        ax3.grid(True, alpha=0.3, axis='x')
    else:
        ax3.text(0.5, 0.5, 'No clear peaks detected', 
                ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('C. Prediction Accuracy', fontweight='bold')
    
    plt.tight_layout()
    
    # Save
    png_file = f'resonance_analysis_{timestamp}.png'
    fig.savefig(png_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {png_file}")
    
    try:
        tiff_file = f'resonance_analysis_{timestamp}.tiff'
        fig.savefig(tiff_file, dpi=600, bbox_inches='tight')
        print(f"✓ Saved: {tiff_file}")
    except:
        pass
    
    plt.show()
    
    return fig, peaks


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run resonance analysis."""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("\nResonance Frequency Analysis")
    print("Hypothesis: Network instability occurs at frequencies matching")
    print("           synaptic time constants")
    print()
    
    # Run scan
    results, predictions = run_resonance_scan(n_trials=100, resolution='medium')
    
    # Analyze and visualize
    fig, peaks = plot_resonance_analysis(results, predictions, timestamp)
    
    # Summary
    print("\n" + "="*70)
    print("RESONANCE ANALYSIS COMPLETE")
    print("="*70)
    
    import pandas as pd
    df = pd.DataFrame(results)
    
    if len(peaks) > 0:
        print(f"\nDetected {len(peaks)} resonance peak(s):")
        for i, peak_idx in enumerate(peaks, 1):
            freq = df.loc[peak_idx, 'frequency']
            cv = df.loc[peak_idx, 'n_active_cv']
            print(f"  {i}. {freq:.2f}Hz (CV={cv:.3f})")
            
            # Find matching prediction
            for pred in predictions:
                if abs(pred['predicted_freq'] - freq) < 2:
                    print(f"     → Matches {pred['pathway']} {pred['parameter']} "
                          f"(predicted {pred['predicted_freq']:.1f}Hz)")
    else:
        print("\nNo clear resonance peaks detected")
        print("CV range:", df['n_active_cv'].min(), "-", df['n_active_cv'].max())
    
    print("\n" + "="*70)
    
    return results, predictions


if __name__ == "__main__":
    results, predictions = main()
