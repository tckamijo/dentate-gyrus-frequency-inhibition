#!/usr/bin/env python3
"""
Beta Band Instability Analysis
===============================

Detailed investigation of the 15Hz Beta frequency instability.

We observed that 15Hz shows:
- Highest trial-to-trial variability (CV ~0.29)
- Baseline instability (CV ~0.20)
- Largest error bars in BC inhibition effects

This script investigates:
1. Fine frequency scan (12-18Hz in 0.5Hz steps)
2. Network synchronization analysis
3. Resonance detection
4. Phase-locking analysis
5. Temporal dynamics of activity

Goal: Understand WHY 15Hz is special/unstable
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - works in any environment

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.gridspec as gridspec
from scipy import signal
from scipy.stats import circvar

print("="*70)
print("BETA BAND INSTABILITY ANALYSIS")
print("Investigating the special properties of 15Hz")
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
    
    def reset(self):
        pass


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
    """Network with detailed recording for analysis."""
    
    def __init__(self, n_granule_cells=1000, frequency=20, input_probability=0.1):
        self.n_gc = n_granule_cells
        self.frequency = frequency
        self.population = GranuleCellPopulation(n_granule_cells, input_probability, frequency)
        self.lateral_inhibition = LateralInhibition(frequency)
    
    def simulate_with_detailed_recording(self, pattern, duration=500, dt=1.0):
        """Simulate with extensive temporal recording."""
        
        self.population.reset()
        
        # Storage
        recording = {
            'time': [],
            'n_active_instant': [],  # Instantaneous activity
            'population_voltage_mean': [],
            'population_voltage_std': [],
            'synaptic_input_mean': [],
            'lateral_inhibition': [],
        }
        
        spike_times = []
        active_cells = set()
        dd_activity_buffer = []
        
        input_schedule = self._create_input_schedule(pattern, duration, dt)
        
        for step, t in enumerate(np.arange(0, duration, dt)):
            synaptic_inputs = np.zeros(self.population.n_cells)
            
            # Process inputs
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
            
            # Decay synapses
            for i in range(self.population.n_cells):
                if self.population.connects_DD[i]:
                    self.population.synapses_DD[i].get_current(False, t, dt)
                if self.population.connects_MD[i]:
                    self.population.synapses_MD[i].get_current(False, t, dt)
                if self.population.connects_PD[i]:
                    self.population.synapses_PD[i].get_current(False, t, dt)
            
            # Lateral inhibition
            lateral_inh = self.lateral_inhibition.get_inhibition(dd_activity_buffer[-100:])
            
            # Update GCs
            gc_spiked = self.population.update(synaptic_inputs, dt, t, lateral_inh)
            
            # Record spikes
            n_spiked_now = np.sum(gc_spiked)
            if gc_spiked.any():
                for idx in np.where(gc_spiked)[0]:
                    spike_times.append((t, idx))
                    active_cells.add(idx)
            
            # Record state (every 1ms)
            if step % 1 == 0:
                recording['time'].append(t)
                recording['n_active_instant'].append(n_spiked_now)
                recording['population_voltage_mean'].append(np.mean(self.population.V))
                recording['population_voltage_std'].append(np.std(self.population.V))
                recording['synaptic_input_mean'].append(np.mean(synaptic_inputs))
                recording['lateral_inhibition'].append(lateral_inh)
        
        # Convert to arrays
        for key in recording:
            if key != 'time':
                recording[key] = np.array(recording[key])
            else:
                recording['time'] = np.array(recording[key])
        
        return {
            'spike_times': spike_times,
            'n_active': len(active_cells),
            'recording': recording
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
# ANALYSIS FUNCTIONS
# ============================================================================

def calculate_synchrony(spike_times, time_bins, n_cells):
    """Calculate synchrony measure (variance of population activity)."""
    
    hist, _ = np.histogram([t for t, _ in spike_times], bins=time_bins)
    
    # Normalize by number of cells
    activity = hist / n_cells
    
    # Synchrony = variance of activity
    synchrony = np.var(activity)
    
    return synchrony, activity


def calculate_burst_metrics(activity_trace, time_trace, frequency):
    """Calculate burst-related metrics."""
    
    # Expected inter-burst interval
    expected_interval = 1000.0 / frequency  # ms
    
    # Find peaks (bursts)
    peaks, properties = signal.find_peaks(activity_trace, height=0.01, distance=expected_interval*0.5)
    
    if len(peaks) < 2:
        return {
            'n_bursts': len(peaks),
            'burst_regularity': 0.0,
            'burst_amplitude_cv': 1.0,
            'interburst_interval_cv': 1.0
        }
    
    # Inter-burst intervals
    intervals = np.diff(time_trace[peaks])
    interval_cv = np.std(intervals) / np.mean(intervals) if len(intervals) > 0 else 1.0
    
    # Burst amplitudes
    amplitudes = activity_trace[peaks]
    amplitude_cv = np.std(amplitudes) / np.mean(amplitudes) if len(amplitudes) > 0 else 1.0
    
    # Regularity (how close to expected interval)
    if len(intervals) > 0:
        regularity = 1.0 - abs(np.mean(intervals) - expected_interval) / expected_interval
    else:
        regularity = 0.0
    
    return {
        'n_bursts': len(peaks),
        'burst_regularity': max(0, regularity),
        'burst_amplitude_cv': amplitude_cv,
        'interburst_interval_cv': interval_cv
    }


def analyze_phase_locking(spike_times, frequency, duration):
    """Analyze phase-locking to input frequency."""
    
    if len(spike_times) < 10:
        return 0.0
    
    # Convert spike times to phases (0-2π)
    period = 1000.0 / frequency
    times = np.array([t for t, _ in spike_times])
    phases = (times % period) / period * 2 * np.pi
    
    # Circular variance (0=perfect locking, 1=no locking)
    phase_variance = circvar(phases)
    
    # Convert to locking strength (0=no locking, 1=perfect)
    locking_strength = 1.0 - phase_variance / (np.pi**2)
    
    return max(0, locking_strength)


def run_beta_band_scan(n_trials=100):
    """Scan frequencies from 12-18Hz in fine steps."""
    
    print("\nScanning Beta band (12-18Hz) with fine resolution...")
    print(f"N = {n_trials} trials per frequency")
    print("-" * 70)
    
    # Fine frequency scan
    frequencies = np.arange(12, 18.5, 0.5)
    
    results = []
    
    for freq in frequencies:
        print(f"\n{freq:.1f}Hz:")
        
        trials_active = []
        trials_synchrony = []
        trials_burst_reg = []
        trials_phase_lock = []
        trials_cv = []
        
        for trial in range(n_trials):
            print(f"  Trial {trial+1}/{n_trials}...", end=' ', flush=True)
            
            # Create network
            net = DetailedDGNetwork(
                n_granule_cells=1000,
                frequency=freq,
                input_probability=0.1
            )
            
            # Simulate
            pattern = generate_pattern(freq, 10, 1.0)
            result = net.simulate_with_detailed_recording(pattern, duration=500, dt=1.0)
            
            # Calculate metrics
            time_bins = np.arange(0, 500, 10)
            synchrony, activity = calculate_synchrony(result['spike_times'], time_bins, 1000)
            
            burst_metrics = calculate_burst_metrics(
                result['recording']['n_active_instant'],
                result['recording']['time'],
                freq
            )
            
            phase_locking = analyze_phase_locking(result['spike_times'], freq, 500)
            
            # CV of active cells across time windows
            windowed_activity = []
            for i in range(len(time_bins)-1):
                spikes_in_window = [1 for t, _ in result['spike_times'] 
                                   if time_bins[i] <= t < time_bins[i+1]]
                windowed_activity.append(len(spikes_in_window))
            activity_cv = np.std(windowed_activity) / np.mean(windowed_activity) if np.mean(windowed_activity) > 0 else 1.0
            
            trials_active.append(result['n_active'])
            trials_synchrony.append(synchrony)
            trials_burst_reg.append(burst_metrics['burst_regularity'])
            trials_phase_lock.append(phase_locking)
            trials_cv.append(activity_cv)
            
            print(f"{result['n_active']}/1000, sync={synchrony:.3f}, reg={burst_metrics['burst_regularity']:.2f}")
        
        # Statistics
        results.append({
            'frequency': freq,
            'n_active_mean': np.mean(trials_active),
            'n_active_std': np.std(trials_active),
            'n_active_cv': np.std(trials_active) / np.mean(trials_active) if np.mean(trials_active) > 0 else 1.0,
            'synchrony_mean': np.mean(trials_synchrony),
            'synchrony_std': np.std(trials_synchrony),
            'burst_regularity_mean': np.mean(trials_burst_reg),
            'burst_regularity_std': np.std(trials_burst_reg),
            'phase_locking_mean': np.mean(trials_phase_lock),
            'phase_locking_std': np.std(trials_phase_lock),
            'activity_cv_mean': np.mean(trials_cv),
            'activity_cv_std': np.std(trials_cv)
        })
        
        print(f"  Summary: {np.mean(trials_active):.1f}±{np.std(trials_active):.1f} active, "
              f"CV={np.std(trials_active)/np.mean(trials_active):.2f}")
    
    return results


def plot_beta_analysis(results, timestamp):
    """Create comprehensive Beta band analysis figure."""
    
    print("\nCreating Beta band analysis figure...")
    
    import pandas as pd
    df = pd.DataFrame(results)
    
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 3, hspace=0.35, wspace=0.3)
    
    fig.suptitle('Beta Band (12-18Hz) Instability Analysis\n' +
                 'Fine frequency scan with N=10 trials per frequency',
                 fontsize=14, fontweight='bold')
    
    freqs = df['frequency'].values
    
    # Panel A: Active cells with CV
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.errorbar(freqs, df['n_active_mean'], yerr=df['n_active_std'],
                fmt='o-', linewidth=2, markersize=8, capsize=5, color='steelblue')
    ax1.set_xlabel('Frequency (Hz)')
    ax1.set_ylabel('Active GCs')
    ax1.set_title('A. Active Cells vs Frequency', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=15, color='red', linestyle='--', alpha=0.5, linewidth=2)
    
    # Panel B: Coefficient of Variation
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(freqs, df['n_active_cv'], 'o-', linewidth=2, markersize=8, color='darkred')
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('CV (Active Cells)')
    ax2.set_title('B. Trial-to-Trial Variability', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=15, color='red', linestyle='--', alpha=0.5, linewidth=2)
    ax2.axhline(y=0.2, color='gray', linestyle=':', alpha=0.5, label='High variability threshold')
    ax2.legend()
    
    # Mark the peak
    max_cv_idx = df['n_active_cv'].idxmax()
    max_cv_freq = df.loc[max_cv_idx, 'frequency']
    max_cv_val = df.loc[max_cv_idx, 'n_active_cv']
    ax2.plot(max_cv_freq, max_cv_val, 'v', markersize=15, color='red')
    # Peak label removed to avoid overlap with arrow marker
    
    # Panel C: Synchrony
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.errorbar(freqs, df['synchrony_mean'], yerr=df['synchrony_std'],
                fmt='o-', linewidth=2, markersize=8, capsize=5, color='purple')
    ax3.set_xlabel('Frequency (Hz)')
    ax3.set_ylabel('Synchrony (variance)')
    ax3.set_title('C. Population Synchrony', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.axvline(x=15, color='red', linestyle='--', alpha=0.5, linewidth=2)
    
    # Panel D: Burst Regularity
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.errorbar(freqs, df['burst_regularity_mean'], yerr=df['burst_regularity_std'],
                fmt='o-', linewidth=2, markersize=8, capsize=5, color='green')
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Burst Regularity')
    ax4.set_title('D. Burst Regularity', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.axvline(x=15, color='red', linestyle='--', alpha=0.5, linewidth=2)
    ax4.axhline(y=0.8, color='gray', linestyle=':', alpha=0.5, label='Good regularity')
    ax4.legend()
    ax4.set_ylim([0, 1])
    
    # Panel E: Phase Locking
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.errorbar(freqs, df['phase_locking_mean'], yerr=df['phase_locking_std'],
                fmt='o-', linewidth=2, markersize=8, capsize=5, color='orange')
    ax5.set_xlabel('Frequency (Hz)')
    ax5.set_ylabel('Phase Locking Strength')
    ax5.set_title('E. Phase Locking to Input', fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.axvline(x=15, color='red', linestyle='--', alpha=0.5, linewidth=2)
    ax5.set_ylim([0, 1])
    
    # Panel F: Activity CV over time
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.errorbar(freqs, df['activity_cv_mean'], yerr=df['activity_cv_std'],
                fmt='o-', linewidth=2, markersize=8, capsize=5, color='brown')
    ax6.set_xlabel('Frequency (Hz)')
    ax6.set_ylabel('Temporal CV')
    ax6.set_title('F. Within-Trial Variability', fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.axvline(x=15, color='red', linestyle='--', alpha=0.5, linewidth=2)
    
    # Panel G: Correlation matrix
    ax7 = fig.add_subplot(gs[2, 0])
    
    metrics = ['n_active_cv', 'synchrony_mean', 'burst_regularity_mean', 
               'phase_locking_mean', 'activity_cv_mean']
    labels = ['CV', 'Sync', 'Burst\nReg', 'Phase\nLock', 'Temp\nCV']
    
    corr_matrix = np.corrcoef([df[m].values for m in metrics])
    
    im = ax7.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax7.set_xticks(range(len(labels)))
    ax7.set_xticklabels(labels, fontsize=9)
    ax7.set_yticks(range(len(labels)))
    ax7.set_yticklabels(labels, fontsize=9)
    ax7.set_title('G. Metric Correlations', fontweight='bold')
    
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = ax7.text(j, i, f'{corr_matrix[i, j]:.2f}',
                          ha="center", va="center", 
                          color="white" if abs(corr_matrix[i, j]) > 0.5 else "black",
                          fontsize=8)
    
    plt.colorbar(im, ax=ax7, label='Correlation')
    
    # Panel H: All metrics normalized
    ax8 = fig.add_subplot(gs[2, 1:])
    
    # Normalize each metric to 0-1
    # Use grayscale colors and different markers
    styles = [
        ('n_active_cv', 'CV', '#2d2d2d', 'o'),           # Darkest gray, circle
        ('synchrony_mean', 'Synchrony', '#5a5a5a', 's'), # Dark gray, square
        ('burst_regularity_mean', 'Burst Reg', '#8c8c8c', '^'),  # Medium gray, triangle up
        ('phase_locking_mean', 'Phase Lock', '#bfbfbf', 'v')     # Light gray, triangle down
    ]
    
    for metric, label, color, marker in styles:
        values = df[metric].values
        if values.max() > values.min():
            normalized = (values - values.min()) / (values.max() - values.min())
        else:
            normalized = values
        ax8.plot(freqs, normalized, marker=marker, linestyle='-', linewidth=2, markersize=7, 
                label=label, alpha=0.8, color=color, markeredgecolor='black', markeredgewidth=0.5)
    
    ax8.set_xlabel('Frequency (Hz)')
    ax8.set_ylabel('Normalized Value (0-1)')
    ax8.set_title('H. All Metrics (Normalized)', fontweight='bold')
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)
    ax8.axvline(x=15, color='red', linestyle='--', alpha=0.5, linewidth=2)
    
    plt.tight_layout()
    
    # Save
    png_file = f'beta_instability_analysis_{timestamp}.png'
    fig.savefig(png_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {png_file}")
    
    try:
        tiff_file = f'beta_instability_analysis_{timestamp}.tiff'
        fig.savefig(tiff_file, dpi=600, bbox_inches='tight')
        print(f"✓ Saved: {tiff_file}")
    except:
        pass
    
    plt.show()
    
    return fig


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run Beta band analysis."""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("\nInvestigating Beta band instability")
    print("Hypothesis: 15Hz is near a network resonance frequency")
    print()
    
    # Run fine frequency scan
    results = run_beta_band_scan(n_trials=100)
    
    # Create analysis figure
    fig = plot_beta_analysis(results, timestamp)
    
    # Summary
    print("\n" + "="*70)
    print("BETA INSTABILITY ANALYSIS COMPLETE")
    print("="*70)
    
    import pandas as pd
    df = pd.DataFrame(results)
    
    max_cv_idx = df['n_active_cv'].idxmax()
    print(f"\nMost unstable frequency:")
    print(f"  {df.loc[max_cv_idx, 'frequency']:.1f}Hz")
    print(f"  CV = {df.loc[max_cv_idx, 'n_active_cv']:.3f}")
    print(f"  Synchrony = {df.loc[max_cv_idx, 'synchrony_mean']:.3f}")
    print(f"  Burst regularity = {df.loc[max_cv_idx, 'burst_regularity_mean']:.2f}")
    print(f"  Phase locking = {df.loc[max_cv_idx, 'phase_locking_mean']:.2f}")
    
    print("\n" + "="*70)
    
    return results


if __name__ == "__main__":
    results = main()
