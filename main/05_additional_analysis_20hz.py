#!/usr/bin/env python3
"""
Additional Analysis: Complete Resonance Coverage
=================================================

WHY WE MISSED 20Hz:
The original BC integration only tested 4 frequencies:
- 2.1Hz (Delta)
- 4.8Hz (Theta)  
- 12.75Hz (Beta)
- 37.0Hz (Gamma)

But we MISSED:
- 22.2Hz (predicted from SuM tau_facil=45ms)
- The 15-30Hz range (Beta high to Gamma low)
- MS component weighting transition zone (20-30Hz)

This script performs 3 additional analyses:
1. Fine scan 15-30Hz to find any missed resonances
2. BC integration at 22.2Hz (SuM prediction)
3. Complete comparison across ALL 5 resonances (2, 5, 13, 22, 37Hz)

This will give us the COMPLETE picture.
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - works in any environment

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.gridspec as gridspec

print("="*70)
print("ADDITIONAL ANALYSIS: 20Hz REGION & COMPLETE COVERAGE")
print("="*70)

# ============================================================================
# SYNAPSE CLASSES (abbreviated - same as before)
# ============================================================================

class TsodyksMarkramSynapse:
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


class BasketCellPopulation:
    def __init__(self, n_cells=100, input_probability=0.8):
        self.n_cells = n_cells
        
        self.V_rest = -70.0
        self.V_thresh = -45.0
        self.tau_m = 10.0
        self.refractory_period = 1.0
        
        self.V = np.full(n_cells, self.V_rest)
        self.last_spike_time = np.full(n_cells, -1000.0)
        self.spike_counts = np.zeros(n_cells)
        
        self.connects_PP = np.random.random(n_cells) < input_probability
        self.synaptic_weights = np.random.lognormal(0, 0.2, n_cells) * self.connects_PP
        
    def update(self, excitatory_input, dt, current_time):
        refractory = (current_time - self.last_spike_time) < self.refractory_period
        leak = -(self.V - self.V_rest) / self.tau_m
        dV = (leak + excitatory_input * 30.0) * dt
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


class CompleteDGNetwork:
    def __init__(self, n_granule_cells=1000, frequency=20, input_probability=0.1,
                 use_basket_cells=False, bc_strength=0.5, bc_connectivity=0.1):
        
        self.n_gc = n_granule_cells
        self.frequency = frequency
        self.use_basket_cells = use_basket_cells
        
        self.population = GranuleCellPopulation(n_granule_cells, input_probability, frequency)
        
        if use_basket_cells:
            n_bc = int(n_granule_cells * 0.1)
            self.basket_cells = BasketCellPopulation(n_cells=n_bc, input_probability=0.8)
            self.bc_to_gc_connections = (np.random.random((n_bc, n_granule_cells)) < bc_connectivity).astype(float)
            self.bc_inhibitory_strength = bc_strength
        else:
            self.basket_cells = None
        
        self.lateral_inhibition = LateralInhibition(frequency)
    
    def simulate_pattern(self, pattern, duration=500, dt=1.0):
        self.population.reset()
        if self.basket_cells is not None:
            self.basket_cells.reset()
        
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
            
            bc_inhibition = np.zeros(self.population.n_cells)
            if self.basket_cells is not None and len(dd_activity_buffer) > 0:
                bc_input = np.mean(dd_activity_buffer[-10:]) if len(dd_activity_buffer) >= 10 else 0.0
                bc_spiked = self.basket_cells.update(bc_input, dt, t)
                
                if bc_spiked.any():
                    for bc_idx in np.where(bc_spiked)[0]:
                        bc_inhibition += self.bc_to_gc_connections[bc_idx] * self.bc_inhibitory_strength
            
            total_inhibition = lateral_inh + bc_inhibition
            gc_spiked = self.population.update(synaptic_inputs, dt, t, total_inhibition)
            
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
# ANALYSIS 1: Fine scan 15-30Hz
# ============================================================================

def analysis_1_fine_scan_15_30(n_trials=100):
    """Detailed scan of 15-30Hz to find missed resonances."""
    
    print("\nANALYSIS 1: Fine scan 15-30Hz")
    print("-" * 70)
    print("Looking for missed resonances, especially around 22.2Hz (SuM prediction)")
    
    frequencies = np.arange(15, 30.5, 0.5)
    results = []
    
    for freq in frequencies:
        trials = []
        for trial in range(n_trials):
            net = CompleteDGNetwork(frequency=freq, use_basket_cells=False)
            pattern = generate_pattern(freq, 10, 1.0)
            result = net.simulate_pattern(pattern)
            trials.append(result['n_active'])
        
        mean_active = np.mean(trials)
        std_active = np.std(trials)
        cv = std_active / mean_active if mean_active > 0 else 1.0
        
        results.append({
            'frequency': freq,
            'mean': mean_active,
            'std': std_active,
            'cv': cv
        })
        
        print(f"{freq:.1f}Hz: {mean_active:.1f}±{std_active:.1f} (CV={cv:.3f})")
    
    return results


# ============================================================================
# ANALYSIS 2: BC integration at 22.2Hz
# ============================================================================

def analysis_2_bc_at_22hz(n_trials=100):
    """Test BC inhibition at 22.2Hz (SuM prediction)."""
    
    print("\nANALYSIS 2: BC integration at 22.2Hz (SuM tau_facil prediction)")
    print("-" * 70)
    
    freq = 22.2
    strengths = [0.0, 0.2, 0.5, 1.0, 2.0]
    connectivities = [0.05, 0.10, 0.20]
    
    # Baseline
    baseline_trials = []
    for trial in range(n_trials):
        net = CompleteDGNetwork(frequency=freq, use_basket_cells=False)
        pattern = generate_pattern(freq, 10, 1.0)
        result = net.simulate_pattern(pattern)
        baseline_trials.append(result['n_active'])
    
    baseline_mean = np.mean(baseline_trials)
    baseline_std = np.std(baseline_trials)
    
    print(f"Baseline: {baseline_mean:.1f}±{baseline_std:.1f}")
    
    results = []
    
    for strength in strengths:
        if strength == 0:
            continue
            
        for connectivity in connectivities:
            trials = []
            
            for trial in range(n_trials):
                net = CompleteDGNetwork(
                    frequency=freq,
                    use_basket_cells=True,
                    bc_strength=strength,
                    bc_connectivity=connectivity
                )
                pattern = generate_pattern(freq, 10, 1.0)
                result = net.simulate_pattern(pattern)
                trials.append(result['n_active'])
            
            mean_active = np.mean(trials)
            std_active = np.std(trials)
            inhibition_pct = ((baseline_mean - mean_active) / baseline_mean * 100) if baseline_mean > 0 else 0
            cv = std_active / mean_active if mean_active > 0 else 1.0
            
            results.append({
                'strength': strength,
                'connectivity': connectivity,
                'mean': mean_active,
                'std': std_active,
                'inhibition_pct': inhibition_pct,
                'cv': cv
            })
            
            print(f"  Str={strength:.1f}, Conn={connectivity*100:.0f}%: "
                  f"{mean_active:.1f}±{std_active:.1f} ({inhibition_pct:+.1f}% inh, CV={cv:.3f})")
    
    return results, baseline_mean, baseline_std


# ============================================================================
# ANALYSIS 3: Complete 5-resonance comparison
# ============================================================================

def analysis_3_complete_comparison(n_trials=100):
    """Compare ALL 5 resonances with optimal BC parameters."""
    
    print("\nANALYSIS 3: Complete 5-resonance comparison")
    print("-" * 70)
    
    resonances = {
        'Delta (2Hz)': {'freq': 2.1, 'bc_str': 1.0, 'bc_conn': 0.20},
        'Theta (5Hz)': {'freq': 4.8, 'bc_str': 2.0, 'bc_conn': 0.05},
        'Beta (13Hz)': {'freq': 12.75, 'bc_str': 0.5, 'bc_conn': 0.20},
        'Beta-Gamma (22Hz)': {'freq': 22.2, 'bc_str': 0.5, 'bc_conn': 0.20},  # Guess
        'Gamma (37Hz)': {'freq': 37.0, 'bc_str': 0.5, 'bc_conn': 0.20}
    }
    
    results = []
    
    for name, params in resonances.items():
        freq = params['freq']
        print(f"\n{name}:")
        
        # Baseline
        baseline_trials = []
        for trial in range(n_trials):
            net = CompleteDGNetwork(frequency=freq, use_basket_cells=False)
            pattern = generate_pattern(freq, 10, 1.0)
            result = net.simulate_pattern(pattern)
            baseline_trials.append(result['n_active'])
        
        baseline_mean = np.mean(baseline_trials)
        baseline_std = np.std(baseline_trials)
        baseline_cv = baseline_std / baseline_mean if baseline_mean > 0 else 1.0
        
        print(f"  Baseline: {baseline_mean:.1f}±{baseline_std:.1f} (CV={baseline_cv:.3f})")
        
        # With BC
        bc_trials = []
        for trial in range(n_trials):
            net = CompleteDGNetwork(
                frequency=freq,
                use_basket_cells=True,
                bc_strength=params['bc_str'],
                bc_connectivity=params['bc_conn']
            )
            pattern = generate_pattern(freq, 10, 1.0)
            result = net.simulate_pattern(pattern)
            bc_trials.append(result['n_active'])
        
        bc_mean = np.mean(bc_trials)
        bc_std = np.std(bc_trials)
        bc_cv = bc_std / bc_mean if bc_mean > 0 else 1.0
        inhibition_pct = ((baseline_mean - bc_mean) / baseline_mean * 100) if baseline_mean > 0 else 0
        
        print(f"  With BC: {bc_mean:.1f}±{bc_std:.1f} (CV={bc_cv:.3f}, {inhibition_pct:.1f}% inh)")
        
        results.append({
            'name': name,
            'frequency': freq,
            'baseline_mean': baseline_mean,
            'baseline_cv': baseline_cv,
            'bc_mean': bc_mean,
            'bc_cv': bc_cv,
            'inhibition_pct': inhibition_pct,
            'bc_strength': params['bc_str'],
            'bc_connectivity': params['bc_conn']
        })
    
    return results


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_additional_analysis(scan_results, bc22_results, comparison_results, timestamp):
    """Create comprehensive additional analysis figure."""
    
    print("\nCreating additional analysis figure...")
    
    import pandas as pd
    
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 3, hspace=0.3, wspace=0.3)
    
    fig.suptitle('Additional Analysis: 20Hz Region & Complete Resonance Coverage\n' +
                 'Why did we miss 22.2Hz? What is the complete picture?',
                 fontsize=14, fontweight='bold')
    
    # Panel A: 15-30Hz fine scan
    ax1 = fig.add_subplot(gs[0, :2])
    df_scan = pd.DataFrame(scan_results)
    
    ax1.plot(df_scan['frequency'], df_scan['cv'], 'o-', linewidth=2, markersize=8, color='steelblue')
    ax1.axvline(x=22.2, color='red', linestyle='--', linewidth=2, label='SuM prediction (22.2Hz)')
    ax1.axvline(x=12.75, color='blue', linestyle=':', linewidth=1.5, label='Beta peak (12.75Hz)')
    
    # Find peaks
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(df_scan['cv'].values, height=0.15, distance=3)
    
    if len(peaks) > 0:
        for peak_idx in peaks:
            peak_freq = df_scan.loc[peak_idx, 'frequency']
            peak_cv = df_scan.loc[peak_idx, 'cv']
            ax1.plot(peak_freq, peak_cv, 'rv', markersize=15)
            ax1.text(peak_freq, peak_cv + 0.01, f'{peak_freq:.1f}Hz',
                    ha='center', fontsize=9, fontweight='bold')
    
    ax1.set_xlabel('Frequency (Hz)', fontsize=12)
    ax1.set_ylabel('CV (Trial-to-Trial Variability)', fontsize=12)
    ax1.set_title('A. Fine Scan 15-30Hz: Looking for Missed Resonances', fontweight='bold', fontsize=11)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Panel B: BC at 22.2Hz heatmap
    ax2 = fig.add_subplot(gs[0, 2])
    
    df_bc22 = pd.DataFrame(bc22_results)
    strengths = sorted(df_bc22['strength'].unique())
    connectivities = sorted(df_bc22['connectivity'].unique())
    
    matrix = np.zeros((len(connectivities), len(strengths)))
    for ci, conn in enumerate(connectivities):
        for si, strength in enumerate(strengths):
            val = df_bc22[(df_bc22['strength'] == strength) & 
                         (df_bc22['connectivity'] == conn)]['inhibition_pct'].values
            if len(val) > 0:
                matrix[ci, si] = val[0]
    
    im = ax2.imshow(matrix, cmap='RdBu_r', aspect='auto', vmin=-20, vmax=100)
    ax2.set_xticks(range(len(strengths)))
    ax2.set_xticklabels([f'{s:.1f}' for s in strengths], fontsize=8)
    ax2.set_yticks(range(len(connectivities)))
    ax2.set_yticklabels([f'{c*100:.0f}%' for c in connectivities], fontsize=8)
    ax2.set_xlabel('BC Strength', fontsize=9)
    ax2.set_ylabel('BC Connectivity', fontsize=9)
    ax2.set_title('B. BC at 22.2Hz', fontweight='bold', fontsize=11, color='red')
    plt.colorbar(im, ax=ax2, label='Inhibition %')
    
    # Panel C: Complete 5-resonance comparison - baseline CV
    ax3 = fig.add_subplot(gs[1, 0])
    df_comp = pd.DataFrame(comparison_results)
    
    # Grayscale with hatching patterns
    color_map = {
        'Delta (2Hz)': ('#808080', ''),           # Medium gray
        'Theta (5Hz)': ('#5a5a5a', '////'),      # Dark gray, forward slash
        'Beta (13Hz)': ('#404040', '\\\\\\\\'),   # Darkest gray, backslash
        'Beta-Gamma (22Hz)': ('#a0a0a0', 'xxxx'), # Light gray, cross hatch
        'Gamma (37Hz)': ('#6a6a6a', '----')       # Medium-dark gray, horizontal
    }
    
    colors = [color_map.get(name, ('#808080', ''))[0] for name in df_comp['name']]
    hatches = [color_map.get(name, ('#808080', ''))[1] for name in df_comp['name']]
    
    x = np.arange(len(df_comp))
    bars = ax3.bar(x, df_comp['baseline_cv'], color=colors, edgecolor='black', linewidth=1.5)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax3.set_xticks(x)
    ax3.set_xticklabels(df_comp['name'], rotation=15, ha='right', fontsize=9)
    ax3.set_ylabel('Baseline CV', fontsize=10)
    ax3.set_title('C. Instability Across All Resonances', fontweight='bold', fontsize=11)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.axhline(y=0.2, color='red', linestyle='--', alpha=0.5, label='High instability')
    ax3.legend()
    
    # Panel D: BC inhibition effectiveness
    ax4 = fig.add_subplot(gs[1, 1])
    
    # Same color scheme as Panel C
    bars = ax4.bar(x, df_comp['inhibition_pct'], color=colors, edgecolor='black', linewidth=1.5)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax4.set_xticks(x)
    ax4.set_xticklabels(df_comp['name'], rotation=15, ha='right', fontsize=9)
    ax4.set_ylabel('BC Inhibition (%)', fontsize=10)
    ax4.set_title('D. BC Inhibition at Optimal Parameters', fontweight='bold', fontsize=11)
    ax4.axhline(y=50, color='green', linestyle='--', alpha=0.5, label='Target (50%)')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.legend()
    
    # Panel E: Summary table - REMOVED (table not needed in figure)
    
    plt.tight_layout()
    
    # Save
    png_file = f'additional_analysis_20hz_{timestamp}.png'
    fig.savefig(png_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {png_file}")
    
    try:
        tiff_file = f'additional_analysis_20hz_{timestamp}.tiff'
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
    """Run complete additional analysis."""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("\nWHY WE MISSED 20Hz:")
    print("Original analysis tested: 2.1, 4.8, 12.75, 37Hz")
    print("Missing: SuM tau_facil=45ms → 22.2Hz prediction")
    print("Missing: 15-30Hz range (Beta-Gamma transition)")
    print()
    
    # Run analyses
    scan_results = analysis_1_fine_scan_15_30(n_trials=100)
    bc22_results, baseline_22_mean, baseline_22_std = analysis_2_bc_at_22hz(n_trials=100)
    comparison_results = analysis_3_complete_comparison(n_trials=100)
    
    # Visualize
    fig = plot_additional_analysis(scan_results, bc22_results, comparison_results, timestamp)
    
    # Final summary
    print("\n" + "="*70)
    print("ADDITIONAL ANALYSIS COMPLETE")
    print("="*70)
    
    import pandas as pd
    df_scan = pd.DataFrame(scan_results)
    
    # Check for peaks
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(df_scan['cv'].values, height=0.15, distance=3)
    
    if len(peaks) > 0:
        print(f"\nFound {len(peaks)} resonance(s) in 15-30Hz:")
        for peak_idx in peaks:
            freq = df_scan.loc[peak_idx, 'frequency']
            cv = df_scan.loc[peak_idx, 'cv']
            print(f"  {freq:.1f}Hz (CV={cv:.3f})")
    else:
        print("\nNo strong resonances in 15-30Hz")
        print("SuM prediction (22.2Hz) shows moderate instability")
    
    print("\n" + "="*70)
    
    return scan_results, bc22_results, comparison_results


if __name__ == "__main__":
    results = main()
