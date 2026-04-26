#!/usr/bin/env python3
"""
13.5Hz vs 11.8Hz Mystery Investigation
======================================

The MS component tau_facil=85ms predicts resonance at 11.8Hz, but
we observed peak instability at 13.5Hz in the Beta band scan.

Error: +1.7Hz (14.4% shift)

This script investigates WHY:

Hypotheses to test:
1. Nonlinear pathway interactions (DD+MD+PD coupling)
2. Phase offset effects (DD=0ms, MD=3ms, PD=1.5ms)
3. Multiple time constant coupling (tau_facil + tau_rec)
4. Frequency-dependent PD component weighting
5. Network feedback via lateral inhibition

Strategy:
- Fine scan 10-16Hz (0.25Hz steps)
- Decompose contributions of each pathway
- Analyze synaptic state variables (u, x)
- Test with isolated pathways
- Test without phase offsets
- Test with different lateral inhibition strengths
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - works in any environment

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.gridspec as gridspec

print("="*70)
print("13.5Hz vs 11.8Hz MYSTERY INVESTIGATION")
print("Why does MS component resonance shift from 11.8Hz to 13.5Hz?")
print("="*70)

# ============================================================================
# SYNAPSE CLASSES
# ============================================================================

class TsodyksMarkramSynapse:
    """TM synapse with state recording."""
    
    def __init__(self, tau_rec, tau_facil, U, name="synapse"):
        self.tau_rec = float(tau_rec)
        self.tau_facil = float(tau_facil)
        self.U = float(U)
        self.name = name
        self.reset()
        
        # Recording
        self.u_history = []
        self.x_history = []
        self.response_history = []
        
    def reset(self):
        self.x = 1.0
        self.u = self.U
        self.last_time = 0.0
        self.u_history = []
        self.x_history = []
        self.response_history = []
    
    def stimulate(self, time, record=False):
        dt = time - self.last_time
        
        if dt > 0:
            self.x = 1 - (1 - self.x) * np.exp(-dt / self.tau_rec)
            self.u = self.U + (self.u - self.U) * np.exp(-dt / self.tau_facil)
        
        response = self.u * self.x
        
        if record:
            self.u_history.append((time, self.u))
            self.x_history.append((time, self.x))
            self.response_history.append((time, response))
        
        self.x = self.x * (1 - self.u)
        self.u = self.u + self.U * (1 - self.u)
        self.last_time = time
        
        return response
    
    def get_current(self, spike_occurred, current_time, dt, record=False):
        if spike_occurred:
            return self.stimulate(current_time, record)
        else:
            if current_time > self.last_time:
                dt_since = current_time - self.last_time
                self.x = 1 - (1 - self.x) * np.exp(-dt_since / self.tau_rec)
                self.u = self.U + (self.u - self.U) * np.exp(-dt_since / self.tau_facil)
            return 0.0


class DecomposedPDSynapse:
    """PD with component recording."""
    
    def __init__(self, frequency):
        self.frequency = frequency
        self.components = {
            'SuM': TsodyksMarkramSynapse(350.0, 45.0, 0.28, "SuM"),
            'MS': TsodyksMarkramSynapse(180.0, 85.0, 0.18, "MS"),
            'MC': TsodyksMarkramSynapse(480.0, 25.0, 0.38, "MC")
        }
        self.weights = self.get_frequency_weights(frequency)
        
        # Recording
        self.component_responses = {comp: [] for comp in self.components}
        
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
        self.component_responses = {comp: [] for comp in self.components}
    
    def get_current(self, spike_occurred, current_time, dt, record=False):
        if spike_occurred:
            response = 0.0
            for comp_name, synapse in self.components.items():
                comp_response = synapse.stimulate(current_time, record)
                if record:
                    self.component_responses[comp_name].append((current_time, comp_response))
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
    """Lateral inhibition."""
    
    def __init__(self, frequency, strength_multiplier=1.0):
        self.decay_time = 10.0
        self.delay = 0.8
        self.strength = (0.3 + 0.2 * (frequency / 40.0)) * strength_multiplier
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


class InvestigativeNetwork:
    """Network with detailed recording and pathway control."""
    
    def __init__(self, n_granule_cells=1000, frequency=20, input_probability=0.1,
                 use_pathways={'DD': True, 'MD': True, 'PD': True},
                 phase_offsets={'DD': 0, 'MD': 3, 'PD': 1.5},
                 lateral_inh_strength=1.0):
        
        self.n_gc = n_granule_cells
        self.frequency = frequency
        self.use_pathways = use_pathways
        self.phase_offsets = phase_offsets
        
        self.population = GranuleCellPopulation(n_granule_cells, input_probability, frequency)
        self.lateral_inhibition = LateralInhibition(frequency, lateral_inh_strength)
    
    def simulate_pattern(self, pattern, duration=500, dt=1.0, record_synapses=False):
        """Simulate with optional synapse recording."""
        self.population.reset()
        
        spike_times = []
        active_cells = set()
        dd_activity_buffer = []
        
        # Recording
        pathway_contributions = {'DD': [], 'MD': [], 'PD': []}
        
        input_schedule = self._create_input_schedule(pattern, duration, dt)
        
        for step, t in enumerate(np.arange(0, duration, dt)):
            synaptic_inputs = np.zeros(self.population.n_cells)
            pathway_currents = {'DD': 0, 'MD': 0, 'PD': 0}
            
            # DD pathway
            if self.use_pathways['DD'] and 'DD' in input_schedule and step in input_schedule['DD']:
                for i in range(self.population.n_cells):
                    if self.population.connects_DD[i]:
                        current = self.population.synapses_DD[i].get_current(True, t, dt, record_synapses)
                        contrib = current * self.population.weights_DD[i]
                        synaptic_inputs[i] += contrib
                        pathway_currents['DD'] += contrib
                        dd_activity_buffer.append(contrib)
            
            # MD pathway
            if self.use_pathways['MD'] and 'MD' in input_schedule and step in input_schedule['MD']:
                for i in range(self.population.n_cells):
                    if self.population.connects_MD[i]:
                        current = self.population.synapses_MD[i].get_current(True, t, dt, record_synapses)
                        contrib = current * self.population.weights_MD[i]
                        synaptic_inputs[i] += contrib
                        pathway_currents['MD'] += contrib
            
            # PD pathway
            if self.use_pathways['PD'] and 'PD' in input_schedule and step in input_schedule['PD']:
                for i in range(self.population.n_cells):
                    if self.population.connects_PD[i]:
                        current = self.population.synapses_PD[i].get_current(True, t, dt, record_synapses)
                        contrib = current * self.population.weights_PD[i]
                        synaptic_inputs[i] += contrib
                        pathway_currents['PD'] += contrib
            
            # Record pathway contributions
            for pw in ['DD', 'MD', 'PD']:
                pathway_contributions[pw].append((t, pathway_currents[pw]))
            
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
            
            if gc_spiked.any():
                for idx in np.where(gc_spiked)[0]:
                    spike_times.append((t, idx))
                    active_cells.add(idx)
        
        return {
            'spike_times': spike_times,
            'n_active': len(active_cells),
            'pathway_contributions': pathway_contributions
        }
    
    def _create_input_schedule(self, pattern, duration, dt):
        schedule = {}
        for pathway in ['DD', 'MD', 'PD']:
            if pathway in pattern:
                times = pattern[pathway]
                steps = [int(t / dt) for t in times if t < duration]
                schedule[pathway] = set(steps)
        return schedule


def generate_pattern(frequency, n_pulses=10, jitter=1.0, phase_offsets={'DD': 0, 'MD': 3, 'PD': 1.5}):
    """Generate input pattern with configurable phases."""
    interval = 1000.0 / frequency
    pattern = {'DD': [], 'MD': [], 'PD': []}
    
    for i in range(n_pulses):
        base_time = i * interval + 50
        for pathway in ['DD', 'MD', 'PD']:
            phase = phase_offsets[pathway]
            pattern[pathway].append(base_time + phase + np.random.randn() * jitter)
    
    return pattern


# ============================================================================
# INVESTIGATION EXPERIMENTS
# ============================================================================

def experiment_1_fine_scan(n_trials=100):
    """Ultra-fine scan 10-16Hz to pinpoint exact peak."""
    print("\nEXPERIMENT 1: Ultra-fine frequency scan (10-16Hz)")
    print("-" * 70)
    
    frequencies = np.arange(10, 16.5, 0.25)
    results = []
    
    for freq in frequencies:
        trials = []
        for trial in range(n_trials):
            net = InvestigativeNetwork(frequency=freq)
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
        
        print(f"{freq:.2f}Hz: {mean_active:.1f}±{std_active:.1f} (CV={cv:.3f})")
    
    return results


def experiment_2_pathway_isolation(frequencies=[11.8, 13.5], n_trials=100):
    """Test each pathway in isolation."""
    print("\nEXPERIMENT 2: Pathway isolation")
    print("-" * 70)
    
    conditions = [
        {'name': 'All pathways', 'DD': True, 'MD': True, 'PD': True},
        {'name': 'DD only', 'DD': True, 'MD': False, 'PD': False},
        {'name': 'MD only', 'DD': False, 'MD': True, 'PD': False},
        {'name': 'PD only', 'DD': False, 'MD': False, 'PD': True},
        {'name': 'DD+PD', 'DD': True, 'MD': False, 'PD': True},
        {'name': 'DD+MD', 'DD': True, 'MD': True, 'PD': False},
    ]
    
    results = []
    
    for freq in frequencies:
        print(f"\n{freq}Hz:")
        for cond in conditions:
            use_pw = {k: v for k, v in cond.items() if k in ['DD', 'MD', 'PD']}
            
            trials = []
            for trial in range(n_trials):
                net = InvestigativeNetwork(frequency=freq, use_pathways=use_pw)
                pattern = generate_pattern(freq, 10, 1.0)
                result = net.simulate_pattern(pattern)
                trials.append(result['n_active'])
            
            mean_active = np.mean(trials)
            std_active = np.std(trials)
            cv = std_active / mean_active if mean_active > 0 else 1.0
            
            results.append({
                'frequency': freq,
                'condition': cond['name'],
                'mean': mean_active,
                'std': std_active,
                'cv': cv
            })
            
            print(f"  {cond['name']:15s}: {mean_active:.1f}±{std_active:.1f} (CV={cv:.3f})")
    
    return results


def experiment_3_phase_effects(frequencies=[11.8, 13.5], n_trials=100):
    """Test effect of phase offsets."""
    print("\nEXPERIMENT 3: Phase offset effects")
    print("-" * 70)
    
    phase_conditions = [
        {'name': 'Standard', 'DD': 0, 'MD': 3, 'PD': 1.5},
        {'name': 'Synchronous', 'DD': 0, 'MD': 0, 'PD': 0},
        {'name': 'No MD offset', 'DD': 0, 'MD': 0, 'PD': 1.5},
        {'name': 'No PD offset', 'DD': 0, 'MD': 3, 'PD': 0},
        {'name': 'Reversed', 'DD': 0, 'MD': -3, 'PD': -1.5},
    ]
    
    results = []
    
    for freq in frequencies:
        print(f"\n{freq}Hz:")
        for cond in phase_conditions:
            phases = {k: v for k, v in cond.items() if k in ['DD', 'MD', 'PD']}
            
            trials = []
            for trial in range(n_trials):
                net = InvestigativeNetwork(frequency=freq, phase_offsets=phases)
                pattern = generate_pattern(freq, 10, 1.0, phase_offsets=phases)
                result = net.simulate_pattern(pattern)
                trials.append(result['n_active'])
            
            mean_active = np.mean(trials)
            std_active = np.std(trials)
            cv = std_active / mean_active if mean_active > 0 else 1.0
            
            results.append({
                'frequency': freq,
                'condition': cond['name'],
                'mean': mean_active,
                'std': std_active,
                'cv': cv
            })
            
            print(f"  {cond['name']:15s}: {mean_active:.1f}±{std_active:.1f} (CV={cv:.3f})")
    
    return results


def experiment_4_lateral_inhibition(frequencies=[11.8, 13.5], n_trials=100):
    """Test effect of lateral inhibition strength."""
    print("\nEXPERIMENT 4: Lateral inhibition strength")
    print("-" * 70)
    
    strengths = [0.0, 0.5, 1.0, 1.5, 2.0]
    
    results = []
    
    for freq in frequencies:
        print(f"\n{freq}Hz:")
        for strength in strengths:
            trials = []
            for trial in range(n_trials):
                net = InvestigativeNetwork(frequency=freq, lateral_inh_strength=strength)
                pattern = generate_pattern(freq, 10, 1.0)
                result = net.simulate_pattern(pattern)
                trials.append(result['n_active'])
            
            mean_active = np.mean(trials)
            std_active = np.std(trials)
            cv = std_active / mean_active if mean_active > 0 else 1.0
            
            results.append({
                'frequency': freq,
                'strength': strength,
                'mean': mean_active,
                'std': std_active,
                'cv': cv
            })
            
            print(f"  Strength={strength:.1f}: {mean_active:.1f}±{std_active:.1f} (CV={cv:.3f})")
    
    return results


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_investigation_results(exp1, exp2, exp3, exp4, timestamp):
    """Create comprehensive analysis figure."""
    
    print("\nCreating investigation figure...")
    
    import pandas as pd
    
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 3, hspace=0.35, wspace=0.3)
    
    fig.suptitle('13.5Hz vs 11.8Hz Mystery Investigation\n' +
                 'Why does MS resonance shift from predicted 11.8Hz to observed 13.5Hz?',
                 fontsize=14, fontweight='bold')
    
    # Experiment 1: Fine scan
    ax1 = fig.add_subplot(gs[0, :])
    df1 = pd.DataFrame(exp1)
    
    ax1.plot(df1['frequency'], df1['cv'], 'o-', linewidth=2, markersize=8, color='steelblue')
    ax1.axvline(x=11.8, color='green', linestyle='-', linewidth=2, label='Predicted (11.8Hz)')
    ax1.axvline(x=13.5, color='red', linestyle='-', linewidth=2, label='Observed (13.5Hz)')
    
    # Find and mark peak
    peak_idx = df1['cv'].idxmax()
    peak_freq = df1.loc[peak_idx, 'frequency']
    peak_cv = df1.loc[peak_idx, 'cv']
    ax1.plot(peak_freq, peak_cv, 'v', markersize=15, color='red')
    ax1.text(peak_freq, peak_cv + 0.01, f'{peak_freq:.2f}Hz\nCV={peak_cv:.3f}',
            ha='center', fontsize=10, fontweight='bold')
    
    ax1.set_xlabel('Frequency (Hz)', fontsize=12)
    ax1.set_ylabel('CV (Trial-to-Trial Variability)', fontsize=12)
    ax1.set_title('Exp 1: Ultra-Fine Scan (10-16Hz)', fontweight='bold', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Experiment 2: Pathway isolation at 11.8Hz
    ax2 = fig.add_subplot(gs[1, 0])
    df2 = pd.DataFrame(exp2)
    df2_11_8 = df2[df2['frequency'] == 11.8]
    
    conditions = df2_11_8['condition'].values
    cvs = df2_11_8['cv'].values
    
    # Grayscale colors with hatching patterns
    color_map = {
        'All pathways': ('#808080', 'xxxx'),  # Medium gray, cross hatch
        'DD only': ('#404040', ''),           # Dark gray, no hatch
        'MD only': ('#808080', ''),           # Medium gray, no hatch
        'PD only': ('#B0B0B0', ''),           # Light gray, no hatch
        'DD+PD': ('#404040', '\\\\\\\\'),     # Dark gray, backslash
        'DD+MD': ('#404040', '////'),         # Dark gray, forward slash
    }
    
    colors = [color_map.get(c, ('#808080', ''))[0] for c in conditions]
    hatches = [color_map.get(c, ('#808080', ''))[1] for c in conditions]
    
    bars = ax2.barh(range(len(conditions)), cvs, color=colors, edgecolor='black', linewidth=1.2)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax2.set_yticks(range(len(conditions)))
    ax2.set_yticklabels(conditions, fontsize=9)
    ax2.set_xlabel('CV')
    ax2.set_title('Exp 2A: Pathway Isolation (11.8Hz)', fontweight='bold', fontsize=10)
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Experiment 2: Pathway isolation at 13.5Hz
    ax3 = fig.add_subplot(gs[1, 1])
    df2_13_5 = df2[df2['frequency'] == 13.5]
    
    conditions = df2_13_5['condition'].values
    cvs = df2_13_5['cv'].values
    
    # Same color scheme as Exp2A
    color_map = {
        'All pathways': ('#808080', 'xxxx'),
        'DD only': ('#404040', ''),
        'MD only': ('#808080', ''),
        'PD only': ('#B0B0B0', ''),
        'DD+PD': ('#404040', '\\\\\\\\'),
        'DD+MD': ('#404040', '////'),
    }
    
    colors = [color_map.get(c, ('#808080', ''))[0] for c in conditions]
    hatches = [color_map.get(c, ('#808080', ''))[1] for c in conditions]
    
    bars = ax3.barh(range(len(conditions)), cvs, color=colors, edgecolor='black', linewidth=1.2)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax3.set_yticks(range(len(conditions)))
    ax3.set_yticklabels(conditions, fontsize=9)
    ax3.set_xlabel('CV')
    ax3.set_title('Exp 2B: Pathway Isolation (13.5Hz)', fontweight='bold', fontsize=10)
    ax3.grid(True, alpha=0.3, axis='x')
    
    # Experiment 3: Phase effects
    ax4 = fig.add_subplot(gs[1, 2])
    df3 = pd.DataFrame(exp3)
    
    conditions = df3['condition'].unique()
    x = np.arange(len(conditions))
    width = 0.35
    
    cv_11_8 = [df3[(df3['condition'] == c) & (df3['frequency'] == 11.8)]['cv'].values[0] 
               for c in conditions]
    cv_13_5 = [df3[(df3['condition'] == c) & (df3['frequency'] == 13.5)]['cv'].values[0] 
               for c in conditions]
    
    ax4.bar(x - width/2, cv_11_8, width, label='11.8Hz', 
            color='white', edgecolor='black', linewidth=1.5)
    ax4.bar(x + width/2, cv_13_5, width, label='13.5Hz', 
            color='black', edgecolor='black', linewidth=1.5)
    
    ax4.set_xticks(x)
    ax4.set_xticklabels(conditions, rotation=45, ha='right', fontsize=8)
    ax4.set_ylabel('CV')
    ax4.set_title('Exp 3: Phase Offset Effects', fontweight='bold', fontsize=10)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Experiment 4: Lateral inhibition
    ax5 = fig.add_subplot(gs[2, 0])
    df4 = pd.DataFrame(exp4)
    
    strengths = df4['strength'].unique()
    cv_11_8 = [df4[(df4['strength'] == s) & (df4['frequency'] == 11.8)]['cv'].values[0] 
               for s in strengths]
    cv_13_5 = [df4[(df4['strength'] == s) & (df4['frequency'] == 13.5)]['cv'].values[0] 
               for s in strengths]
    
    ax5.plot(strengths, cv_11_8, 'o-', linewidth=2, markersize=8, 
            label='11.8Hz', color='black')
    ax5.plot(strengths, cv_13_5, '^--', linewidth=2, markersize=8, 
            label='13.5Hz', color='black')
    
    ax5.set_xlabel('Lateral Inhibition Strength')
    ax5.set_ylabel('CV')
    ax5.set_title('Exp 4: Lateral Inhibition', fontweight='bold', fontsize=10)
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    png_file = f'beta_mystery_investigation_{timestamp}.png'
    fig.savefig(png_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {png_file}")
    
    try:
        tiff_file = f'beta_mystery_investigation_{timestamp}.tiff'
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
    """Run all investigation experiments."""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("\nInvestigating 13.5Hz vs 11.8Hz discrepancy")
    print("MS component tau_facil=85ms predicts 11.8Hz")
    print("But we observed peak instability at 13.5Hz")
    print()
    
    # Run experiments
    exp1 = experiment_1_fine_scan(n_trials=100)
    exp2 = experiment_2_pathway_isolation(frequencies=[11.8, 13.5], n_trials=100)
    exp3 = experiment_3_phase_effects(frequencies=[11.8, 13.5], n_trials=100)
    exp4 = experiment_4_lateral_inhibition(frequencies=[11.8, 13.5], n_trials=100)
    
    # Visualize
    fig = plot_investigation_results(exp1, exp2, exp3, exp4, timestamp)
    
    # Summary
    print("\n" + "="*70)
    print("INVESTIGATION COMPLETE")
    print("="*70)
    
    import pandas as pd
    df1 = pd.DataFrame(exp1)
    peak_idx = df1['cv'].idxmax()
    peak_freq = df1.loc[peak_idx, 'frequency']
    
    print(f"\nExact peak location: {peak_freq:.2f}Hz")
    print(f"Predicted (MS tau_facil): 11.8Hz")
    print(f"Shift: {peak_freq - 11.8:+.2f}Hz ({(peak_freq - 11.8)/11.8*100:+.1f}%)")
    
    print("\n" + "="*70)
    
    return exp1, exp2, exp3, exp4


if __name__ == "__main__":
    results = main()
