#!/usr/bin/env python3
"""
BC Inhibition Parameter Optimization - Based on Original Implementation
========================================================================

Uses the exact same network structure as bc_inhibition_test_robust.py
but with systematic parameter sweep.

Key features from original:
- CompleteDGNetwork class with proper BC integration
- BC driven by DD pathway activity (not GC spikes)
- BC→GC connectivity matrix (2D array)
- Proper synaptic weight distributions

Tests:
- BC strength: 0.2, 0.5, 1.0, 1.5, 2.0
- BC connectivity: 0.05, 0.10, 0.15, 0.20, 0.25
- Frequencies: 8, 15, 30, 40 Hz
- Trials: n=5 per condition

Total: 500 simulations
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - works in any environment

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd
import itertools

print("="*70)
print("BC INHIBITION PARAMETER OPTIMIZATION - ORIGINAL IMPLEMENTATION")
print("="*70)


# ============================================================================
# SYNAPSE CLASSES (from original)
# ============================================================================

class TsodyksMarkramSynapse:
    """Tsodyks-Markram synapse model with facilitation and depression."""
    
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
    """Polysynaptic pathway with 3 components."""
    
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
    """Lateral inhibition within granule cell population."""
    
    def __init__(self, frequency):
        self.decay_time = 10.0
        self.delay = 0.8
        self.strength = 0.3 + 0.2 * (frequency / 40.0)
        self.shunting_factor = 2.0
        
    def get_inhibition(self, recent_activity):
        if len(recent_activity) == 0:
            return 0.0
        return self.strength * np.mean(recent_activity)


# ============================================================================
# GRANULE CELL POPULATION (from original)
# ============================================================================

class GranuleCellPopulation:
    """Granule cell population - exact copy from original."""
    
    def __init__(self, n_cells=1000, input_probability=0.1, frequency=20):
        self.n_cells = n_cells
        self.frequency = frequency
        
        # LIF parameters
        self.V_rest = -70.0
        self.V_thresh = -50.0
        self.tau_m = 20.0
        self.refractory_period = 2.0
        
        # State variables
        self.V = np.full(n_cells, self.V_rest)
        self.last_spike_time = np.full(n_cells, -1000.0)
        self.spike_counts = np.zeros(n_cells)
        
        # Connectivity (sparse random)
        self.connects_DD = np.random.random(n_cells) < input_probability
        self.connects_MD = np.random.random(n_cells) < input_probability
        self.connects_PD = np.random.random(n_cells) < input_probability * 0.5
        
        # Synaptic weights (lognormal distribution)
        self.weights_DD = np.random.lognormal(0, 0.3, n_cells) * self.connects_DD
        self.weights_MD = np.random.lognormal(0, 0.3, n_cells) * self.connects_MD
        self.weights_PD = np.random.lognormal(0, 0.3, n_cells) * self.connects_PD
        
        # Create synapses for each cell
        self.synapses_DD = [TsodyksMarkramSynapse(248, 133, 0.20, f"DD_{i}") 
                           for i in range(n_cells)]
        self.synapses_MD = [TsodyksMarkramSynapse(3977, 27, 0.30, f"MD_{i}") 
                           for i in range(n_cells)]
        self.synapses_PD = [DecomposedPDSynapse(frequency) 
                           for i in range(n_cells)]
        
    def update(self, synaptic_inputs, dt, current_time, inhibitory_input=0.0):
        """Update population state for one timestep."""
        
        # Check refractory period
        refractory = (current_time - self.last_spike_time) < self.refractory_period
        
        # Leak current
        leak = -(self.V - self.V_rest) / self.tau_m
        
        # Total input with 50x amplification
        dV = (leak + synaptic_inputs * 50.0 - inhibitory_input) * dt
        self.V += dV
        
        # Detect spikes
        spiked = (self.V >= self.V_thresh) & ~refractory
        
        # Reset spiked cells
        self.V[spiked] = self.V_rest
        self.last_spike_time[spiked] = current_time
        self.spike_counts[spiked] += 1
        
        return spiked
    
    def reset(self):
        """Reset population to baseline state."""
        self.V = np.full(self.n_cells, self.V_rest)
        self.last_spike_time = np.full(self.n_cells, -1000.0)
        self.spike_counts = np.zeros(self.n_cells)
        
        for i in range(self.n_cells):
            self.synapses_DD[i].reset()
            self.synapses_MD[i].reset()
            self.synapses_PD[i].reset()


# ============================================================================
# BASKET CELL POPULATION (from original)
# ============================================================================

class BasketCellPopulation:
    """Population of basket cells providing feedforward inhibition."""
    
    def __init__(self, n_cells=100, input_probability=0.8):
        self.n_cells = n_cells
        
        # Faster dynamics than granule cells
        self.V_rest = -70.0
        self.V_thresh = -45.0  # Lower threshold
        self.tau_m = 10.0  # Faster membrane
        self.refractory_period = 1.0  # Shorter refractory
        
        # State variables
        self.V = np.full(n_cells, self.V_rest)
        self.last_spike_time = np.full(n_cells, -1000.0)
        self.spike_counts = np.zeros(n_cells)
        
        # Strong PP → BC connectivity
        self.connects_PP = np.random.random(n_cells) < input_probability
        self.synaptic_weights = np.random.lognormal(0, 0.2, n_cells) * self.connects_PP
        
    def update(self, excitatory_input, dt, current_time):
        """Update basket cell population."""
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
        """Reset to baseline."""
        self.V = np.full(self.n_cells, self.V_rest)
        self.last_spike_time = np.full(self.n_cells, -1000.0)
        self.spike_counts = np.zeros(self.n_cells)


# ============================================================================
# COMPLETE DG NETWORK (from original)
# ============================================================================

class CompleteDGNetwork:
    """Complete dentate gyrus network with BC inhibition."""
    
    def __init__(self, n_granule_cells=1000, frequency=20, input_probability=0.1,
                 use_basket_cells=False, bc_strength=0.5, bc_connectivity=0.1):
        
        self.n_gc = n_granule_cells
        self.frequency = frequency
        self.use_basket_cells = use_basket_cells
        
        # Create granule cell population
        self.population = GranuleCellPopulation(n_granule_cells, input_probability, frequency)
        
        # Create basket cells if requested
        if use_basket_cells:
            n_bc = int(n_granule_cells * 0.1)
            self.basket_cells = BasketCellPopulation(n_cells=n_bc, input_probability=0.8)
            
            # BC → GC connectivity (2D matrix)
            self.bc_to_gc_connections = np.random.random((n_bc, n_granule_cells)) < bc_connectivity
            self.bc_inhibitory_strength = bc_strength
        else:
            self.basket_cells = None
        
        # Lateral inhibition
        self.lateral_inhibition = LateralInhibition(frequency)
    
    def _create_input_schedule(self, pattern, duration, dt):
        """Create timestep-based input schedule."""
        schedule = {}
        for pathway in ['DD', 'MD', 'PD']:
            if pathway in pattern:
                schedule[pathway] = set()
                for spike_time in pattern[pathway]:
                    step = int(spike_time / dt)
                    if 0 <= step < int(duration / dt):
                        schedule[pathway].add(step)
        return schedule
    
    def simulate_pattern(self, pattern, duration=500, dt=1.0):
        """
        Simulate network response to input pattern.
        
        This is the EXACT implementation from the original script.
        """
        # Reset network
        self.population.reset()
        if self.basket_cells is not None:
            self.basket_cells.reset()
        
        spike_times = []
        active_cells = set()
        dd_activity_buffer = []
        
        # Create input schedule
        input_schedule = self._create_input_schedule(pattern, duration, dt)
        
        # Run simulation
        for step, t in enumerate(np.arange(0, duration, dt)):
            synaptic_inputs = np.zeros(self.population.n_cells)
            
            # Process pathway inputs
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
            
            # Update synapses even without spikes
            for i in range(self.population.n_cells):
                if self.population.connects_DD[i]:
                    self.population.synapses_DD[i].get_current(False, t, dt)
                if self.population.connects_MD[i]:
                    self.population.synapses_MD[i].get_current(False, t, dt)
                if self.population.connects_PD[i]:
                    self.population.synapses_PD[i].get_current(False, t, dt)
            
            # Lateral inhibition
            lateral_inh = self.lateral_inhibition.get_inhibition(dd_activity_buffer[-100:])
            
            # Basket cell inhibition (CRITICAL: driven by DD activity, not GC spikes)
            bc_inhibition = np.zeros(self.population.n_cells)
            if self.basket_cells is not None and len(dd_activity_buffer) > 0:
                bc_input = np.mean(dd_activity_buffer[-10:]) if len(dd_activity_buffer) >= 10 else 0.0
                bc_spiked = self.basket_cells.update(bc_input, dt, t)
                
                if bc_spiked.any():
                    for bc_idx in np.where(bc_spiked)[0]:
                        bc_inhibition += self.bc_to_gc_connections[bc_idx] * self.bc_inhibitory_strength
            
            # Total inhibition
            total_inhibition = lateral_inh + bc_inhibition
            
            # Update granule cells
            gc_spiked = self.population.update(synaptic_inputs, dt, t, total_inhibition)
            
            # Record spikes
            if gc_spiked.any():
                for idx in np.where(gc_spiked)[0]:
                    spike_times.append((t, idx))
                    active_cells.add(idx)
        
        # Calculate results
        n_active = len(active_cells)
        sparseness = 1.0 - (n_active / self.n_gc)
        total_spikes = len(spike_times)
        
        results = {
            'spike_times': spike_times,
            'n_active': n_active,
            'sparseness': sparseness,
            'total_spikes': total_spikes
        }
        
        # Add BC info if used
        if self.basket_cells is not None:
            n_active_bcs = np.sum(self.basket_cells.spike_counts > 0)
            total_bc_spikes = np.sum(self.basket_cells.spike_counts)
            results['n_active_bcs'] = n_active_bcs
            results['total_bc_spikes'] = int(total_bc_spikes)
        
        return results


# ============================================================================
# PATTERN GENERATION
# ============================================================================

def generate_pattern(frequency, n_pulses=10, jitter=1.0):
    """Generate rhythmic input pattern."""
    interval = 1000.0 / frequency
    
    phase_offsets = {
        'DD': 0.0,
        'MD': 3.0,
        'PD': 1.5
    }
    
    pattern = {'DD': [], 'MD': [], 'PD': []}
    
    for i in range(n_pulses):
        base_time = i * interval + 50
        
        for pathway, phase in phase_offsets.items():
            jittered_time = base_time + phase + np.random.randn() * jitter
            pattern[pathway].append(max(0, jittered_time))
    
    return pattern


# ============================================================================
# PARAMETER SWEEP
# ============================================================================

def parameter_sweep(n_trials=100):
    """
    Systematic parameter sweep using the original implementation.
    """
    
    print(f"\nStarting parameter sweep with n={n_trials} trials per condition...")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Parameter ranges
    bc_strengths = [0.2, 0.5, 1.0, 1.5, 2.0]
    bc_connectivities = [0.05, 0.10, 0.15, 0.20, 0.25]
    frequencies = [8, 15, 30, 40]
    
    total_conditions = len(bc_strengths) * len(bc_connectivities) * len(frequencies)
    total_sims = total_conditions * n_trials
    
    print(f"Total conditions: {total_conditions}")
    print(f"Total simulations: {total_sims}")
    print("="*70)
    
    all_results = []
    sim_count = 0
    
    for bc_str, bc_conn, freq in itertools.product(bc_strengths, bc_connectivities, frequencies):
        
        print(f"\nCondition: BC_str={bc_str:.1f}, BC_conn={bc_conn:.2f}, Freq={freq}Hz")
        
        condition_results = []
        
        for trial in range(n_trials):
            # Generate pattern
            pattern = generate_pattern(freq, n_pulses=10, jitter=1.0)
            
            # WITHOUT basket cells
            net_no_bc = CompleteDGNetwork(
                n_granule_cells=1000,
                frequency=freq,
                input_probability=0.1,
                use_basket_cells=False
            )
            result_no_bc = net_no_bc.simulate_pattern(pattern)
            
            # WITH basket cells
            net_with_bc = CompleteDGNetwork(
                n_granule_cells=1000,
                frequency=freq,
                input_probability=0.1,
                use_basket_cells=True,
                bc_strength=bc_str,
                bc_connectivity=bc_conn
            )
            result_with_bc = net_with_bc.simulate_pattern(pattern)
            
            # Calculate reduction (with safety check)
            if result_no_bc['n_active'] > 0:
                reduction = 100 * (result_no_bc['n_active'] - result_with_bc['n_active']) / result_no_bc['n_active']
            else:
                reduction = 0.0
            
            condition_results.append({
                'bc_strength': bc_str,
                'bc_connectivity': bc_conn,
                'frequency': freq,
                'trial': trial,
                'no_bc_active': result_no_bc['n_active'],
                'with_bc_active': result_with_bc['n_active'],
                'reduction_pct': reduction,
                'no_bc_sparseness': result_no_bc['sparseness'],
                'with_bc_sparseness': result_with_bc['sparseness'],
                'n_active_bcs': result_with_bc.get('n_active_bcs', 0),
                'total_bc_spikes': result_with_bc.get('total_bc_spikes', 0)
            })
            
            sim_count += 1
            
            if trial == 0:
                print(f"  Trial 1: NoBC={result_no_bc['n_active']:3d}, "
                      f"WithBC={result_with_bc['n_active']:3d}, "
                      f"Red={reduction:5.1f}%")
        
        # Calculate statistics
        avg_reduction = np.mean([r['reduction_pct'] for r in condition_results])
        std_reduction = np.std([r['reduction_pct'] for r in condition_results])
        
        print(f"  Average: {avg_reduction:5.1f}% ± {std_reduction:5.1f}% | "
              f"Progress: {sim_count}/{total_sims}")
        
        all_results.extend(condition_results)
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return all_results


# ============================================================================
# ANALYSIS
# ============================================================================

def analyze_results(results_df):
    """Analyze parameter sweep results."""
    
    print("\n" + "="*70)
    print("ANALYSIS: Finding Optimal Parameters")
    print("="*70)
    
    grouped = results_df.groupby(['bc_strength', 'bc_connectivity', 'frequency'])
    
    stats = grouped.agg({
        'reduction_pct': ['mean', 'std'],
        'with_bc_active': ['mean', 'std'],
        'n_active_bcs': ['mean', 'std']
    }).reset_index()
    
    stats.columns = ['bc_strength', 'bc_connectivity', 'frequency',
                     'reduction_mean', 'reduction_std',
                     'active_mean', 'active_std',
                     'bc_active_mean', 'bc_active_std']
    
    stats['reduction_cv'] = stats['reduction_std'] / (stats['reduction_mean'].abs() + 1e-6)
    
    print("\n📊 Best configurations by frequency:\n")
    
    for freq in [8, 15, 30, 40]:
        freq_data = stats[stats['frequency'] == freq].copy()
        freq_data['score'] = freq_data['reduction_mean'] - 0.5 * freq_data['reduction_cv']
        best = freq_data.loc[freq_data['score'].idxmax()]
        
        print(f"{freq}Hz:")
        print(f"  Best: BC_str={best['bc_strength']:.1f}, BC_conn={best['bc_connectivity']:.2f}")
        print(f"  Reduction: {best['reduction_mean']:.1f}% ± {best['reduction_std']:.1f}%")
        print(f"  CV: {best['reduction_cv']:.2f}")
        print()
    
    return stats


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_parameter_heatmaps(stats_df, timestamp):
    """Create heatmaps showing parameter effects."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('BC Parameter Optimization Results (Original Implementation)', 
                 fontsize=16, fontweight='bold')
    
    frequencies = [8, 15, 30, 40]
    freq_labels = ['8Hz (Theta)', '15Hz (Beta)', '30Hz (Gamma)', '40Hz (Gamma)']
    
    bc_strengths = sorted(stats_df['bc_strength'].unique())
    bc_connectivities = sorted(stats_df['bc_connectivity'].unique())
    
    for idx, (freq, label) in enumerate(zip(frequencies, freq_labels)):
        ax = axes[idx // 2, idx % 2]
        
        freq_data = stats_df[stats_df['frequency'] == freq]
        
        pivot = freq_data.pivot(
            index='bc_connectivity',
            columns='bc_strength',
            values='reduction_mean'
        )
        
        im = ax.imshow(pivot.values, cmap='RdBu_r', aspect='auto',
                      vmin=-20, vmax=60, origin='lower')
        
        ax.set_xticks(range(len(bc_strengths)))
        ax.set_xticklabels([f'{s:.1f}' for s in bc_strengths])
        ax.set_xlabel('BC Strength')
        
        ax.set_yticks(range(len(bc_connectivities)))
        ax.set_yticklabels([f'{c:.2f}' for c in bc_connectivities])
        ax.set_ylabel('BC Connectivity')
        
        ax.set_title(label, fontweight='bold')
        
        for i in range(len(bc_connectivities)):
            for j in range(len(bc_strengths)):
                text = ax.text(j, i, f'{pivot.values[i, j]:.0f}',
                             ha="center", va="center", color="black", fontsize=8)
        
        plt.colorbar(im, ax=ax, label='Reduction (%)')
    
    plt.tight_layout()
    
    filename = f'bc_parameter_heatmaps_final_{timestamp}.png'
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {filename}")
    
    return fig


def plot_optimal_comparison(results_df, optimal_params, timestamp):
    """Plot comparison using optimal parameters."""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Optimal BC Parameters Performance (Original Implementation)', 
                 fontsize=14, fontweight='bold')
    
    frequencies = [8, 15, 30, 40]
    freq_labels = ['Theta\n8Hz', 'Beta\n15Hz', 'Gamma\n30Hz', 'Gamma\n40Hz']
    
    reduction_means = []
    reduction_stds = []
    active_means = []
    active_stds = []
    
    for freq in frequencies:
        params = optimal_params[freq]
        data = results_df[
            (results_df['frequency'] == freq) &
            (results_df['bc_strength'] == params['bc_strength']) &
            (results_df['bc_connectivity'] == params['bc_connectivity'])
        ]
        
        reduction_means.append(data['reduction_pct'].mean())
        reduction_stds.append(data['reduction_pct'].std())
        active_means.append(data['with_bc_active'].mean())
        active_stds.append(data['with_bc_active'].std())
    
    # Panel A
    ax1 = axes[0, 0]
    x = np.arange(len(frequencies))
    
    # Grayscale with hatching patterns (matching previous scripts)
    color_map = {
        'Theta\n8Hz': ('#5a5a5a', '////'),       # Dark gray, forward slash
        'Beta\n15Hz': ('#404040', '\\\\\\\\'),   # Darkest gray, backslash
        'Gamma\n30Hz': ('#6a6a6a', '----'),      # Medium-dark gray, horizontal
        'Gamma\n40Hz': ('#808080', 'xxxx')       # Medium gray, cross hatch
    }
    
    colors = [color_map.get(label, ('#808080', ''))[0] for label in freq_labels]
    hatches = [color_map.get(label, ('#808080', ''))[1] for label in freq_labels]
    
    bars = ax1.bar(x, reduction_means, yerr=reduction_stds, capsize=5, 
                   color=colors, edgecolor='black', linewidth=1.5)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax1.set_xlabel('Frequency Band')
    ax1.set_ylabel('Activity Reduction (%)')
    ax1.set_title('A. Optimal BC Effectiveness', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(freq_labels)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    # Panel B
    ax2 = axes[0, 1]
    bars = ax2.bar(x, active_means, yerr=active_stds, capsize=5, 
                   color=colors, edgecolor='black', linewidth=1.5)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax2.set_xlabel('Frequency Band')
    ax2.set_ylabel('Active GCs with BC')
    ax2.set_title('B. Population Activity', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(freq_labels)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Panel C
    ax3 = axes[1, 0]
    bc_str_values = [optimal_params[f]['bc_strength'] for f in frequencies]
    bc_conn_values = [optimal_params[f]['bc_connectivity'] * 100 for f in frequencies]
    
    x_pos = np.arange(len(frequencies))
    width = 0.35
    
    ax3.bar(x_pos - width/2, bc_str_values, width, label='BC Strength', 
            color='white', edgecolor='black', linewidth=1.5)
    ax3.bar(x_pos + width/2, bc_conn_values, width, label='BC Connectivity (%)', 
            color='black', edgecolor='black', linewidth=1.5)
    ax3.set_xlabel('Frequency Band')
    ax3.set_ylabel('Parameter Value')
    ax3.set_title('C. Optimal Parameters', fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(freq_labels)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Panel D
    ax4 = axes[1, 1]
    cvs = [reduction_stds[i] / (abs(reduction_means[i]) + 1e-6) for i in range(len(frequencies))]
    bars = ax4.bar(x, cvs, color=colors, edgecolor='black', linewidth=1.5)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax4.set_xlabel('Frequency Band')
    ax4.set_ylabel('Coefficient of Variation')
    ax4.set_title('D. Result Stability', fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(freq_labels)
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.axhline(y=0.3, color='red', linestyle='--', alpha=0.5, label='Target (CV=0.3)')
    ax4.legend()
    
    plt.tight_layout()
    
    filename = f'bc_optimal_parameters_final_{timestamp}.png'
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    
    return fig


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution."""
    
    print("\nStarting BC parameter optimization...")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Run parameter sweep
    results = parameter_sweep(n_trials=100)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Save raw data
    raw_filename = f'bc_parameter_sweep_raw_final_{timestamp}.csv'
    results_df.to_csv(raw_filename, index=False)
    print(f"\n✓ Saved raw data: {raw_filename}")
    
    # Analyze results
    stats_df = analyze_results(results_df)
    
    # Save statistics
    stats_filename = f'bc_parameter_sweep_stats_final_{timestamp}.csv'
    stats_df.to_csv(stats_filename, index=False)
    print(f"✓ Saved statistics: {stats_filename}")
    
    # Find optimal parameters
    optimal_params = {}
    for freq in [8, 15, 30, 40]:
        freq_data = stats_df[stats_df['frequency'] == freq].copy()
        freq_data['score'] = freq_data['reduction_mean'] - 0.5 * freq_data['reduction_cv']
        best = freq_data.loc[freq_data['score'].idxmax()]
        optimal_params[freq] = {
            'bc_strength': best['bc_strength'],
            'bc_connectivity': best['bc_connectivity'],
            'reduction': best['reduction_mean'],
            'cv': best['reduction_cv']
        }
    
    # Visualization
    fig1 = plot_parameter_heatmaps(stats_df, timestamp)
    fig2 = plot_optimal_comparison(results_df, optimal_params, timestamp)
    
    # Summary
    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE")
    print("="*70)
    print("\n📋 OPTIMAL PARAMETERS:\n")
    for freq in [8, 15, 30, 40]:
        params = optimal_params[freq]
        print(f"{freq}Hz:")
        print(f"  BC Strength: {params['bc_strength']:.1f}")
        print(f"  BC Connectivity: {params['bc_connectivity']:.2f} ({params['bc_connectivity']*100:.0f}%)")
        print(f"  Reduction: {params['reduction']:.1f}%")
        print(f"  CV: {params['cv']:.2f}")
        print()
    
    return results_df, stats_df, optimal_params


if __name__ == "__main__":
    results_df, stats_df, optimal = main()
