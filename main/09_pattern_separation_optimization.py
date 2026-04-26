#!/usr/bin/env python3
"""
Pattern Separation Parameter Optimization - CORRECTED VERSION
==============================================================

Based on the working CompleteDGNetwork implementation.

Tests how different parameters affect pattern separation:
1. Input overlap (50%, 60%, 70%, 80%)
2. Lateral inhibition strength (0.5x, 1.0x, 1.5x, 2.0x)
3. Frequency (8, 15, 30, 40 Hz)

Pattern separation index: 1 - (overlap_output / overlap_input)
- Higher values = better separation
- 0 = no separation
- Negative = orthogonalization failed
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - works in any environment

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd
import itertools

print("="*70)
print("PATTERN SEPARATION OPTIMIZATION - CORRECTED VERSION")
print("="*70)


# ============================================================================
# SYNAPSE CLASSES (from original)
# ============================================================================

class TsodyksMarkramSynapse:
    """Tsodyks-Markram synapse model."""
    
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
    """Polysynaptic pathway."""
    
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
    """Lateral inhibition with adjustable strength."""
    
    def __init__(self, frequency, strength_multiplier=1.0):
        self.decay_time = 10.0
        self.delay = 0.8
        base_strength = 0.3 + 0.2 * (frequency / 40.0)
        self.strength = base_strength * strength_multiplier
        self.shunting_factor = 2.0
        
    def get_inhibition(self, recent_activity):
        if len(recent_activity) == 0:
            return 0.0
        return self.strength * np.mean(recent_activity)


# ============================================================================
# GRANULE CELL POPULATION
# ============================================================================

class GranuleCellPopulation:
    """Granule cell population."""
    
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
        
        # Create synapses
        self.synapses_DD = [TsodyksMarkramSynapse(248, 133, 0.20, f"DD_{i}") 
                           for i in range(n_cells)]
        self.synapses_MD = [TsodyksMarkramSynapse(3977, 27, 0.30, f"MD_{i}") 
                           for i in range(n_cells)]
        self.synapses_PD = [DecomposedPDSynapse(frequency) 
                           for i in range(n_cells)]
        
    def update(self, synaptic_inputs, dt, current_time, inhibitory_input=0.0):
        """Update population state."""
        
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
        """Reset population."""
        self.V = np.full(self.n_cells, self.V_rest)
        self.last_spike_time = np.full(self.n_cells, -1000.0)
        self.spike_counts = np.zeros(self.n_cells)
        
        for i in range(self.n_cells):
            self.synapses_DD[i].reset()
            self.synapses_MD[i].reset()
            self.synapses_PD[i].reset()


# ============================================================================
# NETWORK FOR PATTERN SEPARATION
# ============================================================================

class DGNetworkForSeparation:
    """DG network configured for pattern separation testing."""
    
    def __init__(self, n_granule_cells=1000, frequency=20, input_probability=0.1,
                 lateral_inhibition_multiplier=1.0):
        
        self.n_gc = n_granule_cells
        self.frequency = frequency
        
        # Create population
        self.population = GranuleCellPopulation(n_granule_cells, input_probability, frequency)
        
        # Lateral inhibition with adjustable strength
        self.lateral_inhibition = LateralInhibition(frequency, lateral_inhibition_multiplier)
    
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
        """Simulate network response to input pattern."""
        
        self.population.reset()
        
        spike_times = []
        active_cells = set()
        dd_activity_buffer = []
        
        input_schedule = self._create_input_schedule(pattern, duration, dt)
        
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
            
            # Update synapses
            for i in range(self.population.n_cells):
                if self.population.connects_DD[i]:
                    self.population.synapses_DD[i].get_current(False, t, dt)
                if self.population.connects_MD[i]:
                    self.population.synapses_MD[i].get_current(False, t, dt)
                if self.population.connects_PD[i]:
                    self.population.synapses_PD[i].get_current(False, t, dt)
            
            # Lateral inhibition
            lateral_inh = self.lateral_inhibition.get_inhibition(dd_activity_buffer[-100:])
            
            # Update granule cells
            gc_spiked = self.population.update(synaptic_inputs, dt, t, lateral_inh)
            
            # Record spikes
            if gc_spiked.any():
                for idx in np.where(gc_spiked)[0]:
                    spike_times.append((t, idx))
                    active_cells.add(idx)
        
        return {
            'spike_times': spike_times,
            'active_cells': active_cells,
            'n_active': len(active_cells)
        }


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


def create_overlapping_patterns(base_pattern, overlap_fraction):
    """
    Create two patterns with specified overlap.
    
    Parameters:
    -----------
    base_pattern : dict
        Base pattern
    overlap_fraction : float
        Fraction of timing overlap (0.5 = 50%, etc.)
    
    Returns:
    --------
    pattern_A, pattern_B : dict
        Two overlapping patterns
    """
    pattern_A = base_pattern.copy()
    pattern_B = {'DD': [], 'MD': [], 'PD': []}
    
    for pathway in ['DD', 'MD', 'PD']:
        n_spikes = len(base_pattern[pathway])
        n_shared = int(n_spikes * overlap_fraction)
        
        # First n_shared spikes are identical
        pattern_B[pathway] = base_pattern[pathway][:n_shared].copy()
        
        # Remaining spikes are shifted
        for i in range(n_shared, n_spikes):
            shifted_time = base_pattern[pathway][i] + np.random.randn() * 5.0
            pattern_B[pathway].append(max(0, shifted_time))
    
    return pattern_A, pattern_B


def calculate_separation_index(active_A, active_B):
    """
    Calculate pattern separation index.
    
    Returns:
    --------
    separation_index : float
        1 - (output_overlap / input_overlap)
    """
    if len(active_A) == 0 or len(active_B) == 0:
        return 0.0
    
    overlap = len(active_A & active_B)
    union = len(active_A | active_B)
    
    if union == 0:
        return 0.0
    
    output_overlap = overlap / union
    
    return output_overlap  # Return raw overlap for now


# ============================================================================
# PARAMETER SWEEP
# ============================================================================

def parameter_sweep(n_trials=100):
    """
    Test pattern separation across parameters.
    """
    
    print(f"\nStarting pattern separation sweep with n={n_trials} trials...")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Parameter ranges
    input_overlaps = [0.5, 0.6, 0.7, 0.8]
    lateral_inh_multipliers = [0.5, 1.0, 1.5, 2.0]
    frequencies = [8, 15, 30, 40]
    
    total_conditions = len(input_overlaps) * len(lateral_inh_multipliers) * len(frequencies)
    total_sims = total_conditions * n_trials
    
    print(f"Total conditions: {total_conditions}")
    print(f"Total simulations: {total_sims}")
    print("="*70)
    
    all_results = []
    sim_count = 0
    
    for overlap, lat_inh, freq in itertools.product(input_overlaps, 
                                                     lateral_inh_multipliers, 
                                                     frequencies):
        
        print(f"\nCondition: Overlap={overlap:.1f}, LatInh={lat_inh:.1f}x, Freq={freq}Hz")
        
        condition_results = []
        
        for trial in range(n_trials):
            # Generate base pattern
            base_pattern = generate_pattern(freq, n_pulses=10, jitter=1.0)
            
            # Create overlapping patterns
            pattern_A, pattern_B = create_overlapping_patterns(base_pattern, overlap)
            
            # Create network
            net = DGNetworkForSeparation(
                n_granule_cells=1000,
                frequency=freq,
                input_probability=0.1,
                lateral_inhibition_multiplier=lat_inh
            )
            
            # Simulate both patterns
            result_A = net.simulate_pattern(pattern_A)
            result_B = net.simulate_pattern(pattern_B)
            
            # Calculate separation
            separation = calculate_separation_index(
                result_A['active_cells'],
                result_B['active_cells']
            )
            
            condition_results.append({
                'input_overlap': overlap,
                'lateral_inh_mult': lat_inh,
                'frequency': freq,
                'trial': trial,
                'n_active_A': result_A['n_active'],
                'n_active_B': result_B['n_active'],
                'output_overlap': separation,
                'separation_index': 1.0 - separation  # Higher = better separation
            })
            
            sim_count += 1
            
            if trial == 0:
                print(f"  Trial 1: A={result_A['n_active']:3d}, "
                      f"B={result_B['n_active']:3d}, "
                      f"Sep={1.0-separation:.3f}")
        
        # Statistics
        avg_sep = np.mean([r['separation_index'] for r in condition_results])
        std_sep = np.std([r['separation_index'] for r in condition_results])
        
        print(f"  Average Sep: {avg_sep:.3f} ± {std_sep:.3f} | "
              f"Progress: {sim_count}/{total_sims}")
        
        all_results.extend(condition_results)
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return all_results


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_results(results_df, timestamp):
    """Plot pattern separation results."""
    
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Pattern Separation Parameter Optimization', 
                 fontsize=16, fontweight='bold')
    
    # Group by parameters
    grouped = results_df.groupby(['input_overlap', 'lateral_inh_mult', 'frequency'])
    stats = grouped['separation_index'].agg(['mean', 'std']).reset_index()
    
    # Panel A: Input overlap effect
    ax1 = plt.subplot(2, 4, 1)
    
    # Grayscale with different markers
    style_map = {
        8: ('#5a5a5a', 'o', 'Theta 8Hz'),
        15: ('#404040', 's', 'Beta 15Hz'),
        30: ('#6a6a6a', '^', 'Gamma 30Hz'),
        40: ('#808080', 'v', 'Gamma 40Hz')
    }
    
    for freq in [8, 15, 30, 40]:
        freq_data = stats[stats['frequency'] == freq]
        overlap_avg = freq_data.groupby('input_overlap')['mean'].mean()
        color, marker, label = style_map[freq]
        ax1.plot(overlap_avg.index, overlap_avg.values, 
                marker=marker, linestyle='-', color=color, 
                label=label, linewidth=2, markersize=7)
    ax1.set_xlabel('Input Overlap')
    ax1.set_ylabel('Separation Index')
    ax1.set_title('A. Input Overlap Effect', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Panel B: Lateral inhibition effect
    ax2 = plt.subplot(2, 4, 2)
    for freq in [8, 15, 30, 40]:
        freq_data = stats[stats['frequency'] == freq]
        inh_avg = freq_data.groupby('lateral_inh_mult')['mean'].mean()
        color, marker, label = style_map[freq]
        ax2.plot(inh_avg.index, inh_avg.values, 
                marker=marker, linestyle='-', color=color,
                label=label, linewidth=2, markersize=7)
    ax2.set_xlabel('Lateral Inhibition Multiplier')
    ax2.set_ylabel('Separation Index')
    ax2.set_title('B. Lateral Inhibition Effect', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Panel C: Frequency effect
    ax3 = plt.subplot(2, 4, 3)
    freq_avg = stats.groupby('frequency')['mean'].mean()
    
    # Grayscale with hatching patterns
    color_map = {
        8: ('#5a5a5a', '////'),
        15: ('#404040', '\\\\\\\\'),
        30: ('#6a6a6a', '----'),
        40: ('#808080', 'xxxx')
    }
    
    colors = [color_map[f][0] for f in [8, 15, 30, 40]]
    hatches = [color_map[f][1] for f in [8, 15, 30, 40]]
    
    bars = ax3.bar([8, 15, 30, 40], freq_avg.values, 
                   color=colors, edgecolor='black', linewidth=1.5)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax3.set_xlabel('Frequency (Hz)')
    ax3.set_ylabel('Separation Index')
    ax3.set_title('C. Frequency Effect', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Panels D-G: Heatmaps for each frequency
    frequencies = [8, 15, 30, 40]
    freq_labels = ['8Hz', '15Hz', '30Hz', '40Hz']
    
    overlaps = sorted(stats['input_overlap'].unique())
    lat_inhs = sorted(stats['lateral_inh_mult'].unique())
    
    for idx, (freq, label) in enumerate(zip(frequencies, freq_labels)):
        ax = plt.subplot(2, 4, idx + 5)
        
        freq_data = stats[stats['frequency'] == freq]
        pivot = freq_data.pivot(
            index='lateral_inh_mult',
            columns='input_overlap',
            values='mean'
        )
        
        im = ax.imshow(pivot.values, cmap='RdBu_r', aspect='auto',
                      vmin=0, vmax=0.4, origin='lower')
        
        ax.set_xticks(range(len(overlaps)))
        ax.set_xticklabels([f'{o:.1f}' for o in overlaps])
        ax.set_xlabel('Input Overlap')
        
        ax.set_yticks(range(len(lat_inhs)))
        ax.set_yticklabels([f'{li:.1f}x' for li in lat_inhs])
        ax.set_ylabel('Lateral Inh')
        
        ax.set_title(label, fontweight='bold')
        
        # Add values
        for i in range(len(lat_inhs)):
            for j in range(len(overlaps)):
                text = ax.text(j, i, f'{pivot.values[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
        
        plt.colorbar(im, ax=ax, label='Separation')
    
    # Panel H: Separation vs Sparseness tradeoff
    ax8 = plt.subplot(2, 4, 4)
    for freq in [8, 15, 30, 40]:
        freq_results = results_df[results_df['frequency'] == freq]
        sparseness = 1.0 - (freq_results['n_active_A'] + freq_results['n_active_B']) / 2000
        color, marker, label = style_map[freq]
        ax8.scatter(sparseness, freq_results['separation_index'], 
                   alpha=0.6, label=label, color=color, marker=marker, s=50,
                   edgecolors='black', linewidths=0.5)
    ax8.set_xlabel('Sparseness')
    ax8.set_ylabel('Separation Index')
    ax8.set_title('H. Separation vs Sparseness Tradeoff', fontweight='bold')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f'pattern_separation_optimization_corrected_{timestamp}.png'
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {filename}")
    
    return fig


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution."""
    
    print("\nStarting pattern separation optimization...")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Run parameter sweep
    results = parameter_sweep(n_trials=100)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Save raw data
    raw_filename = f'pattern_separation_raw_corrected_{timestamp}.csv'
    results_df.to_csv(raw_filename, index=False)
    print(f"\n✓ Saved raw data: {raw_filename}")
    
    # Visualization
    fig = plot_results(results_df, timestamp)
    
    # Summary statistics
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for freq in [8, 15, 30, 40]:
        freq_data = results_df[results_df['frequency'] == freq]
        avg_sep = freq_data['separation_index'].mean()
        std_sep = freq_data['separation_index'].std()
        print(f"\n{freq}Hz: {avg_sep:.3f} ± {std_sep:.3f}")
    
    return results_df


if __name__ == "__main__":
    results_df = main()
