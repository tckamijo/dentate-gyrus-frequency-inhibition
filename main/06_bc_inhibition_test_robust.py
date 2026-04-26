#!/usr/bin/env python3
"""
BC Inhibition Test - Standalone Multiple Trials Version (LOCAL)
================================================================

Modified to work on local machines (saves to current directory).

Complete standalone script with n=30 trials per condition.
No external dependencies except standard libraries.

Generates statistically robust version of bc_inhibition_test figure.
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - works in any environment

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd
import os

print("="*70)
print("BC INHIBITION TEST - STANDALONE MULTIPLE TRIALS VERSION")
print("Running n=30 trials per condition for statistical robustness")
print("="*70)


# ============================================================================
# SYNAPSE CLASSES
# ============================================================================

class TsodyksMarkramSynapse:
    """
    Tsodyks-Markram synapse model with facilitation and depression.
    
    Parameters from experimental literature.
    """
    
    def __init__(self, tau_rec, tau_facil, U, name="synapse"):
        self.tau_rec = float(tau_rec)
        self.tau_facil = float(tau_facil)
        self.U = float(U)
        self.name = name
        self.reset()
        
    def reset(self):
        """Reset to baseline state."""
        self.x = 1.0  # Available resources
        self.u = self.U  # Release probability
        self.last_time = 0.0
    
    def stimulate(self, time):
        """
        Process spike at given time.
        
        Returns synaptic response amplitude.
        """
        dt = time - self.last_time
        
        if dt > 0:
            # Recovery and decay
            self.x = 1 - (1 - self.x) * np.exp(-dt / self.tau_rec)
            self.u = self.U + (self.u - self.U) * np.exp(-dt / self.tau_facil)
        
        # Calculate response
        response = self.u * self.x
        
        # Update state
        self.x = self.x * (1 - self.u)
        self.u = self.u + self.U * (1 - self.u)
        self.last_time = time
        
        return response
    
    def get_current(self, spike_occurred, current_time, dt):
        """
        Get synaptic current at current time.
        
        Compatible with network simulation interface.
        """
        if spike_occurred:
            return self.stimulate(current_time)
        else:
            # Update state even without spike
            if current_time > self.last_time:
                dt_since = current_time - self.last_time
                self.x = 1 - (1 - self.x) * np.exp(-dt_since / self.tau_rec)
                self.u = self.U + (self.u - self.U) * np.exp(-dt_since / self.tau_facil)
            return 0.0


class DecomposedPDSynapse:
    """
    Polysynaptic (PD) pathway decomposed into 3 components:
    - SuM (supramammillary nucleus)
    - MS (medial septum)
    - MC (mossy cells)
    
    Each component has different time constants and frequency preferences.
    """
    
    def __init__(self, frequency):
        self.frequency = frequency
        
        # Create three component synapses
        self.components = {
            'SuM': TsodyksMarkramSynapse(350.0, 45.0, 0.28, "SuM"),
            'MS': TsodyksMarkramSynapse(180.0, 85.0, 0.18, "MS"),
            'MC': TsodyksMarkramSynapse(480.0, 25.0, 0.38, "MC")
        }
        
        # Calculate frequency-dependent weights
        self.weights = self.get_frequency_weights(frequency)
        
    def get_frequency_weights(self, frequency):
        """
        Calculate component weights based on frequency.
        
        Uses smooth, continuous functions for stability.
        """
        weights = {}
        
        # SuM: Peaks around 8Hz (theta)
        weights['SuM'] = np.exp(-((frequency - 8)**2) / (2 * 5**2))
        
        # MS: Increases with frequency, sigmoid transition around 25Hz
        weights['MS'] = 0.2 + 0.8 * (1 / (1 + np.exp(-(frequency - 25) / 5)))
        
        # MC: Linear increase with frequency
        weights['MC'] = 0.3 + 0.7 * min(frequency / 40, 1.0)
        
        # Normalize
        total = sum(weights.values())
        for key in weights:
            weights[key] /= total
            
        return weights
    
    def reset(self):
        """Reset all components."""
        for comp in self.components.values():
            comp.reset()
    
    def get_current(self, spike_occurred, current_time, dt):
        """Get weighted sum of component currents."""
        if spike_occurred:
            response = 0.0
            for comp_name, synapse in self.components.items():
                comp_response = synapse.stimulate(current_time)
                response += self.weights[comp_name] * comp_response
            return response
        else:
            # Update all components
            for synapse in self.components.values():
                if current_time > synapse.last_time:
                    dt_since = current_time - synapse.last_time
                    synapse.x = 1 - (1 - synapse.x) * np.exp(-dt_since / synapse.tau_rec)
                    synapse.u = synapse.U + (synapse.u - synapse.U) * np.exp(-dt_since / synapse.tau_facil)
            return 0.0


class LateralInhibition:
    """
    Lateral inhibition within granule cell population.
    
    Frequency-dependent strength for realistic dynamics.
    """
    
    def __init__(self, frequency):
        self.decay_time = 10.0  # ms
        self.delay = 0.8  # ms
        
        # Frequency-dependent strength
        self.strength = 0.3 + 0.2 * (frequency / 40.0)
        self.shunting_factor = 2.0
        
    def get_inhibition(self, recent_activity):
        """
        Calculate inhibition from recent DD activity.
        
        Parameters:
        -----------
        recent_activity : list
            Recent activity levels (e.g., last 100 time points)
        
        Returns:
        --------
        inhibition : float
            Inhibition strength
        """
        if len(recent_activity) == 0:
            return 0.0
        
        return self.strength * np.mean(recent_activity)


# ============================================================================
# GRANULE CELL POPULATION
# ============================================================================

class GranuleCellPopulation:
    """
    Population of dentate gyrus granule cells.
    
    Includes:
    - Three input pathways (DD, MD, PD)
    - Short-term synaptic plasticity
    - Lateral inhibition
    """
    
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
        
        # Synaptic weights (log-normal distribution)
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
        """
        Update population state for one timestep.
        
        Parameters:
        -----------
        synaptic_inputs : array
            Excitatory input for each cell
        dt : float
            Timestep (ms)
        current_time : float
            Current simulation time (ms)
        inhibitory_input : float or array
            Inhibitory input (BC or lateral inhibition)
        
        Returns:
        --------
        spiked : array
            Boolean array of which cells spiked
        """
        # Check refractory period
        refractory = (current_time - self.last_spike_time) < self.refractory_period
        
        # Leak current
        leak = -(self.V - self.V_rest) / self.tau_m
        
        # Total input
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
# BASKET CELL POPULATION
# ============================================================================

class BasketCellPopulation:
    """
    Population of basket cells providing feedforward inhibition.
    """
    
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
# COMPLETE DG NETWORK
# ============================================================================

class CompleteDGNetwork:
    """
    Complete dentate gyrus network with BC inhibition.
    """
    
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
            
            # BC → GC connectivity
            self.bc_to_gc_connections = (np.random.random((n_bc, n_granule_cells)) < bc_connectivity).astype(float)
            self.bc_inhibitory_strength = bc_strength
        else:
            self.basket_cells = None
        
        # Lateral inhibition
        self.lateral_inhibition = LateralInhibition(frequency)
    
    def simulate_pattern(self, pattern, duration=500, dt=1.0):
        """
        Simulate network response to input pattern.
        
        Parameters:
        -----------
        pattern : dict
            Input pattern with 'DD', 'MD', 'PD' spike times
        duration : float
            Simulation duration (ms)
        dt : float
            Timestep (ms)
        
        Returns:
        --------
        results : dict
            Simulation results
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
            
            # Basket cell inhibition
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
    
    def _create_input_schedule(self, pattern, duration, dt):
        """Convert pattern times to timestep indices."""
        schedule = {}
        for pathway in ['DD', 'MD', 'PD']:
            if pathway in pattern:
                times = pattern[pathway]
                steps = [int(t / dt) for t in times if t < duration]
                schedule[pathway] = set(steps)
        return schedule


# ============================================================================
# PATTERN GENERATION
# ============================================================================

def generate_pattern(frequency, n_pulses=10, jitter=1.0):
    """
    Generate input pattern at specific frequency.
    
    Parameters:
    -----------
    frequency : float
        Input frequency (Hz)
    n_pulses : int
        Number of pulses
    jitter : float
        Temporal jitter (ms, Gaussian SD)
    
    Returns:
    --------
    pattern : dict
        Pattern with 'DD', 'MD', 'PD' spike times
    """
    interval = 1000.0 / frequency  # ms
    
    # Pathway-specific phase offsets (from validation experiments)
    phase_offsets = {
        'DD': 0.0,  # Reference
        'MD': 3.0,  # Delayed
        'PD': 1.5   # Intermediate
    }
    
    pattern = {'DD': [], 'MD': [], 'PD': []}
    
    for i in range(n_pulses):
        base_time = i * interval + 50  # Start at 50ms
        
        for pathway in ['DD', 'MD', 'PD']:
            phase = phase_offsets[pathway]
            jittered_time = base_time + phase + np.random.randn() * jitter
            pattern[pathway].append(max(0, jittered_time))  # Ensure non-negative
    
    return pattern


# ============================================================================
# MAIN TEST FUNCTION
# ============================================================================

def test_bc_inhibition_robust(n_trials=100):
    """
    Test BC inhibition with multiple trials for statistical robustness.
    
    Parameters:
    -----------
    n_trials : int
        Number of trials per condition
    
    Returns:
    --------
    aggregated : dict
        Results with mean ± SD for each frequency
    raw_results : list
        All individual trial results
    """
    print(f"\nRunning BC inhibition test with n={n_trials} trials...")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    frequencies = [8, 15, 30, 40]
    all_results = []
    
    total_sims = len(frequencies) * n_trials * 2  # × 2 for with/without BC
    sim_count = 0
    
    for freq in frequencies:
        print(f"\n{'='*70}")
        print(f"Frequency: {freq}Hz")
        print(f"{'='*70}")
        
        # Generate pattern (same for all trials at this frequency)
        pattern = generate_pattern(freq, 10, 1.0)
        
        for trial in range(n_trials):
            print(f"  Trial {trial+1}/{n_trials}", end='')
            
            # WITHOUT basket cells
            net_no_bc = CompleteDGNetwork(
                n_granule_cells=1000,
                frequency=freq,
                input_probability=0.1,
                use_basket_cells=False
            )
            result_no_bc = net_no_bc.simulate_pattern(pattern)
            sim_count += 1
            
            # WITH basket cells  
            net_with_bc = CompleteDGNetwork(
                n_granule_cells=1000,
                frequency=freq,
                input_probability=0.1,
                use_basket_cells=True,
                bc_strength=0.5,
                bc_connectivity=0.1
            )
            result_with_bc = net_with_bc.simulate_pattern(pattern)
            sim_count += 1
            
            # Calculate metrics
            reduction_pct = ((result_no_bc['n_active'] - result_with_bc['n_active']) / 
                            result_no_bc['n_active'] * 100 if result_no_bc['n_active'] > 0 else 0)
            
            # Store results
            all_results.append({
                'frequency': freq,
                'trial': trial,
                'no_bc_active': result_no_bc['n_active'],
                'no_bc_sparseness': result_no_bc['sparseness'],
                'with_bc_active': result_with_bc['n_active'],
                'with_bc_sparseness': result_with_bc['sparseness'],
                'bc_reduction_pct': reduction_pct,
                'n_active_bcs': result_with_bc.get('n_active_bcs', 0),
                'total_bc_spikes': result_with_bc.get('total_bc_spikes', 0)
            })
            
            print(f" | No BC:{result_no_bc['n_active']:3d} | With BC:{result_with_bc['n_active']:3d} | "
                  f"Reduction:{reduction_pct:5.1f}% | Progress:{sim_count}/{total_sims}")
    
    # Aggregate statistics
    print("\n" + "="*70)
    print("AGGREGATING STATISTICS")
    print("="*70)
    
    aggregated = {}
    
    for freq in frequencies:
        freq_data = [r for r in all_results if r['frequency'] == freq]
        
        aggregated[freq] = {
            'no_bc_active_mean': np.mean([r['no_bc_active'] for r in freq_data]),
            'no_bc_active_std': np.std([r['no_bc_active'] for r in freq_data]),
            'with_bc_active_mean': np.mean([r['with_bc_active'] for r in freq_data]),
            'with_bc_active_std': np.std([r['with_bc_active'] for r in freq_data]),
            'bc_reduction_mean': np.mean([r['bc_reduction_pct'] for r in freq_data]),
            'bc_reduction_std': np.std([r['bc_reduction_pct'] for r in freq_data]),
            'no_bc_sparseness_mean': np.mean([r['no_bc_sparseness'] for r in freq_data]),
            'no_bc_sparseness_std': np.std([r['no_bc_sparseness'] for r in freq_data]),
            'with_bc_sparseness_mean': np.mean([r['with_bc_sparseness'] for r in freq_data]),
            'with_bc_sparseness_std': np.std([r['with_bc_sparseness'] for r in freq_data]),
            'n_active_bcs_mean': np.mean([r['n_active_bcs'] for r in freq_data]),
            'n_active_bcs_std': np.std([r['n_active_bcs'] for r in freq_data]),
        }
        
        print(f"\n{freq}Hz (n={n_trials}):")
        print(f"  Without BC: {aggregated[freq]['no_bc_active_mean']:.1f} ± {aggregated[freq]['no_bc_active_std']:.1f}")
        print(f"  With BC:    {aggregated[freq]['with_bc_active_mean']:.1f} ± {aggregated[freq]['with_bc_active_std']:.1f}")
        print(f"  Reduction:  {aggregated[freq]['bc_reduction_mean']:.1f} ± {aggregated[freq]['bc_reduction_std']:.1f}%")
        print(f"  Active BCs: {aggregated[freq]['n_active_bcs_mean']:.1f} ± {aggregated[freq]['n_active_bcs_std']:.1f}")
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return aggregated, all_results


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_bc_comparison_with_stats(aggregated, timestamp, output_dir='.'):
    """
    Create BC inhibition figure with error bars.
    
    Parameters:
    -----------
    aggregated : dict
        Aggregated statistics from test_bc_inhibition_robust()
    timestamp : str
        Timestamp for filename
    output_dir : str
        Output directory (default: current directory)
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Basket Cell Inhibition Effects (1000-cell Network, n=10 trials)', 
                 fontsize=14, fontweight='bold')
    
    frequencies = [8, 15, 30, 40]
    freq_labels = ['Theta\n8Hz', 'Beta\n15Hz', 'Gamma\n30Hz', 'Gamma\n40Hz']
    
    # Panel A: Active cells comparison with error bars
    ax1 = axes[0, 0]
    x = np.arange(len(frequencies))
    width = 0.35
    
    no_bc_means = [aggregated[f]['no_bc_active_mean'] for f in frequencies]
    no_bc_stds = [aggregated[f]['no_bc_active_std'] for f in frequencies]
    with_bc_means = [aggregated[f]['with_bc_active_mean'] for f in frequencies]
    with_bc_stds = [aggregated[f]['with_bc_active_std'] for f in frequencies]
    
    ax1.bar(x - width/2, no_bc_means, width, label='Without BC', 
           yerr=no_bc_stds, capsize=5, alpha=0.7, color='salmon')
    ax1.bar(x + width/2, with_bc_means, width, label='With BC', 
           yerr=with_bc_stds, capsize=5, alpha=0.7, color='steelblue')
    
    ax1.set_xlabel('Frequency Band')
    ax1.set_ylabel('Active Granule Cells')
    ax1.set_title('A. BC Reduces GC Activity', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(freq_labels)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Panel B: BC inhibition effectiveness with error bars
    ax2 = axes[0, 1]
    reduction_means = [aggregated[f]['bc_reduction_mean'] for f in frequencies]
    reduction_stds = [aggregated[f]['bc_reduction_std'] for f in frequencies]
    
    ax2.errorbar(frequencies, reduction_means, yerr=reduction_stds, 
                fmt='o-', linewidth=2, markersize=10, capsize=5, color='darkgreen')
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Activity Reduction (%)')
    ax2.set_title('B. BC Inhibition Effectiveness', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Panel C: BC recruitment with error bars
    ax3 = axes[1, 0]
    bc_means = [aggregated[f]['n_active_bcs_mean'] for f in frequencies]
    bc_stds = [aggregated[f]['n_active_bcs_std'] for f in frequencies]
    
    # Grayscale with hatching patterns (matching Panel C and D style)
    color_map = {
        'Theta\n8Hz': ('#5a5a5a', '////'),       # Dark gray, forward slash
        'Beta\n15Hz': ('#404040', '\\\\\\\\'),   # Darkest gray, backslash
        'Gamma\n30Hz': ('#6a6a6a', '----'),      # Medium-dark gray, horizontal
        'Gamma\n40Hz': ('#808080', 'xxxx')       # Medium gray, cross hatch
    }
    
    colors = [color_map.get(label, ('#808080', ''))[0] for label in freq_labels]
    hatches = [color_map.get(label, ('#808080', ''))[1] for label in freq_labels]
    
    bars = ax3.bar(x, bc_means, yerr=bc_stds, capsize=5, color=colors, edgecolor='black', linewidth=1.5)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    
    ax3.set_xlabel('Frequency Band')
    ax3.set_ylabel('Active Basket Cells')
    ax3.set_title('C. BC Recruitment', fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(freq_labels)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Panel D: Sparseness enhancement with error bars
    ax4 = axes[1, 1]
    
    no_bc_sparse = [aggregated[f]['no_bc_sparseness_mean'] * 100 for f in frequencies]
    no_bc_sparse_std = [aggregated[f]['no_bc_sparseness_std'] * 100 for f in frequencies]
    with_bc_sparse = [aggregated[f]['with_bc_sparseness_mean'] * 100 for f in frequencies]
    with_bc_sparse_std = [aggregated[f]['with_bc_sparseness_std'] * 100 for f in frequencies]
    
    ax4.errorbar(frequencies, no_bc_sparse, yerr=no_bc_sparse_std,
                fmt='o-', linewidth=2, markersize=8, capsize=5, 
                label='Without BC', color='salmon')
    ax4.errorbar(frequencies, with_bc_sparse, yerr=with_bc_sparse_std,
                fmt='s-', linewidth=2, markersize=8, capsize=5,
                label='With BC', color='steelblue')
    
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Sparseness (%)')
    ax4.set_title('D. Sparseness Enhancement', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save to current directory
    filename = f'bc_inhibition_test_robust_{timestamp}.png'
    filepath = os.path.join(output_dir, filename)
    fig.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {filename}")
    
    # Also try to save as TIFF
    try:
        tiff_filename = f'bc_inhibition_test_robust_{timestamp}.tiff'
        tiff_filepath = os.path.join(output_dir, tiff_filename)
        fig.savefig(tiff_filepath, dpi=600, bbox_inches='tight')
        print(f"✓ Saved: {tiff_filename}")
    except:
        print("  (TIFF save failed - PNG is sufficient)")
    
    plt.show()
    
    return fig


def save_results_to_csv(all_results, aggregated, timestamp, output_dir='.'):
    """Save detailed results to CSV files."""
    
    # Save raw trial data
    df_raw = pd.DataFrame(all_results)
    raw_filename = f'bc_inhibition_raw_data_{timestamp}.csv'
    raw_filepath = os.path.join(output_dir, raw_filename)
    df_raw.to_csv(raw_filepath, index=False)
    print(f"✓ Saved raw data: {raw_filename}")
    
    # Save aggregated stats
    agg_data = []
    for freq, stats in aggregated.items():
        row = {'frequency': freq}
        row.update(stats)
        agg_data.append(row)
    
    df_agg = pd.DataFrame(agg_data)
    agg_filename = f'bc_inhibition_statistics_{timestamp}.csv'
    agg_filepath = os.path.join(output_dir, agg_filename)
    df_agg.to_csv(agg_filepath, index=False)
    print(f"✓ Saved statistics: {agg_filename}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution function."""
    
    print("\nStarting BC inhibition test...")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Use current directory for output
    output_dir = '.'
    print(f"Output directory: {os.path.abspath(output_dir)}")
    
    # Run test with n=10 trials
    aggregated, all_results = test_bc_inhibition_robust(n_trials=100)
    
    # Create figure
    fig = plot_bc_comparison_with_stats(aggregated, timestamp, output_dir)
    
    # Save data
    save_results_to_csv(all_results, aggregated, timestamp, output_dir)
    
    print("\n" + "="*70)
    print("BC INHIBITION TEST COMPLETE")
    print("="*70)
    print(f"\nAll files saved to: {os.path.abspath(output_dir)}")
    print(f"Timestamp: {timestamp}")
    
    return aggregated, all_results


if __name__ == "__main__":
    results = main()
