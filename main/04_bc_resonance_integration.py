#!/usr/bin/env python3
"""
BC Inhibition × Resonance Frequency Integration
================================================

Now that we've identified 4 major resonances:
- 2.1Hz (Delta - MC tau_rec)
- 4.8Hz (Theta - DD tau_rec) - STRONGEST
- 12.75Hz (Beta - MS tau_facil + network effects)
- 37.0Hz (Gamma - MD tau_facil)

We investigate how BC inhibition interacts with each resonance.

Key questions:
1. Does BC inhibition affect resonances differently?
2. Are some resonances more susceptible to BC inhibition?
3. Does BC inhibition shift resonance frequencies?
4. What are optimal BC parameters for each frequency band?

This will help us understand:
- Why BC inhibition showed high variability in parameter sweep
- Frequency-dependent control mechanisms
- Optimal inhibition strategies for different brain states
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - works in any environment

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.gridspec as gridspec

print("="*70)
print("BC INHIBITION × RESONANCE FREQUENCY INTEGRATION")
print("="*70)

# ============================================================================
# COMPLETE SYNAPSE CLASSES
# ============================================================================

class TsodyksMarkramSynapse:
    """TM synapse."""
    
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
    """Lateral inhibition."""
    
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


class BasketCellPopulation:
    """BC population."""
    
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


class IntegratedDGNetwork:
    """Complete network with BC."""
    
    def __init__(self, n_granule_cells=1000, frequency=20, input_probability=0.1,
                 use_basket_cells=True, bc_strength=0.5, bc_connectivity=0.1):
        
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
        """Simulate pattern."""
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
# INTEGRATION ANALYSIS
# ============================================================================

def analyze_bc_at_resonances(n_trials=100):
    """Analyze BC inhibition at each resonance frequency."""
    
    print("\nAnalyzing BC inhibition at resonance frequencies...")
    print("-" * 70)
    
    # Resonance frequencies
    resonances = {
        'Delta (2Hz)': 2.1,
        'Theta (5Hz)': 4.8,
        'Beta (13Hz)': 12.75,
        'Gamma (37Hz)': 37.0
    }
    
    # BC parameters
    strengths = [0.0, 0.2, 0.5, 1.0, 2.0]
    connectivities = [0.05, 0.10, 0.20]
    
    results = []
    
    for freq_name, freq in resonances.items():
        print(f"\n{freq_name}:")
        
        # Get baseline
        baseline_trials = []
        for trial in range(n_trials):
            net = IntegratedDGNetwork(frequency=freq, use_basket_cells=False)
            pattern = generate_pattern(freq, 10, 1.0)
            result = net.simulate_pattern(pattern)
            baseline_trials.append(result['n_active'])
        
        baseline_mean = np.mean(baseline_trials)
        baseline_std = np.std(baseline_trials)
        
        print(f"  Baseline: {baseline_mean:.1f}±{baseline_std:.1f}")
        
        # Test BC conditions
        for strength in strengths:
            for connectivity in connectivities:
                trials = []
                
                for trial in range(n_trials):
                    net = IntegratedDGNetwork(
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
                    'frequency_band': freq_name,
                    'frequency': freq,
                    'bc_strength': strength,
                    'bc_connectivity': connectivity,
                    'baseline_mean': baseline_mean,
                    'baseline_std': baseline_std,
                    'n_active_mean': mean_active,
                    'n_active_std': std_active,
                    'inhibition_pct': inhibition_pct,
                    'cv': cv
                })
                
                if strength > 0:
                    print(f"    Str={strength:.1f}, Conn={connectivity*100:.0f}%: "
                          f"{mean_active:.1f}±{std_active:.1f} ({inhibition_pct:+.1f}% inh, CV={cv:.3f})")
    
    return results


def find_optimal_bc_parameters(results):
    """Find optimal BC parameters for each frequency."""
    
    import pandas as pd
    df = pd.DataFrame(results)
    
    print("\nFinding optimal BC parameters for each frequency...")
    print("-" * 70)
    
    optimal_params = []
    
    for freq_band in df['frequency_band'].unique():
        freq_data = df[df['frequency_band'] == freq_band]
        
        # Exclude no BC condition
        freq_data_bc = freq_data[freq_data['bc_strength'] > 0]
        
        # Target: 40-60% inhibition with low CV
        freq_data_bc['score'] = 0.0
        
        for idx, row in freq_data_bc.iterrows():
            inh = row['inhibition_pct']
            cv = row['cv']
            
            # Inhibition score (closer to 50% is better)
            inh_score = 1.0 - abs(inh - 50) / 50
            inh_score = max(0, inh_score)
            
            # CV score (lower is better)
            cv_score = 1.0 - min(cv, 0.5) / 0.5
            
            # Combined score
            total_score = 0.7 * inh_score + 0.3 * cv_score
            
            freq_data_bc.loc[idx, 'score'] = total_score
        
        # Find best
        if len(freq_data_bc) > 0:
            best_idx = freq_data_bc['score'].idxmax()
            best = freq_data_bc.loc[best_idx]
            
            optimal_params.append({
                'frequency_band': freq_band,
                'frequency': best['frequency'],
                'optimal_strength': best['bc_strength'],
                'optimal_connectivity': best['bc_connectivity'],
                'inhibition_pct': best['inhibition_pct'],
                'cv': best['cv'],
                'score': best['score']
            })
            
            print(f"{freq_band}:")
            print(f"  Optimal: Str={best['bc_strength']:.1f}, Conn={best['bc_connectivity']*100:.0f}%")
            print(f"  Effect: {best['inhibition_pct']:.1f}% inhibition, CV={best['cv']:.3f}")
            print(f"  Score: {best['score']:.2f}")
    
    return optimal_params


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_integration_analysis(results, optimal_params, timestamp):
    """Create comprehensive integration figure."""
    
    print("\nCreating integration analysis figure...")
    
    import pandas as pd
    df = pd.DataFrame(results)
    opt_df = pd.DataFrame(optimal_params)
    
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 4, hspace=0.35, wspace=0.35)
    
    fig.suptitle('BC Inhibition × Resonance Frequency Integration\n' +
                 'How does BC inhibition interact with each resonance?',
                 fontsize=14, fontweight='bold')
    
    freq_bands = ['Delta (2Hz)', 'Theta (5Hz)', 'Beta (13Hz)', 'Gamma (37Hz)']
    colors = ['gray', 'green', 'blue', 'red']
    
    # Row 1: Inhibition heatmaps for each frequency
    for i, (freq_band, color) in enumerate(zip(freq_bands, colors)):
        ax = fig.add_subplot(gs[0, i])
        
        freq_data = df[df['frequency_band'] == freq_band]
        freq_data_bc = freq_data[freq_data['bc_strength'] > 0]
        
        # Create heatmap
        strengths = sorted(freq_data_bc['bc_strength'].unique())
        connectivities = sorted(freq_data_bc['bc_connectivity'].unique())
        
        matrix = np.zeros((len(connectivities), len(strengths)))
        for ci, conn in enumerate(connectivities):
            for si, strength in enumerate(strengths):
                val = freq_data_bc[(freq_data_bc['bc_strength'] == strength) & 
                                   (freq_data_bc['bc_connectivity'] == conn)]['inhibition_pct'].values
                if len(val) > 0:
                    matrix[ci, si] = val[0]
        
        im = ax.imshow(matrix, cmap='RdBu_r', aspect='auto', vmin=-20, vmax=100)
        ax.set_xticks(range(len(strengths)))
        ax.set_xticklabels([f'{s:.1f}' for s in strengths], fontsize=8)
        ax.set_yticks(range(len(connectivities)))
        ax.set_yticklabels([f'{c*100:.0f}%' for c in connectivities], fontsize=8)
        ax.set_xlabel('BC Strength', fontsize=9)
        if i == 0:
            ax.set_ylabel('BC Connectivity', fontsize=9)
        ax.set_title(freq_band, fontweight='bold', fontsize=10, color=color)
        
        # Mark optimal
        if len(opt_df[opt_df['frequency_band'] == freq_band]) > 0:
            opt = opt_df[opt_df['frequency_band'] == freq_band].iloc[0]
            opt_str_idx = list(strengths).index(opt['optimal_strength'])
            opt_conn_idx = list(connectivities).index(opt['optimal_connectivity'])
            ax.plot(opt_str_idx, opt_conn_idx, 'wv', markersize=15)
        
        if i == 3:
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Inhibition %', fontsize=8)
    
    # Row 2: CV heatmaps
    for i, (freq_band, color) in enumerate(zip(freq_bands, colors)):
        ax = fig.add_subplot(gs[1, i])
        
        freq_data = df[df['frequency_band'] == freq_band]
        freq_data_bc = freq_data[freq_data['bc_strength'] > 0]
        
        strengths = sorted(freq_data_bc['bc_strength'].unique())
        connectivities = sorted(freq_data_bc['bc_connectivity'].unique())
        
        matrix = np.zeros((len(connectivities), len(strengths)))
        for ci, conn in enumerate(connectivities):
            for si, strength in enumerate(strengths):
                val = freq_data_bc[(freq_data_bc['bc_strength'] == strength) & 
                                   (freq_data_bc['bc_connectivity'] == conn)]['cv'].values
                if len(val) > 0:
                    matrix[ci, si] = val[0]
        
        im = ax.imshow(matrix, cmap='RdBu_r', aspect='auto', vmin=0, vmax=0.5)
        ax.set_xticks(range(len(strengths)))
        ax.set_xticklabels([f'{s:.1f}' for s in strengths], fontsize=8)
        ax.set_yticks(range(len(connectivities)))
        ax.set_yticklabels([f'{c*100:.0f}%' for c in connectivities], fontsize=8)
        ax.set_xlabel('BC Strength', fontsize=9)
        if i == 0:
            ax.set_ylabel('BC Connectivity', fontsize=9)
        ax.set_title(f'{freq_band} - Variability', fontweight='bold', fontsize=10, color=color)
        
        if i == 3:
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('CV', fontsize=8)
    
    # Row 3: Comparative analysis
    
    # Panel A: Optimal parameters comparison
    ax_opt = fig.add_subplot(gs[2, :2])
    
    x = np.arange(len(freq_bands))
    width = 0.35
    
    opt_strengths = [opt_df[opt_df['frequency_band'] == fb]['optimal_strength'].values[0] 
                     if len(opt_df[opt_df['frequency_band'] == fb]) > 0 else 0
                     for fb in freq_bands]
    opt_conns = [opt_df[opt_df['frequency_band'] == fb]['optimal_connectivity'].values[0] * 100
                 if len(opt_df[opt_df['frequency_band'] == fb]) > 0 else 0
                 for fb in freq_bands]
    
    ax_opt.bar(x - width/2, opt_strengths, width, label='Optimal Strength', 
              color='steelblue', alpha=0.7)
    ax_opt_twin = ax_opt.twinx()
    ax_opt_twin.bar(x + width/2, opt_conns, width, label='Optimal Connectivity (%)', 
                   color='coral', alpha=0.7)
    
    ax_opt.set_xticks(x)
    ax_opt.set_xticklabels(freq_bands, rotation=15, ha='right')
    ax_opt.set_ylabel('Optimal BC Strength', color='steelblue', fontsize=10)
    ax_opt_twin.set_ylabel('Optimal BC Connectivity (%)', color='coral', fontsize=10)
    ax_opt.set_title('Optimal BC Parameters by Frequency', fontweight='bold', fontsize=11)
    ax_opt.tick_params(axis='y', labelcolor='steelblue')
    ax_opt_twin.tick_params(axis='y', labelcolor='coral')
    ax_opt.grid(True, alpha=0.3, axis='y')
    
    # Panel B: Summary table - REMOVED (table not needed in figure)
    
    plt.tight_layout()
    
    # Save
    png_file = f'bc_resonance_integration_{timestamp}.png'
    fig.savefig(png_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {png_file}")
    
    try:
        tiff_file = f'bc_resonance_integration_{timestamp}.tiff'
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
    """Run complete integration analysis."""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("\nIntegrating BC inhibition with resonance frequencies")
    print("Testing at: 2.1Hz, 4.8Hz, 12.75Hz, 37.0Hz")
    print()
    
    # Run analysis
    results = analyze_bc_at_resonances(n_trials=100)
    
    # Find optimal parameters
    optimal_params = find_optimal_bc_parameters(results)
    
    # Visualize
    fig = plot_integration_analysis(results, optimal_params, timestamp)
    
    # Final summary
    print("\n" + "="*70)
    print("INTEGRATION ANALYSIS COMPLETE")
    print("="*70)
    
    import pandas as pd
    opt_df = pd.DataFrame(optimal_params)
    
    print("\nOptimal BC parameters by frequency band:")
    for _, row in opt_df.iterrows():
        print(f"  {row['frequency_band']:15s}: "
              f"Str={row['optimal_strength']:.1f}, "
              f"Conn={row['optimal_connectivity']*100:.0f}%")
    
    print("\n" + "="*70)
    
    return results, optimal_params


if __name__ == "__main__":
    results, optimal_params = main()
