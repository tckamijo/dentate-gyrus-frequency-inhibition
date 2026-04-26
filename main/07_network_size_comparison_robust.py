#!/usr/bin/env python3
"""
Network Size Comparison - Standalone Multiple Trials Version
=============================================================

Complete standalone script comparing 100 vs 1000 cell networks
with n=30 trials per condition for statistical robustness.

Generates updated network_size_comparison figure with error bars.
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - works in any environment

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd

print("="*70)
print("NETWORK SIZE COMPARISON - STANDALONE MULTIPLE TRIALS VERSION")
print("Comparing 100 vs 1000 cell networks with n=30 trials")
print("="*70)

# Import necessary classes
# This script requires 06_bc_inhibition_test_robust.py in the same directory
import sys
import os
import importlib.util

# Add current directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Load 06 as a module without executing its main code
try:
    spec = importlib.util.spec_from_file_location("bc_module", "06_bc_inhibition_test_robust.py")
    bc_module = importlib.util.module_from_spec(spec)
    
    # Temporarily suppress output during import
    import io
    import contextlib
    
    f = io.StringIO()
    with contextlib.redirect_stdout(f):
        spec.loader.exec_module(bc_module)
    
    # Extract needed classes
    TsodyksMarkramSynapse = bc_module.TsodyksMarkramSynapse
    DecomposedPDSynapse = bc_module.DecomposedPDSynapse
    LateralInhibition = bc_module.LateralInhibition
    GranuleCellPopulation = bc_module.GranuleCellPopulation
    CompleteDGNetwork = bc_module.CompleteDGNetwork
    generate_pattern = bc_module.generate_pattern
    
    print("✓ Successfully loaded classes from 06_bc_inhibition_test_robust.py")
    
except FileNotFoundError:
    print("✗ Error: 06_bc_inhibition_test_robust.py not found in current directory")
    print("✗ Please ensure 06_bc_inhibition_test_robust.py is in the same directory as this script")
    sys.exit(1)
except Exception as e:
    print(f"✗ Error loading module: {e}")
    sys.exit(1)


# ============================================================================
# PATTERN SEPARATION FUNCTIONS
# ============================================================================

def generate_similar_patterns(frequency, n_pulses=10, overlap=0.8, jitter=1.0):
    """
    Generate two similar patterns with specified overlap.
    
    Parameters:
    -----------
    frequency : float
        Input frequency (Hz)
    n_pulses : int
        Number of pulses
    overlap : float
        Fraction of pulses that are identical (0-1)
    jitter : float
        Temporal jitter (ms)
    
    Returns:
    --------
    pattern1, pattern2 : dict
        Two similar input patterns
    """
    interval = 1000.0 / frequency
    phase_offsets = {'DD': 0.0, 'MD': 3.0, 'PD': 1.5}
    
    # Generate base times
    n_shared = int(n_pulses * overlap)
    n_unique = n_pulses - n_shared
    
    pattern1 = {'DD': [], 'MD': [], 'PD': []}
    pattern2 = {'DD': [], 'MD': [], 'PD': []}
    
    # Shared pulses (appear in both patterns)
    for i in range(n_shared):
        base_time = i * interval + 50
        
        for pathway in ['DD', 'MD', 'PD']:
            phase = phase_offsets[pathway]
            # Add same pulse to both patterns (with independent jitter)
            time1 = base_time + phase + np.random.randn() * jitter
            time2 = base_time + phase + np.random.randn() * jitter
            pattern1[pathway].append(max(0, time1))
            pattern2[pathway].append(max(0, time2))
    
    # Unique pulses for pattern 1
    for i in range(n_unique):
        base_time = (n_shared + i) * interval + 50
        
        for pathway in ['DD', 'MD', 'PD']:
            phase = phase_offsets[pathway]
            time1 = base_time + phase + np.random.randn() * jitter
            pattern1[pathway].append(max(0, time1))
    
    # Unique pulses for pattern 2
    for i in range(n_unique):
        base_time = (n_shared + n_pulses + i) * interval + 50
        
        for pathway in ['DD', 'MD', 'PD']:
            phase = phase_offsets[pathway]
            time2 = base_time + phase + np.random.randn() * jitter
            pattern2[pathway].append(max(0, time2))
    
    return pattern1, pattern2


def calculate_separation_index(active1, active2):
    """
    Calculate pattern separation index.
    
    Separation = (1 - overlap) where overlap is Jaccard similarity.
    
    Parameters:
    -----------
    active1, active2 : set or list
        Sets of active cell indices
    
    Returns:
    --------
    separation : float
        Separation index (0 = identical, 1 = completely different)
    """
    set1 = set(active1) if not isinstance(active1, set) else active1
    set2 = set(active2) if not isinstance(active2, set) else active2
    
    if len(set1) == 0 and len(set2) == 0:
        return 0.0
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    
    if union == 0:
        return 0.0
    
    overlap = intersection / union  # Jaccard similarity
    separation = 1.0 - overlap
    
    return separation


def evaluate_pattern_separation(network, pattern1, pattern2):
    """
    Evaluate pattern separation for two patterns.
    
    Parameters:
    -----------
    network : CompleteDGNetwork
        Network to test
    pattern1, pattern2 : dict
        Two input patterns
    
    Returns:
    --------
    results : dict
        Separation metrics
    """
    # Simulate pattern 1
    result1 = network.simulate_pattern(pattern1)
    active1 = {idx for _, idx in result1['spike_times']}
    
    # Reset and simulate pattern 2
    result2 = network.simulate_pattern(pattern2)
    active2 = {idx for _, idx in result2['spike_times']}
    
    # Calculate separation
    separation = calculate_separation_index(active1, active2)
    
    return {
        'separation_index': separation,
        'pattern1_active': len(active1),
        'pattern2_active': len(active2),
        'sparseness1': result1['sparseness'],
        'sparseness2': result2['sparseness']
    }


# ============================================================================
# MAIN COMPARISON FUNCTION
# ============================================================================

def compare_network_sizes_robust(n_trials=100):
    """
    Compare 100 vs 1000 cell networks with multiple trials.
    
    Parameters:
    -----------
    n_trials : int
        Number of trials per condition
    
    Returns:
    --------
    aggregated : dict
        Results with mean ± SD for each network size and frequency
    raw_results : list
        All individual trial results
    """
    print(f"\nComparing network sizes with n={n_trials} trials...")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    network_sizes = [100, 1000]
    frequencies = [8, 15, 30, 40]
    all_results = []
    
    total_sims = len(network_sizes) * len(frequencies) * n_trials
    sim_count = 0
    
    for n_cells in network_sizes:
        print(f"\n{'='*70}")
        print(f"Network Size: {n_cells} cells")
        print(f"{'='*70}")
        
        for freq in frequencies:
            print(f"\n  Frequency: {freq}Hz")
            
            for trial in range(n_trials):
                print(f"    Trial {trial+1}/{n_trials}", end='')
                
                # Create network
                network = CompleteDGNetwork(
                    n_granule_cells=n_cells,
                    frequency=freq,
                    input_probability=0.1,
                    use_basket_cells=False
                )
                
                # Generate similar patterns
                pattern1, pattern2 = generate_similar_patterns(freq, 10, 0.8, 1.0)
                
                # Evaluate separation
                sep_result = evaluate_pattern_separation(network, pattern1, pattern2)
                
                # Store results
                all_results.append({
                    'n_cells': n_cells,
                    'frequency': freq,
                    'trial': trial,
                    'separation': sep_result['separation_index'],
                    'pattern1_active': sep_result['pattern1_active'],
                    'pattern2_active': sep_result['pattern2_active'],
                    'sparseness': sep_result['sparseness1']
                })
                
                sim_count += 1
                print(f" | Sep:{sep_result['separation_index']:.3f} | "
                      f"Active:{sep_result['pattern1_active']}/{n_cells} | "
                      f"Progress:{sim_count}/{total_sims}")
    
    # Aggregate statistics
    print("\n" + "="*70)
    print("AGGREGATING STATISTICS")
    print("="*70)
    
    aggregated = {}
    
    for n_cells in network_sizes:
        aggregated[n_cells] = {}
        
        for freq in frequencies:
            data = [r for r in all_results if r['n_cells'] == n_cells and r['frequency'] == freq]
            
            aggregated[n_cells][freq] = {
                'separation_mean': np.mean([r['separation'] for r in data]),
                'separation_std': np.std([r['separation'] for r in data]),
                'active_mean': np.mean([r['pattern1_active'] for r in data]),
                'active_std': np.std([r['pattern1_active'] for r in data]),
                'sparseness_mean': np.mean([r['sparseness'] for r in data]),
                'sparseness_std': np.std([r['sparseness'] for r in data])
            }
        
        print(f"\n{n_cells}-cell network (n={n_trials}):")
        for freq in frequencies:
            stats = aggregated[n_cells][freq]
            print(f"  {freq:2d}Hz: Sep={stats['separation_mean']:.3f}±{stats['separation_std']:.3f}, "
                  f"Active={stats['active_mean']:.1f}±{stats['active_std']:.1f}, "
                  f"Sparse={stats['sparseness_mean']:.1%}±{stats['sparseness_std']:.1%}")
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return aggregated, all_results


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_network_comparison_with_stats(aggregated, timestamp):
    """
    Create network size comparison figure with error bars.
    
    Parameters:
    -----------
    aggregated : dict
        Aggregated statistics from compare_network_sizes_robust()
    timestamp : str
        Timestamp for filename
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Network Size Comparison: 100 vs 1000 Granule Cells (n=10 trials)', 
                 fontsize=14, fontweight='bold')
    
    frequencies = [8, 15, 30, 40]
    freq_labels = ['Theta\n8Hz', 'Beta\n15Hz', 'Gamma\n30Hz', 'Gamma\n40Hz']
    colors = {'100': 'steelblue', '1000': 'orange'}
    
    # Panel A: Pattern separation with error bars
    ax1 = axes[0, 0]
    x = np.arange(len(frequencies))
    width = 0.35
    
    sep_100 = [aggregated[100][f]['separation_mean'] for f in frequencies]
    sep_100_std = [aggregated[100][f]['separation_std'] for f in frequencies]
    sep_1000 = [aggregated[1000][f]['separation_mean'] for f in frequencies]
    sep_1000_std = [aggregated[1000][f]['separation_std'] for f in frequencies]
    
    ax1.bar(x - width/2, sep_100, width, label='100 cells', 
           yerr=sep_100_std, capsize=5, alpha=0.7, color=colors['100'])
    ax1.bar(x + width/2, sep_1000, width, label='1000 cells', 
           yerr=sep_1000_std, capsize=5, alpha=0.7, color=colors['1000'])
    
    ax1.set_xlabel('Frequency Band')
    ax1.set_ylabel('Separation Index')
    ax1.set_title('A. Pattern Separation', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(freq_labels)
    ax1.legend()
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Panel B: Network sparseness with error bars
    ax2 = axes[0, 1]
    
    sparse_100 = [aggregated[100][f]['sparseness_mean'] * 100 for f in frequencies]
    sparse_100_std = [aggregated[100][f]['sparseness_std'] * 100 for f in frequencies]
    sparse_1000 = [aggregated[1000][f]['sparseness_mean'] * 100 for f in frequencies]
    sparse_1000_std = [aggregated[1000][f]['sparseness_std'] * 100 for f in frequencies]
    
    ax2.errorbar(frequencies, sparse_100, yerr=sparse_100_std,
                fmt='o-', linewidth=2, markersize=8, capsize=5,
                label='100 cells', color=colors['100'])
    ax2.errorbar(frequencies, sparse_1000, yerr=sparse_1000_std,
                fmt='s-', linewidth=2, markersize=8, capsize=5,
                label='1000 cells', color=colors['1000'])
    
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Sparseness (%)')
    ax2.set_title('B. Network Sparseness', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Panel C: Population activity with error bars
    ax3 = axes[1, 0]
    
    active_100 = [aggregated[100][f]['active_mean'] for f in frequencies]
    active_100_std = [aggregated[100][f]['active_std'] for f in frequencies]
    active_1000 = [aggregated[1000][f]['active_mean'] for f in frequencies]
    active_1000_std = [aggregated[1000][f]['active_std'] for f in frequencies]
    
    ax3.bar(x - width/2, active_100, width, label='100 cells',
           yerr=active_100_std, capsize=5, alpha=0.7, color=colors['100'])
    ax3.bar(x + width/2, active_1000, width, label='1000 cells',
           yerr=active_1000_std, capsize=5, alpha=0.7, color=colors['1000'])
    
    ax3.set_xlabel('Frequency Band')
    ax3.set_ylabel('Active Cells')
    ax3.set_title('C. Population Activity', fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(freq_labels)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Panel D: Frequency response (separation across frequencies)
    ax4 = axes[1, 1]
    
    ax4.errorbar(frequencies, sep_100, yerr=sep_100_std,
                fmt='o-', linewidth=2, markersize=10, capsize=5,
                label='100 cells', color=colors['100'])
    ax4.errorbar(frequencies, sep_1000, yerr=sep_1000_std,
                fmt='s-', linewidth=2, markersize=10, capsize=5,
                label='1000 cells', color=colors['1000'])
    
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Separation Index')
    ax4.set_title('D. U-Shaped Frequency Response', fontweight='bold')
    ax4.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    filename = f'network_size_comparison_robust_{timestamp}.png'
    fig.savefig(f'./{filename}', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {filename}")
    
    # Also save as TIFF
    try:
        tiff_filename = f'network_size_comparison_robust_{timestamp}.tiff'
        fig.savefig(f'./{tiff_filename}', dpi=600, bbox_inches='tight')
        print(f"✓ Saved: {tiff_filename}")
    except:
        print("  (TIFF save failed - PNG is sufficient)")
    
    plt.show()
    
    return fig


def save_results_to_csv(all_results, aggregated, timestamp):
    """Save detailed results to CSV files."""
    
    # Save raw trial data
    df_raw = pd.DataFrame(all_results)
    raw_filename = f'network_size_raw_data_{timestamp}.csv'
    df_raw.to_csv(f'./{raw_filename}', index=False)
    print(f"✓ Saved raw data: {raw_filename}")
    
    # Save aggregated stats
    agg_data = []
    for n_cells in [100, 1000]:
        for freq, stats in aggregated[n_cells].items():
            row = {'n_cells': n_cells, 'frequency': freq}
            row.update(stats)
            agg_data.append(row)
    
    df_agg = pd.DataFrame(agg_data)
    agg_filename = f'network_size_statistics_{timestamp}.csv'
    df_agg.to_csv(f'./{agg_filename}', index=False)
    print(f"✓ Saved statistics: {agg_filename}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution function."""
    
    print("\nStarting network size comparison...")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Run comparison with n=30 trials (suitable for simulation data)
    aggregated, all_results = compare_network_sizes_robust(n_trials=100)
    
    # Create figure
    fig = plot_network_comparison_with_stats(aggregated, timestamp)
    
    # Save data
    save_results_to_csv(all_results, aggregated, timestamp)
    
    print("\n" + "="*70)
    print("NETWORK SIZE COMPARISON COMPLETE")
    print("="*70)
    print(f"\nAll files saved to ./")
    print(f"Timestamp: {timestamp}")
    
    return aggregated, all_results


if __name__ == "__main__":
    results = main()
