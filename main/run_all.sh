#!/bin/bash
# Run all 9 derivative 1 scripts in sequence at n=100
# Outputs go to ./results_<timestamp>/
# Logs go to ./logs/

set -e  # Exit on error

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="results_${TIMESTAMP}"
LOG_DIR="logs"

mkdir -p "$RESULTS_DIR"
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "Derivative 1 N=100 re-verification"
echo "Started: $(date)"
echo "Results will go to: $RESULTS_DIR/"
echo "Logs will go to: $LOG_DIR/"
echo "=========================================="

# Order: priority scripts first, then long-running ones
SCRIPTS=(
    "06_bc_inhibition_test_robust.py"   # ~10 min - PRIORITY (Abstract values)
    "01_resonance_frequency_analysis.py" # ~30-60 min
    "09_pattern_separation_optimization.py" # ~60-120 min - PRIORITY (Gamma claim)
    "03_beta_instability_analysis.py"   # ~45-60 min
    "04_bc_resonance_integration.py"    # ~60-120 min
    "07_network_size_comparison_robust.py" # ~30-60 min
    "05_additional_analysis_20hz.py"    # ~45-60 min
    "02_beta_mystery_investigation.py"  # ~60-90 min
    "08_bc_parameter_optimization.py"   # ~120-180 min - LONGEST
)

for script in "${SCRIPTS[@]}"; do
    echo ""
    echo "=========================================="
    echo "[$(date +%H:%M:%S)] Running: $script"
    echo "=========================================="
    
    LOG_FILE="$LOG_DIR/${script%.py}_${TIMESTAMP}.log"
    
    # Run script and capture all output
    if python3 "$script" 2>&1 | tee "$LOG_FILE"; then
        echo "[$(date +%H:%M:%S)] ✓ $script completed"
        # Move outputs into results dir
        mv -t "$RESULTS_DIR/" $(ls *.png *.tiff *.csv 2>/dev/null | grep -v "20260421") 2>/dev/null || true
    else
        echo "[$(date +%H:%M:%S)] ✗ $script FAILED — see $LOG_FILE"
        echo "Continuing with next script..."
    fi
done

echo ""
echo "=========================================="
echo "All scripts done at $(date)"
echo "Results: $RESULTS_DIR/"
echo "Logs:    $LOG_DIR/"
echo "=========================================="

# Print summary
echo ""
echo "Files generated:"
ls -la "$RESULTS_DIR/" | head -20
