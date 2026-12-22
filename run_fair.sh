#!/usr/bin/env bash
# Run in a fresh checkout with requirements.txt and SciPy installed.
# Training and scoring are separate processes. Output files are regenerated in-place.
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
python download.py r1
python fair_data.py
python fair_cache.py
single_thread() {
    THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$@"
}
single_thread fair_rules.py
single_thread fair_timing.py
single_thread fair_budget.py
single_thread fair_four.py
single_thread fair_deploy.py plain
single_thread fair_deploy.py tiny
python fair_deploy.py full
for method in gru transformer; do
    for i in 0 1 2; do
        for source in teacher clean; do
            SPLIT="$i" SOURCE="$source" python fair_neural.py "$method"
        done
    done
done
for step in fit score; do
    for method in lora head; do
        for i in 0 1 2; do
            for source in teacher clean; do
                single_thread fair_adapter.py "$step" "$method" "$i" "$source"
            done
        done
    done
done
python fair_deploy.py check
python fair_frozen.py
python fair_export.py
# Set EXTRA=1 to rerun the supplemental resampling and corruption controls locally.
if [[ "${EXTRA:-0}" == 1 ]]; then
    single_thread fair_stress.py
    single_thread fair_replication.py
fi
