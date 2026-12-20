#!/usr/bin/env bash
set -euo pipefail

cd /root/DFUN/DFUN-Plus
mkdir -p reproduction_outputs/recip_mamba_clean
LOG_FILE="reproduction_outputs/recip_mamba_clean/queue.log"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "================================================================================"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] RecipMamba-Clean auto-queue started."
echo "Waiting for author_align_run (ALL_AUTHOR_ALIGN_DONE.ok + process exit)..."
echo "================================================================================"

while true; do
    if [ -f "reproduction_outputs/author_align/ALL_AUTHOR_ALIGN_DONE.ok" ] && ! pgrep -f "xrd_bench\.run_author_protocol_align" >/dev/null 2>&1; then
        break
    fi
    sleep 30
done

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] author_align_run finished and GPU is free. Waiting 15s..."
sleep 15

echo "================================================================================"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] STEP 1: Flagship Clean Candidates (clean_aux_heads & clean_marginal)"
echo "================================================================================"
python3 -u -m recip_mamba_clean.run_clean_suite \
    --variants clean_aux_heads clean_marginal \
    --output-dir reproduction_outputs/recip_mamba_clean

echo "================================================================================"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] STEP 2: DFUN Author-Original 80/20 Alignment (opXRD & RRUFF)"
echo "================================================================================"
python3 -u -m recip_mamba_clean.run_author_align_clean \
    --variant clean_aux_heads \
    --output-dir reproduction_outputs/recip_mamba_clean/author_align

python3 -u -m recip_mamba_clean.run_author_align_clean \
    --variant clean_marginal \
    --output-dir reproduction_outputs/recip_mamba_clean/author_align

echo "================================================================================"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] STEP 3: Full 5 Reviewer Ablations (consolidating all 7 variants)"
echo "================================================================================"
python3 -u -m recip_mamba_clean.run_clean_suite \
    --variants all \
    --output-dir reproduction_outputs/recip_mamba_clean

echo "ok" > reproduction_outputs/recip_mamba_clean/ALL_CLEAN_QUEUE_DONE.ok
echo "================================================================================"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] ALL RECIPMAMBA-CLEAN EXPERIMENTS COMPLETED!"
echo "================================================================================"
