#!/bin/bash
# Era model v2, final recipe: augmentation only (year read off the decade probabilities). Waits for seed 0.
cd ~/dmir_final
while kill -0 444077 2>/dev/null; do sleep 20; done
PY="env PYTHONPATH=.cache/pylib $HOME/ACE-Step-1.5/.venv/bin/python scripts/m3_era_ft.py"
C="--layers 8 --lr 2e-5 --epochs 8"
$PY train $C --aug 0.5 --seed 1 > work/era/ft/LPFT_L8_c30_aug0.5_s1.log 2>&1
$PY train $C --aug 0.5 --seed 2 > work/era/ft/LPFT_L8_c30_aug0.5_s2.log 2>&1
# the two year-head runs: add the "year from decade probabilities" error
$PY reeval --run work/era/ft/LPFT_L8_c30_reg1_aug0.5_s0 > work/era/ft/reeval_reg1_aug0.5_s0.log 2>&1
$PY reeval --run work/era/ft/LPFT_L8_c30_reg1_s0 > work/era/ft/reeval_reg1_s0.log 2>&1
echo done
