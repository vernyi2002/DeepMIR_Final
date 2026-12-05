#!/bin/bash
# Era model v2: year head + pitch/stretch augmentation; baselines re-scored with the same metrics.
cd ~/dmir_final
PY="env PYTHONPATH=.cache/pylib $HOME/ACE-Step-1.5/.venv/bin/python scripts/m3_era_ft.py"
for s in 0 1 2; do $PY reeval --run work/era/ft/LPFT_L8_c30_s$s > work/era/ft/reeval_s$s.log 2>&1; done
C="--layers 8 --lr 2e-5 --epochs 8"
$PY train $C --reg 1 --aug 0.5 --seed 0 > work/era/ft/LPFT_L8_c30_reg1_aug0.5_s0.log 2>&1
$PY train $C --reg 1 --seed 0          > work/era/ft/LPFT_L8_c30_reg1_s0.log 2>&1
$PY train $C --aug 0.5 --seed 0        > work/era/ft/LPFT_L8_c30_aug0.5_s0.log 2>&1
$PY train $C --reg 1 --aug 0.5 --seed 1 > work/era/ft/LPFT_L8_c30_reg1_aug0.5_s1.log 2>&1
$PY train $C --reg 1 --aug 0.5 --seed 2 > work/era/ft/LPFT_L8_c30_reg1_aug0.5_s2.log 2>&1
echo done
