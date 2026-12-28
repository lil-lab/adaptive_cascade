#!/usr/bin/env bash
cd "$(dirname "$0")/.."

STREAM=${STREAM:-incremental_easy_first}  # or incremental_hard_first
TAU=${TAU:-0.5}    # ours
MU=${MU:-0.5}      # MLP
RISK=${RISK:-0.4}  # confidence
SEED=${SEED:-0}
MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
OUT=${OUT:?set OUT to the output folder}
ARGS="--stream $STREAM --data data --model $MODEL --seed $SEED --out $OUT"

# ours
python run.py $ARGS --tau $TAU
# adding --no_train for ours w/o distill
# adding --disable_no_tc for ours w/ vanilla

# MLP
# python run.py $ARGS --mu $MU

# confidence
# python run.py $ARGS --risk $RISK
