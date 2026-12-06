#!/usr/bin/env bash
# Regenerate every table and figure from scratch. Resumable: finished trainings are skipped.
#   DATA_ROOT=data OUT=runs bash run_all.sh            # both datasets
#   DATASETS=stl10 bash run_all.sh                      # one dataset
set -euo pipefail
DATA_ROOT=${DATA_ROOT:-data}
OUT=${OUT:-runs}
DATASETS=${DATASETS:-"stl10 eurosat"}
COMMON="--data_root $DATA_ROOT --out $OUT"

for ds in $DATASETS; do
  python bench.py --dataset "$ds" $COMMON
  # main comparison: 3 seeds for S, 2 for L, rows B and C
  for size in S L; do
    seeds="0 1 2"; [ "$size" = L ] && seeds="0 1"
    for seed in $seeds; do
      for method in vicreg distill; do
        python train.py --dataset "$ds" --method $method --size $size --seed $seed $COMMON
      done
    done
  done
  # required ablation (STL-10 only): 50% of the unlabeled subset, same epochs
  if [ "$ds" = stl10 ]; then
    for size in S L; do
      seeds="0 1 2"; [ "$size" = L ] && seeds="0 1"
      for seed in $seeds; do
        for method in vicreg distill; do
          python train.py --dataset "$ds" --method $method --size $size --seed $seed --unlabeled_frac 0.5 $COMMON
        done
      done
    done
  fi
  python evaluate.py --dataset "$ds" $COMMON
  python plots.py --dataset "$ds" $COMMON
done
