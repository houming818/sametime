#!/usr/bin/env bash
set -euo pipefail

wheel=/home/nio/datasets/wheels/pyarrow-20.0.0-cp310-manylinux2014-x86_64.whl
pyarrow_root=/home/nio/opt/pyarrow20
dataset_root=/home/nio/datasets/flyem-male-cns-v1.0
graph_root="$dataset_root/g01-top4095"
evidence_root=ara/s3-generation/evidence/s3_connectome_substrate_comparison_g01

mkdir -p "$(dirname "$wheel")" "$pyarrow_root"
python3 ara/s3-generation/src/download_verified_ranges.py \
  --url "https://mirrors.aliyun.com/pypi/packages/4c/27/99922a9ac1c9226f346e3a1e15e63dee6f623ed757ff2893f9d6994a69d3/pyarrow-20.0.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" \
  --output "$wheel" \
  --sha256 15aa1b3b2587e74328a730457068dc6c89e6dcbf438d4369f572af9d320a25ee \
  --workers 8
unzip -qo "$wheel" -d "$pyarrow_root"
export PYTHONPATH="$pyarrow_root${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import pyarrow; print("pyarrow", pyarrow.__version__)'

nvidia-smi \
  --query-gpu=name,power.limit,temperature.gpu,memory.total,memory.used \
  --format=csv,noheader

rm -rf /tmp/g01-synthetic-graphs
python3 ara/s3-generation/src/s3_connectome_substrate_comparison_g01.py synthetic \
  --graph-dir /tmp/g01-synthetic-graphs \
  --nodes 31 \
  --graph-seed 13101
python3 ara/s3-generation/src/s3_connectome_substrate_comparison_g01.py run \
  --graph-dir /tmp/g01-synthetic-graphs \
  --out "$evidence_root/impl_smoke_seed13101" \
  --samples 256 \
  --presence-samples 256 \
  --repeat-probe-samples 32 \
  --feature-dim 32 \
  --embedding-dim 32 \
  --head-epochs 12 \
  --device cuda \
  --seed 13101

python3 ara/s3-generation/src/s3_connectome_substrate_comparison_g01.py prepare \
  --annotations "$dataset_root/body-annotations-male-cns-v1.0-minconf-0.5.feather" \
  --edges "$dataset_root/connectome-weights-male-cns-v1.0-minconf-0.5.feather" \
  --graph-dir "$graph_root" \
  --nodes 4095 \
  --graph-seed 13101
python3 ara/s3-generation/src/s3_connectome_substrate_comparison_g01.py run \
  --graph-dir "$graph_root" \
  --out "$evidence_root/pilot_seed13101" \
  --samples 2048 \
  --presence-samples 2048 \
  --repeat-probe-samples 256 \
  --feature-dim 128 \
  --embedding-dim 64 \
  --head-epochs 80 \
  --device cuda \
  --seed 13101

nvidia-smi \
  --query-gpu=name,power.limit,temperature.gpu,memory.total,memory.used \
  --format=csv,noheader
