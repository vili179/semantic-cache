#!/usr/bin/env bash
# Download the public datasets and the local embedding model into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/cast data/minilm data/quac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

git clone --quiet --depth 1 https://github.com/apple/ml-qrecc "$work/qrecc"
unzip -qo "$work/qrecc/dataset/qrecc_data.zip" -d data

git clone --quiet --depth 1 https://github.com/daltonj/treccastweb "$work/cast"
for year in 2020 2021 2022; do
  mkdir -p "data/cast/$year"
  cp "$work/cast/$year/"*evaluation_topics*v1.0.json "data/cast/$year/"
done

git clone --quiet --depth 1 https://github.com/curai/medical-question-pair-dataset "$work/mqp"
cp "$work/mqp/mqp.csv" data/

curl -fsSL https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz |
  tar -xz -C data/minilm --strip-components 1
for split in train val; do
  curl -fsSL "https://s3.amazonaws.com/my89public/quac/${split}_v0.2.json" -o "data/quac/${split}_v0.2.json"
done
echo "data/ is ready"
