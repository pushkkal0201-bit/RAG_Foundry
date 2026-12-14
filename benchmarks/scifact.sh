#!/usr/bin/env bash
set -euo pipefail
data=$(mktemp -d)
trap 'rm -rf "$data"' EXIT
fetch() {
    curl --retry 3 -fsSL "$1" -o "$data/$2"
    echo "$3  $data/$2" | sha256sum --check >&2
}
fetch https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip scifact.zip 536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165
unzip -q "$data/scifact.zip" -d "$data"
model=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
fetch "$model/tokenizer.json" tokenizer.json be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037
fetch "$model/onnx/model.onnx" model.onnx 6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452
OPENBLAS_NUM_THREADS=1 python -m benchmarks.scifact "$data"
