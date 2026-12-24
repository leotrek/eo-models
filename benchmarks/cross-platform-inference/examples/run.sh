#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python benchmark.py run "$1" --hardware synthetic-example
eo-models benchmark validate "$1/benchmark.json"
digest=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifact_sha256"])' "$1/benchmark.json")
eo-models artifact verify "$1/sigmoid.onnx" --sha256 "$digest"
python benchmark.py compare "$1/benchmark.json" results/m3/benchmark.json
