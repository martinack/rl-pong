#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"

configs=(
#  "configs/pong-per-100-42.yaml"
#  "configs/pong-per-100-2106.yaml"
#  "configs/pong-per-100-4267.yaml"
#  "configs/pong-per-100-4711.yaml"
#  "configs/pong-per-100-6789.yaml"
#  "configs/pong-per-100-8121.yaml"
#  "configs/pong-rnd-100-42.yaml"
#  "configs/pong-rnd-100-2106.yaml"
#  "configs/pong-rnd-100-4267.yaml"
#  "configs/pong-rnd-100-4711.yaml"
#  "configs/pong-rnd-100-6789.yaml"
  "configs/pong-rnd-100-90061.yaml"
)

for config in "${configs[@]}"; do
  echo "Testing config $config"
  test -f "$config" || { echo "Config $config does not exist"; exit 1; }
done

for config in "${configs[@]}"; do
  echo "Starting training with $config"
  .venv/bin/python -m pong --config "$config"
done
