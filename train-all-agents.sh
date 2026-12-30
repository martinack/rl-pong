#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"

configs=(
  "configs/pong-per-100-42.yaml"
  "configs/pong-per-100-63.yaml"
  "configs/pong-per-100-81.yaml"
  "configs/pong-per-100-422.yaml"
  "configs/pong-per-100-471.yaml"

  "configs/pong-per-100-1337.yaml"
  "configs/pong-per-100-2106.yaml"
  "configs/pong-per-100-3073.yaml"
  "configs/pong-per-100-4267.yaml"
  "configs/pong-per-100-4711.yaml"

  "configs/pong-per-100-6323.yaml"
  "configs/pong-per-100-6789.yaml"
  "configs/pong-per-100-8121.yaml"
  "configs/pong-per-100-9006.yaml"
  "configs/pong-per-100-13373.yaml"

  "configs/pong-per-100-21068.yaml"
  "configs/pong-per-100-30731.yaml"
  "configs/pong-per-100-42677.yaml"
  "configs/pong-per-100-67896.yaml"
  "configs/pong-per-100-90061.yaml"


  "configs/pong-rnd-100-42.yaml"
  "configs/pong-rnd-100-63.yaml"
  "configs/pong-rnd-100-81.yaml"
  "configs/pong-rnd-100-422.yaml"
  "configs/pong-rnd-100-471.yaml"

  "configs/pong-rnd-100-1337.yaml"
  "configs/pong-rnd-100-2106.yaml"
  "configs/pong-rnd-100-3073.yaml"
  "configs/pong-rnd-100-4267.yaml"
  "configs/pong-rnd-100-4711.yaml"

  "configs/pong-rnd-100-6323.yaml"
  "configs/pong-rnd-100-6789.yaml"
  "configs/pong-rnd-100-8121.yaml"
  "configs/pong-rnd-100-9006.yaml"
  "configs/pong-rnd-100-13373.yaml"
  
  "configs/pong-rnd-100-21068.yaml"
  "configs/pong-rnd-100-30731.yaml"
  "configs/pong-rnd-100-42677.yaml"
  "configs/pong-rnd-100-67896.yaml"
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
