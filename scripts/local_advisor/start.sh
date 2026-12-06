#!/usr/bin/env bash
set -euo pipefail
advisor_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
advisor_root="${SIMJECTURE_ADVISOR_ROOT:-$advisor_project/local-advisor}"
advisor_binary="$advisor_root/linux/llama-server"
advisor_model="$advisor_root/models/Simjecture-Qwen3.5-9B-RL16-Q4_K_M.gguf"
for advisor_file in "$advisor_binary" "$advisor_model"; do
  [[ -f "$advisor_file" ]] || { echo "Missing local advisor file: $advisor_file" >&2; exit 1; }
done
[[ -x "$advisor_binary" ]] || chmod +x "$advisor_binary"
export LD_LIBRARY_PATH="$advisor_root/linux${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1
exec "$advisor_binary" -m "$advisor_model" --alias Simjecture-Qwen3.5-9B-RL16-Q4_K_M \
  --host 127.0.0.1 --port "${SIMJECTURE_ADVISOR_PORT:-18765}" \
  -c "${SIMJECTURE_ADVISOR_CONTEXT:-131072}" -ngl 0 -np 1 -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --no-context-shift --offline "$@"
