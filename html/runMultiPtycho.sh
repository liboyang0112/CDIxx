#!/bin/bash

WORKDIR="${1:-}"
if [ -z "$WORKDIR" ] || [ ! -d "$WORKDIR" ]; then
  echo "Usage: $0 <working_directory>"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$WORKDIR"

# Source environment
source "${HOME}/myenv.sh"
source "$SCRIPT_DIR/selectGPU.sh" 2>/dev/null
rm -f cdixx_stream.sock

TRACKING_FILE=".multiptycho_run_${USER}_$(date +%s)"
sh -c "echo \$\$ > '$TRACKING_FILE'; chmod 600 '$TRACKING_FILE'; exec stdbuf -oL -eL multi_ptycho_run multi_ptycho.cfg 2>&1" | \
  while IFS= read -r line || [ -n "$line" ]; do
    echo "[$(date '+%H:%M:%S')] $line"
  done | tee multiptycho.log >/dev/null 2>&1 &

WRAPPER_PID=$!
echo "Started reconstruction (tracking: $TRACKING_FILE, background PID: $WRAPPER_PID)"
exit 0
