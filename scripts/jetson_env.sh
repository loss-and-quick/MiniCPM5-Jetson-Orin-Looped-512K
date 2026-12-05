#!/usr/bin/env bash
# Jetson Orin Nano Super environment preparation & safety helper
# Enforces MAXN_SUPER (ID 2), locks clocks, checks disk (<85%) & RAM headroom.
set -euo pipefail

usage() {
  cat <<EOF
Usage: $0 [--max-perf] [--status] [--reclaim-ram] [--restore-gui]
  --max-perf     Set nvpmodel -m 2 (MAXN_SUPER) and lock clocks via jetson_clocks
  --status       Print power mode, clocks, RAM, NVMe usage, and thermals
  --reclaim-ram  Safely drop page caches (and optionally stop gdm3 if STOP_GUI=1; never touches SSH/networking)
  --restore-gui  Restart gdm3 if previously stopped
EOF
}

check_disk_safety() {
  local pct
  pct=$(df --output=pcent / | tail -n 1 | tr -dc '0-9')
  local avail_gb
  avail_gb=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
  echo "[disk] root usage=${pct}% avail=${avail_gb}G (safety limit: <=85%, >=25G free)"
  if (( pct > 85 || avail_gb < 25 )); then
    echo "ERROR: Disk safety threshold breached! Aborting." >&2
    exit 1
  fi
}

show_status() {
  echo "=== Power & Clocks ==="
  sudo nvpmodel -q | head -n 2
  sudo jetson_clocks --show | grep -E "GPU|EMC|cpu0|FAN|NV Power"
  echo "=== Memory ==="
  free -h
  echo "=== Disk ==="
  check_disk_safety
  echo "=== Thermals ==="
  awk '{printf "%.1fC ", $1/1000} END {print ""}' /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null || true
}

if [[ $# -eq 0 ]]; then
  usage
  exit 0
fi

for arg in "$@"; do
  case "$arg" in
    --max-perf)
      sudo nvpmodel -m 2
      sudo jetson_clocks
      check_disk_safety
      ;;
    --reclaim-ram)
      sync
      echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
      if [[ "${STOP_GUI:-0}" == "1" ]]; then
        echo "[ram] Stopping gdm3 (SSH over l4tbr0/wlP1p1s0 unaffected)..."
        sudo systemctl stop gdm3 || true
        sleep 1
        sync
        echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
      fi
      free -h
      ;;
    --restore-gui)
      sudo systemctl start gdm3 || true
      ;;
    --status)
      show_status
      ;;
    *)
      usage
      exit 1
      ;;
  esac
done
