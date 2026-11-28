#!/bin/zsh
# Inkling 2 Mini on an M3 Ultra 96 GB: the arms driver.  Plan item 23 of
# docs/plans/m3-ultra-96gb.md, run in the order of its section 4.2.  The receipts, the arm table
# and every rule a receipt must satisfy live in scripts/inkling_m3_ultra_receipt.py.
#
# RUN THIS ON THE MAC STUDIO, AND NOWHERE ELSE.  The driver asks the machine who it is
# (`…receipt.py preflight`) and stops if the answer is not an Apple M3 Ultra with
# applegpu_g15d read from Metal, 80 GPU cores and 96 GB: a receipt whose name says m3ultra may
# only come from the machine it names.  Nothing measured on an M5 is an M3 Ultra measurement,
# however the GPU was named.
#
# The two switches, which are not interchangeable (mtplx/nax_detect.py, mtplx/gpu_policy.py):
#
#   MLX_METAL_GPU_ARCH=applegpu_g15d   changes what MLX *reports*.  MLX reads it when its Metal
#       device is created, so it has to be set before MLX initializes — that is what the CI
#       rehearsal job (.github/workflows/ci.yml, m3-ultra-rehearsal) does in a fresh interpreter:
#       nax_detect.gpu_architecture() answers a generation-15 Ultra-class GPU and nax_available()
#       says no tensor units, on any Mac.  It is a rehearsal on somebody else's GPU.  THIS DRIVER
#       REFUSES IT, and refuses to write a receipt whose environment carries it.
#   MTPLX_FORCE_GPU_FAMILY_FALLBACK=1  changes only what MTPLX *routes to*, leaving the reported
#       architecture alone.  On the Ultra it is a measurement (section 4.2 step 5, items 4 to 7):
#       this GPU takes the M1-to-M4 lanes and the receipt carries the fallback.* counters that say
#       what the tensor-unit lanes declined.
#
# What the driver does per group: --self-check (no GPU), preflight (no model), the cooldown gate
# (idle until the die sensors are back at their starting value, at least 120 s — the rule
# mistakes/back-to-back-ab-arms-…-read-a-30-percent-thermal-throttle-as-a-policy-effect puts in
# every sustained-decode comparison), then one server boot measuring that group's arms with a
# cooldown and a die reading before each, then the receipt validator.  A switch is never flipped on
# a live daemon: each switch group is its own boot, because a flip invalidates the banked prefix
# and costs a cold re-prefill (mistakes/an-ab-runner-flipped-a-live-setting-…).  One switch per
# arm, enforced by the table and re-checked by the validator.
#
# Usage:
#   zsh scripts/inkling_m3_ultra_arms.sh --plan                      # no GPU: print the arms
#   zsh scripts/inkling_m3_ultra_arms.sh --stage reference --confirm # section 4.2 step 1
#   zsh scripts/inkling_m3_ultra_arms.sh --stage switches --confirm  # steps 3, 4, 5 + items 11-13
#   zsh scripts/inkling_m3_ultra_arms.sh --stage capacity --confirm  # step 6, the 1M window
#   zsh scripts/inkling_m3_ultra_arms.sh --stage all --confirm
#   zsh scripts/inkling_m3_ultra_arms.sh --validate-only             # receipts on disk only
# It reads git (status, rev-parse) and never commits, checks out, stashes or switches a branch; it
# only ever signals a server it started itself.
set -euo pipefail

WORKTREE=${0:A:h:h}
VENV=${MTPLX_M3ULTRA_PYTHON:-python3}
RECEIPT=${WORKTREE}/scripts/inkling_m3_ultra_receipt.py
OUT=${MTPLX_M3ULTRA_RECEIPT_DIR:-${WORKTREE}/benchmarks/results}
PORT=${MTPLX_M3ULTRA_PORT:-18931}
STAGE=all
CONFIRM=0
PLAN_ONLY=0
VALIDATE_ONLY=0

STAGES=(reference switches capacity)

while (( $# )); do
  case "$1" in
    --stage)
      (( $# >= 2 )) || { print -u2 '--stage needs a value'; exit 2 }
      STAGE=$2; shift 2 ;;
    --out)
      (( $# >= 2 )) || { print -u2 '--out needs a directory'; exit 2 }
      OUT=$2; shift 2 ;;
    --port)
      (( $# >= 2 )) || { print -u2 '--port needs a number'; exit 2 }
      PORT=$2; shift 2 ;;
    --confirm) CONFIRM=1; shift ;;
    --plan) PLAN_ONLY=1; shift ;;
    --validate-only) VALIDATE_ONLY=1; shift ;;
    *) print -u2 "unknown argument: $1"; exit 2 ;;
  esac
done

if [[ "$STAGE" == all ]]; then
  REQUESTED=($STAGES)
elif [[ " ${STAGES[@]} " == *" $STAGE "* ]]; then
  REQUESTED=($STAGE)
else
  print -u2 "unknown stage: $STAGE (reference, switches, capacity, all)"
  exit 2
fi

[[ -x "$VENV" ]] || { print -u2 "MTPLX_M3ULTRA_PYTHON is not executable: $VENV"; exit 2 }
[[ -f "$RECEIPT" ]] || { print -u2 "missing $RECEIPT"; exit 2 }
[[ "$PORT" == <-> ]] && (( PORT >= 1024 && PORT <= 65535 )) || { print -u2 "bad port: $PORT"; exit 2 }

# The rehearsal switch has no place here: it renames the GPU, and a receipt must describe the
# machine that produced it.
if [[ -n "${MLX_METAL_GPU_ARCH:-}" ]]; then
  print -u2 "MLX_METAL_GPU_ARCH=${MLX_METAL_GPU_ARCH} is set: that is the CI rehearsal switch. Unset it to measure this Mac."
  exit 2
fi

# A receipt is only repeatable if the tree it came from is repeatable (the DeepSeek brackets
# refuse the same thing).  Untracked scratch does not change what was measured.
if [[ -n "$(git -C "$WORKTREE" status --porcelain --untracked-files=no)" ]]; then
  print -u2 'tracked files differ from HEAD; refusing an unrepeatable measurement'
  exit 2
fi

# Drop every inherited runtime switch: an arm must carry the one switch its row names and nothing
# else.  The harness's own MTPLX_M3ULTRA_* variables stay.
for entry in ${(f)"$(env)"}; do
  name=${entry%%=*}
  [[ "$name" == MTPLX_* && "$name" != MTPLX_M3ULTRA_* ]] && unset "$name"
done
export PYTHONNOUSERSITE=1 PYTHONPATH="$WORKTREE"

STAMP=$(date -u +%Y-%m-%dT%H%M%SZ)
LOGDIR=${MTPLX_M3ULTRA_LOG_DIR:-${TMPDIR:-/tmp}/mtplx-m3ultra-logs}
mkdir -p "$OUT" "$LOGDIR"
LOG=${LOGDIR}/inkling-m3ultra-driver-${STAMP}.log

log() {
  print -r -- "$@" | tee -a "$LOG"
}

if (( VALIDATE_ONLY )); then
  log "validating the receipts under ${OUT}"
  "$VENV" "$RECEIPT" validate "$OUT" < /dev/null
  exit $?
fi

# Cheap, GPU-free discipline first: the harness's own rules, then who this machine is.
log "self-check (no GPU)"
self_rc=0
"$VENV" "$RECEIPT" --self-check < /dev/null | tee -a "$LOG" || self_rc=$pipestatus[1]
(( self_rc == 0 )) || { print -u2 "harness self-check failed with $self_rc"; exit 2 }

log "preflight: asking this machine what it is"
preflight_rc=0
"$VENV" "$RECEIPT" preflight < /dev/null >| ${LOGDIR}/inkling-m3ultra-preflight-${STAMP}.json || preflight_rc=$?
if (( preflight_rc != 0 )); then
  print -u2 "preflight refused this machine (exit $preflight_rc); see ${LOGDIR}/inkling-m3ultra-preflight-${STAMP}.json"
  exit $preflight_rc
fi

log "arms planned for stage(s): ${REQUESTED[*]}"
for stage in "${REQUESTED[@]}"; do
  "$VENV" "$RECEIPT" arms --stage "$stage" < /dev/null | tee -a "$LOG"
done

if (( PLAN_ONLY )); then
  log "plan only: nothing was loaded and no GPU was touched"
  exit 0
fi

COUNT=0
for stage in "${REQUESTED[@]}"; do
  LINES=$( "$VENV" "$RECEIPT" groups --stage "$stage" < /dev/null | wc -l | tr -d ' ' )
  COUNT=$(( COUNT + LINES ))
done
log "${COUNT} group boot(s): one server load per pack and per switch, arms within a group share it."
log "Each 256k and 1M arm is long. Confirm with --confirm; nothing has been loaded yet."
(( CONFIRM )) || { print -u2 'refusing to spend GPU time without --confirm'; exit 2 }

for stage in "${REQUESTED[@]}"; do
  log "=== stage ${stage} ==="
  while IFS=$'\t' read -r group_name group_arms; do
    [[ -n "$group_name" ]] || continue
    log "--- group ${group_name} (${group_arms}) ---"
    log "cooldown until the die is back at its starting value"
    cooldown_rc=0
    "$VENV" "$RECEIPT" cooldown < /dev/null >> "$LOG" 2>&1 || cooldown_rc=$?
    if (( cooldown_rc == 1 )); then
      print -u2 "the machine did not cool down (exit 1); refusing to measure an arm against a hot Mac"
      exit 1
    elif (( cooldown_rc == 2 )); then
      log "no die temperature available: continuing with the fixed 120 s wait only. These arms cannot carry a policy verdict."
    fi
    # The arm's own output goes to a file, never through a pipe: a child that forks a server is
    # read from the file (mistakes/, piping-a-boot-script-that-forks-a-background-watchdog-into-tail).
    log "measuring ${group_name}: watch it with tail -f ${LOG}"
    arm_rc=0
    "$VENV" "$RECEIPT" arm --group "$group_name" --out "$OUT" --port "$PORT" < /dev/null >> "$LOG" 2>&1 || arm_rc=$?
    print -r -- "$(tail -n 12 "$LOG")"
    if (( arm_rc == 6 )); then
      # A group whose pack is not on this machine is not a failure to retry: measuring it would
      # mean pulling a 20 GB artifact between arms, which changes the machine under the run.
      log "group ${group_name} skipped: its pack is not on this machine (${MTPLX_M3ULTRA_ALLOW_DOWNLOAD:+} set for downloads)"
      continue
    fi
    if (( arm_rc != 0 )); then
      print -u2 "group ${group_name} failed with exit ${arm_rc}; stopping so GPU time is not spent on a broken setup. Receipts already written stay under ${OUT}."
      exit $arm_rc
    fi
    validate_rc=0
    "$VENV" "$RECEIPT" validate "$OUT" < /dev/null 2>&1 | tee -a "$LOG" || validate_rc=$pipestatus[1]
    (( validate_rc == 0 )) || print -u2 "validator found problems in ${OUT} (exit ${validate_rc})"
  done < <("$VENV" "$RECEIPT" groups --stage "$stage" < /dev/null)
done

log "done. Receipts: ${OUT}/inkling-m3ultra-*.json"
log "validate them again with: zsh scripts/inkling_m3_ultra_arms.sh --validate-only"
