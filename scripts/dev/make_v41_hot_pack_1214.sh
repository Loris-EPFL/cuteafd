#!/usr/bin/env bash
# Build and serve lossless DeepSeek V4.1 Flash 1214 K3/K2.5 hot-expert packs.
#
# A hot pack keeps N routed experts per layer (N=2 or N=4 of 384) resident on
# the coordinator RTX 5090. Hot routes are computed locally at full EXL3 width;
# the Sparks receive the same (rows, top-k) wave with those routes masked
# (id=-1, weight 0), so they never read those experts' weights. Decode output
# is placement-only (lossless); prefill is unchanged and still reads every
# expert on the Sparks. Pack tiers must stay one family: 32 K3 layers
# (0-17, 26-39) + 8 K2.5 layers (18-25) -> decoder_tiers [25, 3].
#
# Selection uses the post-top-p decode/verify route stream (EXPERT_TOPP=0.85
# default) recorded by the coordinator's route log (PROFILE=expert-routes):
# masked routes (u32::MAX / -1 and zero-weight slots) never reach hot experts
# and are filtered; prefills are skipped. Each expert is scored by the UNION
# probability that at least one verify row selects it, empirically as the
# fraction of decode/verify waves containing it, times the Spark TP2 half it
# saves (see python/tools/hf/v41_hot_experts.py).
#
# IMPORTANT: the desktop HF snapshot rev 49bb6d33... (coordinator hybrid
# snapshot) holds REAL headers/.suh/.svh/.mul1 markers but SPARSE ZEROED
# .trellis bytes; it is passed as --marker-source. Real .trellis bytes come
# from the pristine Mia source (default ssh://hybr1d@spark-lan/home/hybr1d/
# mia1214-src, or $HOME/mia1214-src when present) via --source.
#
# Subcommands:
#   trace-plan       print exact commands to launch with the route log, capture
#                    a mixed code+prose+Mia-bench workload (~10k rows/layer)
#   capture          run that mixed workload against the running server
#   build [N ...]    normalize the trace and build N=2 and N=4 packs (CPU
#                    container), verify them, write copy configs (default N=2 4)
#   configs          write the copy configs without building packs
#   ab-plan          print the interleaved C1/C4/C8 A/B and fidelity plan
#   all              build + configs (capture is intentionally separate: the
#                    server must be launched with PROFILE=expert-routes first)
#
# Defaults: packs and configs under ~/Bureau/cuteafd-port-work/k25/hot/.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}
WORK=${WORK:-$HOME/Bureau/cuteafd-port-work/k25/hot}
TRACE_DIR=${TRACE_DIR:-$WORK/trace}
TRACE_LOG=${TRACE_LOG:-}
ROUTES_JSON=${ROUTES_JSON:-$WORK/v41-1214-routes.json}
MODEL_ID=${MODEL_ID:-local/DeepSeek-V4.1-Flash-1214-EXL3-v3-MIA29-hybrid}
MODEL_REV=${MODEL_REV:-49bb6d33e15a7a5573e40591db1e59ee691dd9cb}
SNAP=${SNAP:-$HOME/.cache/huggingface/hub/models--local--DeepSeek-V4.1-Flash-1214-EXL3-v3-MIA29-hybrid/snapshots/$MODEL_REV}
MARKER_SOURCE=${MARKER_SOURCE:-$SNAP}
if [[ -z "${MIA_SOURCE:-}" ]]; then
  if [[ -d "$HOME/mia1214-src" ]]; then MIA_SOURCE="$HOME/mia1214-src"
  else MIA_SOURCE="ssh://hybr1d@spark-lan/home/hybr1d/mia1214-src"; fi
fi
BASE_CONFIG=${BASE_CONFIG:-$HOME/Bureau/cuteafd-port-work/ds-retry/configs/n1214-k25.config}
IMAGE=${IMAGE:-cuteafd-coordinator-dev:latest}
URL=${URL:-http://127.0.0.1:8000}
HOST=${HOST:-$(hostname -s)}
N_LIST=${N_LIST:-"2 4"}
CAPTURE_TOKENS=${CAPTURE_TOKENS:-512}
CAPTURE_MULTI_TOKENS=${CAPTURE_MULTI_TOKENS:-192}

die() { echo "make_v41_hot_pack_1214: $*" >&2; exit "${2:-2}"; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing $1"; }

trace_plan() {
  cat <<EOF
# --- 1. Launch the CONTROL server with the route log (HOT_EXPERTS must be off!) ---
# With HOT_EXPERTS on, the Spark request has hot routes masked to -1 and the
# trace cannot tell them apart from top-p masked routes, biasing the selection.
# EXPERT_TOPP=0.85 pins the production post-top-p routing stream; the pack
# records top_p_filtered=true and only feeds unmasked routes to the selector.
mkdir -p "$TRACE_DIR"
cd "$REPO"
./run.sh --config "$BASE_CONFIG" --wip \${SLOT:-desk-v41exl3} \\
  --set HOT_EXPERTS= \\
  --set EXPERT_TOPP=0.85 \\
  --set PROFILE=expert-routes \\
  --set PROFILE_DIR="$TRACE_DIR" \\
  --set PROFILE_EXPERT_ROUTE_WEIGHTS=on \\
  --set PROFILE_EXPERT_INPUT_SAMPLE=0 \\
  --restart
# The coordinator writes $TRACE_DIR/expert-routes-$HOST.jsonl (one JSONL
# record per serving Spark wave: kind decode/mtp_verify/prefill, layer, rows,
# post-top-p topk, and weights because PROFILE_EXPERT_ROUTE_WEIGHTS=on).
# Do not pass HOT_EXPERTS, do not overlap benchmarks.

# --- 2. Mixed workload: code + prose + Mia bench prompt, ~10k decode rows/layer ---
# Run this script's capture mode (7 C1 prompts of 512 tokens + one C4 batch of
# 4 x 192 tokens; verify rows ~5-15):
"$0" capture
# Or the explicit raw curl equivalent (one C1 code prompt):
curl -sS "$URL/v1/chat/completions" -H 'content-type: application/json' \\
  -d '{"model":"$MODEL_ID","messages":[{"role":"user","content":"Write a Rust function that merges overlapping intervals, with documentation and tests."}],"max_tokens":512,"temperature":0,"stream":true,"stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":false}}' \\
  >/dev/null
# Mia bench prompt (prose, ~/Bureau/mia-recipe/tf1214/tools/bench.py DECODE_PROMPT):
curl -sS "$URL/v1/chat/completions" -H 'content-type: application/json' \\
  -d '{"model":"$MODEL_ID","messages":[{"role":"user","content":"Write a long, detailed essay about the history of the printing press, with many paragraphs. Do not stop early. Variation tag: trace-1"}],"max_tokens":512,"temperature":0,"stream":true,"stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":false}}' \\
  >/dev/null
# Or the unchanged Mia bench itself against the live server (captures its
# decode/multi prompt stream; API_KEY/API_KEY_FILE from env if the server needs one):
python3 -I "$HOME/Bureau/mia-recipe/tf1214/tools/bench.py" \\
  --url "$URL" --model "$MODEL_ID" --suite decode,multi \\
  --decode-tokens 256 --streams 1,4 --reps 1 \\
  --out "$TRACE_DIR/mia-bench.json"

# --- 3. Check the trace before building ---
python3 - "$TRACE_DIR/expert-routes-$HOST.jsonl" <<'PY'
import json,sys
rows=[0]*40; waves=[0]*40; masked=0; kinds={}
for line in open(sys.argv[1]):
    try: r=json.loads(line)
    except json.JSONDecodeError: continue
    if r.get('event')!='expert_routes': continue
    k=r.get('kind'); kinds[k]=kinds.get(k,0)+1
    if k not in ('decode','mtp_verify'): continue
    l=r['layer']; rows[l]+=r['rows']; waves[l]+=1
    for row in r.get('topk',[]):
        masked+=sum(1 for e in row if e<0 or e>=384)
print('kinds',kinds,'decode/verify rows/layer min..max',min(rows),max(rows),'waves/layer',min(waves),max(waves),'masked slots',masked)
PY
EOF
}

capture_workload() {
  need python3
  mkdir -p "$TRACE_DIR"
  local salt=${TRACE_SALT:-$(date +%s)}
  python3 - "$URL" "$MODEL_ID" "$salt" "$CAPTURE_TOKENS" "$CAPTURE_MULTI_TOKENS" <<'PY'
import json, os, sys, threading, urllib.request
url, model, salt, tokens, multi_tokens = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
CODE = [
    "Write a Python module that parses CSV files robustly (quotes, escapes, newlines in fields), with type inference and unit tests.",
    "Implement an LRU cache in Python with O(1) operations, plus a thread-safe variant and tests.",
    "Write a Rust function that merges overlapping intervals, with documentation and tests.",
]
PROSE = [
    "Write a detailed essay on how the Roman Republic fell and what lessons it holds for modern democracies.",
    "Explain how photosynthesis works, from light capture to the Calvin cycle, for a curious high-school student.",
    "Describe the history and cultural significance of tea across China, India and Britain.",
]
MIA = ("Write a long, detailed essay about the history of the printing press, with many paragraphs. "
       "Do not stop early. Variation tag: ")
headers = {"Content-Type": "application/json"}
key = os.environ.get("API_KEY", "").strip()
if not key and os.environ.get("API_KEY_FILE"):
    try:
        for line in open(os.environ["API_KEY_FILE"]):
            line = line.strip()
            if line and not line.startswith("#"):
                key = line.split(":", 1)[-1].strip(); break
    except OSError:
        pass
if key:
    headers["Authorization"] = "Bearer " + key
def chat(prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data:") and not line.endswith("[DONE]"):
                    continue
        return None
    except Exception as exc:  # noqa: BLE001 - report any failed request
        return f"{type(exc).__name__}: {exc}"
errors = []
prompts = CODE + PROSE
for index, prompt in enumerate(prompts):
    err = chat(prompt + f"\n\n(Trace variation {salt}-c1-{index}.)", tokens)
    if err:
        errors.append(err)
    print(f"C1 {index + 1}/{len(prompts)} {'ERR ' + err if err else 'ok'}", flush=True)
# One concurrent C4 batch mixes the Mia bench prompt with code/prose variants.
batch = [
    MIA + f"{salt}-c4-0",
    MIA + f"{salt}-c4-1",
    CODE[0] + f" Variation {salt}-c4-2.",
    PROSE[1] + f" Trace variation {salt}-c4-3.",
]
barrier = threading.Barrier(len(batch))
def worker(index, prompt):
    barrier.wait()
    err = chat(prompt, multi_tokens)
    if err:
        errors.append(err)
threads = [threading.Thread(target=worker, args=(i, p)) for i, p in enumerate(batch)]
for thread in threads: thread.start()
for thread in threads: thread.join()
print(f"C4 batch x{len(batch)} {'ERR' if errors else 'ok'}", flush=True)
if errors:
    print("capture failed:", errors, file=sys.stderr)
    sys.exit(1)
PY
  local log=${TRACE_LOG:-}
  if [[ -z "$log" ]]; then
    log=$(ls -t "$TRACE_DIR"/expert-routes-*.jsonl 2>/dev/null | head -1 || true)
  fi
  [[ -n "$log" && -f "$log" ]] || die "route log not found under $TRACE_DIR; was the server launched with PROFILE=expert-routes and PROFILE_DIR=$TRACE_DIR?"
  python3 - "$log" <<'PY'
import json, sys
path = sys.argv[1]
rows = [0]*40; waves = [0]*40; masked = 0; kinds = {}
for line in open(path, errors="replace"):
    try: record = json.loads(line)
    except json.JSONDecodeError: continue
    if record.get("event") != "expert_routes": continue
    kind = record.get("kind"); kinds[kind] = kinds.get(kind, 0) + 1
    if kind not in ("decode", "mtp_verify"): continue
    layer = record["layer"]; rows[layer] += record["rows"]; waves[layer] += 1
    for row in record.get("topk", []):
        masked += sum(1 for e in row if e < 0 or e >= 384)
print(json.dumps({"trace": path, "kinds": kinds, "rows_per_layer": {"min": min(rows), "max": max(rows)},
                  "waves_per_layer": {"min": min(waves), "max": max(waves)}, "masked_slots": masked}))
if min(rows) < 4000:
    print("warning: fewer than 4000 decode/verify rows/layer; add prompts or tokens before building", file=sys.stderr)
PY
}

prepare_docker_mounts() {
  need docker
  mkdir -p "$WORK"
  REPO=$(cd "$REPO" && pwd)
  WORK=$(cd "$WORK" && pwd)
  mkdir -p "$TRACE_DIR"
  TRACE_DIR=$(cd "$TRACE_DIR" && pwd)
  [[ -d "$MARKER_SOURCE" ]] || die "marker snapshot missing: $MARKER_SOURCE"
  MARKER_SOURCE=$(cd "$MARKER_SOURCE" && pwd)
  DOCKER_MOUNTS=(-v "$REPO:/workspace/cuteafd" -v "$WORK:$WORK")
  if [[ "$TRACE_DIR" != "$WORK"/* && "$TRACE_DIR" != "$WORK" ]]; then
    DOCKER_MOUNTS+=(-v "$TRACE_DIR:$TRACE_DIR:ro")
  fi
  if [[ -n "${TRACE_LOG:-}" ]]; then
    local log_dir
    log_dir=$(cd "$(dirname "$TRACE_LOG")" && pwd)
    if [[ "$log_dir" != "$WORK" && "$log_dir" != "$WORK"/* \
          && "$log_dir" != "$TRACE_DIR" && "$log_dir" != "$TRACE_DIR"/* ]]; then
      DOCKER_MOUNTS+=(-v "$log_dir:$log_dir:ro")
    fi
  fi
  local routes_dir
  routes_dir=$(dirname "$ROUTES_JSON")
  mkdir -p "$routes_dir"
  routes_dir=$(cd "$routes_dir" && pwd)
  if [[ "$routes_dir" != "$WORK" && "$routes_dir" != "$WORK"/* ]]; then
    DOCKER_MOUNTS+=(-v "$routes_dir:$routes_dir")
  fi
  DOCKER_MOUNTS+=(-v "$MARKER_SOURCE:/marker:ro")
  if [[ "$MIA_SOURCE" == ssh://* ]]; then
    [[ -d "$HOME/.ssh" ]] || die "MIA_SOURCE is ssh:// but $HOME/.ssh is missing"
    DOCKER_MOUNTS+=(-v "$HOME/.ssh:/home/ubuntu/.ssh:ro")
    local include="$HOME/.config/NVIDIA/Sync/config/ssh_config"
    [[ -f "$include" ]] && DOCKER_MOUNTS+=(-v "$include:$include:ro")
    SOURCE_ARG="$MIA_SOURCE"
  else
    [[ -d "$MIA_SOURCE" ]] || die "MIA_SOURCE directory missing: $MIA_SOURCE"
    local mia_path
    mia_path=$(cd "$MIA_SOURCE" && pwd)
    DOCKER_MOUNTS+=(-v "$mia_path:/mia:ro")
    SOURCE_ARG=/mia
  fi
}

run_docker_bash() {
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/home/ubuntu \
    --entrypoint bash "${DOCKER_MOUNTS[@]}" "$IMAGE" -lc "$1"
}

verify_pack() {
  local out=$1
  python3 - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
doc = json.loads((out / "hot-experts.json").read_text())
assert doc["decoder_tiers"] == [25, 3], doc["decoder_tiers"]
assert doc["layers"] == 40 and len(doc["layers_selected"]) == 40
layers = {entry["layer"]: entry for entry in doc["layers_selected"]}
for layer in range(18, 26):
    assert layers[layer]["bits"] == {"gate": 25, "up": 25, "down": 25}, (layer, layers[layer]["bits"])
for layer in list(range(0, 18)) + list(range(26, 40)):
    assert layers[layer]["bits"] == {"gate": 3, "up": 3, "down": 3}, (layer, layers[layer]["bits"])
if "files" in doc:
    assert len(doc["files"]) == 40
    for name, size in doc["files"].items():
        assert (out / name).stat().st_size == size, name
sel = doc["selection"]
assert sel["route_source"] == "route_log" and sel["top_p_filtered"] is True, sel
assert sel["hit_probability_model"] == "empirical_wave_union", sel
print(json.dumps({"pack": str(out), "experts": sel["experts"],
                  "resident_bytes": doc["totals"]["rtx_bytes"],
                  "resident_gib": round(doc["totals"]["rtx_bytes"] / (1 << 30), 3),
                  "expected_spark_bytes_saved_per_wave": doc["totals"]["estimated_spark_bytes_saved_per_wave"],
                  "expected_spark_bytes_saved_fraction": sel["expected_spark_bytes_saved_fraction"],
                  "masked_routes": sel.get("masked_routes")}))
PY
}

write_config() {
  local n=$1 out_dir=$2 config_out=$3 prefill=$4
  [[ -f "$BASE_CONFIG" ]] || die "base config missing: $BASE_CONFIG"
  mkdir -p "$(dirname "$config_out")"
  python3 - "$BASE_CONFIG" "$config_out" "$out_dir" "$n" "$prefill" <<'PY'
import sys
from pathlib import Path
base, out, hot_dir, n, prefill = sys.argv[1:6]
lines = Path(base).read_text().splitlines()
drop = ("HOT_EXPERTS=", "RTX_EXPERT_LAYERS=", "EXPERT_TOPP=", "PREFILL_BATCH_TOKENS=")
kept = [line for line in lines if not line.startswith(drop)]
while kept and not kept[-1].strip():
    kept.pop()
if n == "4":
    note = """# N=4 pack: ~1.91 GiB compact arena, ~2.2 GiB planner charge. This copy
# uses PREFILL_BATCH_TOKENS=1344 to free ~0.5-0.6 GiB (prefill neutral at
# this chunk); the 1536 chunk is borderline against the ~2.3 GiB slack."""
else:
    note = """# N=2 pack: ~0.96 GiB compact arena, ~1.17 GiB planner charge (incl. the
# 2-lane workspace bound and staging), fits the ~2.3 GiB planner slack at
# GPU_MEMORY_CAP=31.25GiB with POOL_TOKENS=8519680 and PREFILL_BATCH_TOKENS
# unchanged. RTX_EXPERT_LAYERS=0 is required with HOT_EXPERTS."""
kept += [
    "",
    "# --- generated by scripts/dev/make_v41_hot_pack_1214.sh ---",
    note,
    f"HOT_EXPERTS={hot_dir}/v41-1214-n{n}",
    "RTX_EXPERT_LAYERS=0",
    "# Selection used the post-top-p route stream: keep the control arm identical.",
    "EXPERT_TOPP=0.85",
    f"PREFILL_BATCH_TOKENS={prefill}",
]
Path(out).write_text("\n".join(kept) + "\n")
PY
  echo "wrote $config_out (HOT_EXPERTS=$out_dir/v41-1214-n$n, PREFILL_BATCH_TOKENS=$prefill)"
}

write_configs() {
  local n_list=${1:-$N_LIST}
  local n prefill
  for n in $n_list; do
    case "$n" in
      2) prefill=${HOT2_PREFILL:-1536} ;;
      4) prefill=${HOT4_PREFILL:-1344} ;;
      *) die "configs only prepared for N=2 and N=4 (got $n)" ;;
    esac
    write_config "$n" "$WORK" "$WORK/n1214-k25-hot$n.config" "$prefill"
  done
}

build_packs() {
  local n_list=${1:-$N_LIST}
  mkdir -p "$WORK" "$TRACE_DIR"
  local route_logs=()
  if [[ -n "$TRACE_LOG" ]]; then
    route_logs=("$TRACE_LOG")
  else
    shopt -s nullglob
    route_logs=("$TRACE_DIR"/expert-routes-*.jsonl)
    shopt -u nullglob
  fi
  [[ ${#route_logs[@]} -gt 0 ]] || die "no route log: set TRACE_LOG=... or run '$0 capture' first (expected $TRACE_DIR/expert-routes-*.jsonl)"
  local log
  for log in "${route_logs[@]}"; do
    [[ -f "$log" ]] || die "route log missing: $log"
  done
  prepare_docker_mounts
  local cmd="cd /workspace/cuteafd && python3 python/tools/hf/v41_hot_experts.py"
  for log in "${route_logs[@]}"; do
    cmd+=" --route-log $(printf '%q' "$log")"
  done
  cmd+=" --write-counts $(printf '%q' "$ROUTES_JSON") --routing-only --layers 40 --experts 384"
  echo "== normalize route log -> $ROUTES_JSON"
  run_docker_bash "$cmd"
  local n out_dir select_only
  [[ "${SELECT_ONLY:-0}" == 1 ]] && select_only=" --select-only" || select_only=""
  for n in $n_list; do
    [[ "$n" =~ ^[0-9]+$ ]] || die "pack size must be an integer, got $n"
    out_dir="$WORK/v41-1214-n$n"
    echo "== build N=$n pack -> $out_dir (source=$SOURCE_ARG, marker-source=49bb snapshot${select_only:+, select-only})"
    cmd="cd /workspace/cuteafd && python3 python/tools/hf/v41_hot_experts.py"
    cmd+=" --counts $(printf '%q' "$ROUTES_JSON")"
    cmd+=" --source $(printf '%q' "$SOURCE_ARG") --marker-source /marker"
    cmd+=" --k $n --rows-per-wave 5-15 --out $(printf '%q' "$out_dir") --layers 40 --experts 384$select_only"
    run_docker_bash "$cmd"
    verify_pack "$out_dir"
  done
  write_configs "$n_list"
}

ab_plan() {
  cat <<EOF
# --- Planner smoke (must not change KV pool for N=2) ---
cd "$REPO"
./run.sh --config "$WORK/n1214-k25-hot2.config" --wip \${SLOT:-desk-v41exl3} --dry-run
# Expect: GPU_MEMORY_CAP=31.25GiB, POOL_TOKENS stays 8519680, a
# "V4.1 hot expert cache" charge ~1.17 GiB (N=2, 0.96 GiB arena + 2-lane
# workspace + staging), "total v41 hot experts 40", pool unchanged.
# N=4 (control config at HOT4_PREFILL=1344): ~2.2 GiB charge; check the planner
# admits it. If 1536 is desired for N=4, use --set PREFILL_BATCH_TOKENS=1536
# only when the dry-run still keeps the pool.

# --- Interleaved A/B: control vs hot pack, one slot, pinned defaults ---
# Both arms: same base config, EXPERT_TOPP=0.85 (post-top-p routing), same GPU
# caps, same 400 W RTX limit, same prompts/salt. Control is the hot2 copy with
# HOT_EXPERTS cleared; candidate is the copy unchanged. Run 3 ABBA pairs and
# compare medians; alternate the order each pair (A-B, B-A, A-B) to cancel drift.
# C1/C4/C8 matched decode (Mia bench, --salt fixes the prompts):
cd "$REPO"
ARM_SALT=hot1214ab
BENCH="$HOME/Bureau/mia-recipe/tf1214/tools/bench.py"
for pair in 1 2 3; do
  for arm in \${ARMS:-control hot2}; do
    if [[ "\$arm" == control ]]; then
      ./run.sh --config "$WORK/n1214-k25-hot2.config" --wip \${SLOT:-desk-v41exl3} \\
        --set HOT_EXPERTS= --restart
    else
      ./run.sh --config "$WORK/n1214-k25-hot2.config" --wip \${SLOT:-desk-v41exl3} --restart
    fi
    python3 -I "\$BENCH" --url "$URL" --model "$MODEL_ID" \\
      --suite multi --streams 1,4,8 --decode-tokens 256 --reps 2 \\
      --salt "\$ARM_SALT" --out "$WORK/ab-hot2-\${arm}-pair\${pair}.json"
    curl -sS "$URL/v1/stats" > "$WORK/ab-hot2-\${arm}-pair\${pair}.stats.json"
  done
done
# Report: decode tok/s at C1/C4/C8, acceptance (proposed/accepted), errors,
# /v1/stats expert_usage decode counts, and planner pool from the launch log.
# Repeat with n1214-k25-hot4.config replacing hot2 if the N=4 planner dry-run fits.

# --- Fidelity verdict: MUST be identical to control (placement-only change) ---
# Run each arm alone (bench lockout; no other clients):
#   CONFIRM=1 ./run-v41-fidelity.sh        (in ~/Bureau/cuteafd-port-work, MODE=panel standard-v2)
# Control (HOT_EXPERTS=) and candidate (hot2) must give the same verdict JSON
# (pass=true), top1 and KL to the digit (modulo nothing: the local hot EXL3
# partial joins the same reduction as one extra plane; only placement differs).
# Also confirm lossless speculation invariant: greedy exactness / spec==decode
# tests unchanged, and acceptance/tokens-per-round match control within noise.
# If fidelity verdict or top1/KL differs, reject the pack and inspect the
# local hot kernel reduction before speed claims.
EOF
}

main() {
  local command=${1:-trace-plan}
  shift || true
  case "$command" in
    trace-plan|trace) trace_plan ;;
    capture) capture_workload ;;
    build) build_packs "$@" ;;
    configs) write_configs "$@" ;;
    ab-plan|ab) ab_plan ;;
    all) build_packs "$@" ;;
    -h|--help|help) sed -n '1,60p' "$0" ;;
    *) die "unknown command $command (trace-plan|capture|build|configs|ab-plan|all)" ;;
  esac
}

main "$@"
