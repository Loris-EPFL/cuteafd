#!/usr/bin/env bash
# Build and serve DeepSeek V4.1 Flash 1214 K3/Pack hot-expert packs.
#
# A hot pack keeps the hottest N routed experts per layer (of 384) resident on
# the coordinator RTX 5090. Hot routes are computed locally at full EXL3 width;
# the Sparks receive the same (rows, top-k) wave with those routes masked
# (id=-1, weight 0), so they never read those experts' weights. The local hot
# partial joins the final reduction as one extra BF16 plane before the single
# final rounding, so hot-on changes FP32 addition order relative to control:
# treat control-vs-hot DET hashes and generated-row fidelity as measured gates,
# not as guaranteed byte identity. Prefill is unchanged and still reads every
# expert on the Sparks. Pack tiers must stay one family. The active local
# snapshot rev 31cccd... has all 40 layers K3 (layers 18-25 are the legacy K3
# re-encode) -> decoder_tiers [2, 3]; the optional native-K2.5 snapshot rev
# 49bb... has layers 18-25 at K2.5 -> decoder_tiers [25, 3].
#
# Selection uses the post-top-p decode/verify route stream (EXPERT_TOPP=0.85
# default) recorded by the coordinator's route log (PROFILE=expert-routes):
# masked routes (u32::MAX / -1 and zero-weight slots) never reach hot experts
# and are filtered; prefills are skipped. Each expert is scored by the UNION
# probability that at least one verify row selects it, empirically as the
# fraction of decode/verify waves containing it, times the Spark TP2 half it
# saves (see python/tools/hf/v41_hot_experts.py).
#
# IMPORTANT: desktop hybrid snapshots hold REAL headers/.suh/.svh/.mul1
# markers but SPARSE ZEROED .trellis bytes; pass the matching snapshot as
# --marker-source. Real .trellis bytes come from the real publication (default
# ssh://hybr1d@spark-lan/home/hybr1d/mia1214-src, or $HOME/mia1214-src when
# present) via --source; source and marker tiers must match.
#
# Subcommands:
#   trace-plan       print exact commands to launch with the route log and
#                    replay the omp agent corpus (120 requests, C8)
#   capture          run the legacy short mixed workload against the server
#   build [N ...]    normalize the trace and build the requested hot packs (CPU
#                    container), verify them, write copy configs (default N=3 5)
#   configs          write the copy configs without building packs
#   ab-plan          print the interleaved C4/C8/C16 A/B and lossless-gate plan
#   all              build + configs (capture is intentionally separate: the
#                    server must be launched with PROFILE=expert-routes first)
#
# Defaults: packs and configs under ~/Bureau/cuteafd-port-work/k25/hot/.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}
WORK=${WORK:-$HOME/Bureau/cuteafd-port-work/k25/hot}
TRACE_DIR=${TRACE_DIR:-$WORK/trace-agent-c8}
TRACE_LOG=${TRACE_LOG:-}
ROUTES_JSON=${ROUTES_JSON:-$WORK/v41-1214-routes.json}
MODEL_ID=${MODEL_ID:-local/DeepSeek-V4.1-Flash-1214-EXL3-v3-MIA29-hybrid}
BASE_CONFIG=${BASE_CONFIG:-$HOME/Bureau/cuteafd-port-work/ds-retry/configs/n1214.config}
if [[ -z "${MODEL_REV:-}" ]]; then
  MODEL_REV=$(sed -n 's/^MODEL_REVISION=//p' "$BASE_CONFIG" 2>/dev/null | head -1)
fi
MODEL_REV=${MODEL_REV:-31cccd269346f8e23bb75e24d47021e0689c2ebe}
SNAP=${SNAP:-$HOME/.cache/huggingface/hub/models--local--DeepSeek-V4.1-Flash-1214-EXL3-v3-MIA29-hybrid/snapshots/$MODEL_REV}
MARKER_SOURCE=${MARKER_SOURCE:-$SNAP}
if [[ -z "${MIA_SOURCE:-}" ]]; then
  if [[ -d "$HOME/mia1214-src" ]]; then MIA_SOURCE="$HOME/mia1214-src"
  else MIA_SOURCE="ssh://hybr1d@spark-lan/home/hybr1d/mia1214-src"; fi
fi
IMAGE=${IMAGE:-cuteafd-coordinator-dev:latest}
URL=${URL:-http://127.0.0.1:8000}
HOST=${HOST:-$(hostname -s)}
# 2M KV tokens fit C8 x 150K (~1.2M) and leave the 31.25 GiB RTX cap room for
# a <=2.8 GB hot-pack planner charge (see notes in k25/impl/HotExperts-recipe.md).
HOT_POOL_TOKENS=${HOT_POOL_TOKENS:-2097152}
N_LIST=${N_LIST:-"3 5"}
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
./run.sh --config "$BASE_CONFIG" --wip \${SLOT:-w4} \\
  --set HOT_EXPERTS= \\
  --set EXPERT_TOPP=0.85 \\
  --set POOL_TOKENS="$HOT_POOL_TOKENS" \\
  --set CONCURRENCY=8 \\
  --set PROFILE=expert-routes \\
  --set PROFILE_DIR="$TRACE_DIR" \\
  --set PROFILE_EXPERT_ROUTE_WEIGHTS=on \\
  --set PROFILE_EXPERT_INPUT_SAMPLE=0 \\
  --restart
# The coordinator writes $TRACE_DIR/expert-routes-$HOST.jsonl (one JSONL
# record per serving Spark wave: kind decode/mtp_verify/prefill, layer, rows,
# post-top-p topk, and weights because PROFILE_EXPERT_ROUTE_WEIGHTS=on).
# Do not pass HOT_EXPERTS, do not overlap benchmarks.

# --- 2. Realistic agent traffic: replay the omp corpus (120 requests, C8) ---
# Corpus: 8 conversations, median 70.5K prompt tokens, max 142.6K; --concurrency 8
# matches production C8 and exercises the hot-pack target (27-44 verify rows).
# Every request streams one completion; no other benchmark may overlap.
python3 /home/hybr1d/Bureau/cuteafd-port-work/tools/agent_replay.py run \\
  --url "$URL" --model "$MODEL_ID" \\
  --concurrency 8 --max-requests 120 \\
  --out /home/hybr1d/Bureau/cuteafd-port-work/ar/hot-trace-agent-c8.json
# Optional skew-stability replay at C4 (full corpus):
# python3 /home/hybr1d/Bureau/cuteafd-port-work/tools/agent_replay.py run \\
#   --url "$URL" --model "$MODEL_ID" --concurrency 4 --max-requests 120 \\
#   --out /home/hybr1d/Bureau/cuteafd-port-work/ar/hot-trace-agent-c4.json
# The unchanged Mia bench can also be run for a C4/C8 prompt stream:
# python3 -I "$HOME/Bureau/mia-recipe/tf1214/tools/bench.py" \\
#   --url "$URL" --model "$MODEL_ID" --suite multi \\
#   --decode-tokens 256 --streams 4,8 --reps 1 --salt hot1214trace \\
#   --out "$TRACE_DIR/mia-bench.json"

# --- 3. Per-expert routing stats and route-log sanity ---
# Fresh-launch /v1/stats expert_usage is cumulative since server start; the
# flattened decode_routed_rows is layer-major [40*384] u64 (index layer*384+expert),
# counts executed routed rows INCLUDING rejected verifier rows, and is recorded
# BEFORE EXPERT_TOPP (raw routing). Prefer the post-top-p route log below for
# selection; use stats as a cross-check/fallback (--counts stats.json sets
# top_p_filtered=false). For a non-fresh server, snapshot before/after and
# subtract the two 15360-element decode_routed_rows arrays elementwise.
curl -sS "$URL/v1/stats" > "$TRACE_DIR/stats-agent.json"
jq '{enabled:.expert_usage.enabled, semantics:.expert_usage.semantics,
     geometry:.expert_usage.geometry,
     decode_len:(.expert_usage.windows.total.decode_routed_rows|length),
     prefill_len:(.expert_usage.windows.total.prefill_routed_rows|length),
     decode_routed_rows:.expert_usage.windows.total.decode,
     prefill_routed_rows:.expert_usage.windows.total.prefill}' \\
  "$TRACE_DIR/stats-agent.json"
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
print('kinds',kinds,'decode/verify rows/layer min..max',min(rows),max(rows),
      'waves/layer',min(waves),max(waves),'masked slots',masked)
PY
# Build from the logged post-top-p stream (preferred; records top_p_filtered=true):
#   TRACE_LOG="$TRACE_DIR/expert-routes-$HOST.jsonl" "$0" build 3 5
# Stats fallback: wrap/subtract the stats JSON counts if needed and invoke
# `v41_hot_experts.py --counts <stats.json>` inside the Docker mounts prepared
# by this script (route_source=expert_usage_decode, top_p_filtered=false; scale
# raw pre-top-p frequencies to post-top-p with the agent-replay route log, not
# stats alone).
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
  python3 - "$out" "${MARKER_SOURCE:-}" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
doc = json.loads((out / "hot-experts.json").read_text())
marker = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
expected_bits = {}
if marker is not None and (marker / "quantization_config.json").is_file():
    qc = json.loads((marker / "quantization_config.json").read_text())
    storage = qc.get("tensor_storage", {})
    for layer in range(40):
        entry = storage.get(f"layers.{layer}.ffn.experts.0.w1", {})
        bits = entry.get("bits_per_weight")
        if bits is not None:
            expected_bits[layer] = 25 if bits in (2.5, 25) else int(bits)
if expected_bits:
    expected_tiers = [2, 3] if 25 not in expected_bits.values() else [25, 3]
    assert doc["decoder_tiers"] == expected_tiers, (doc["decoder_tiers"], expected_tiers)
else:
    expected_tiers = [25, 3] if any(
        e["bits"].get("gate") == 25 for e in doc["layers_selected"]) else [2, 3]
assert doc["layers"] == 40 and len(doc["layers_selected"]) == 40
layers = {entry["layer"]: entry for entry in doc["layers_selected"]}
for layer, entry in layers.items():
    bits = expected_bits.get(layer, 25 if expected_tiers == [25, 3] and 18 <= layer < 26 else 3)
    assert entry["bits"] == {"gate": bits, "up": bits, "down": bits}, (layer, entry["bits"])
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
  python3 - "$BASE_CONFIG" "$config_out" "$out_dir" "$n" "$prefill" "$HOT_POOL_TOKENS" <<'PY'
import sys
from pathlib import Path
base, out, hot_dir, n, prefill, pool = sys.argv[1:7]
lines = Path(base).read_text().splitlines()
drop = ("HOT_EXPERTS=", "RTX_EXPERT_LAYERS=", "EXPERT_TOPP=", "PREFILL_BATCH_TOKENS=", "POOL_TOKENS=")
kept = [line for line in lines if not line.startswith(drop)]
while kept and not kept[-1].strip():
    kept.pop()
note = f"""# N={n} hot pack: the planner charges the compact arena (about {n}x trellis
# bytes + per-expert scales/rotations + 12,292 B/layer) plus 2 lane workspaces
# and max-tensor staging. POOL_TOKENS={pool} fits C8 x 150K and leaves room
# under GPU_MEMORY_CAP=31.25GiB; RTX_EXPERT_LAYERS=0 is required."""
kept += [
    "",
    "# --- generated by scripts/dev/make_v41_hot_pack_1214.sh ---",
    note,
    f"HOT_EXPERTS={hot_dir}/v41-1214-n{n}",
    "RTX_EXPERT_LAYERS=0",
    "# Selection used the post-top-p route stream: keep the control arm identical.",
    "EXPERT_TOPP=0.85",
    f"PREFILL_BATCH_TOKENS={prefill}",
    f"POOL_TOKENS={pool}",
]
Path(out).write_text("\n".join(kept) + "\n")
PY
  echo "wrote $config_out (HOT_EXPERTS=$out_dir/v41-1214-n$n, PREFILL_BATCH_TOKENS=$prefill, POOL_TOKENS=$HOT_POOL_TOKENS)"
}

write_configs() {
  local n_list=${1:-$N_LIST}
  local n prefill
  for n in $n_list; do
    [[ "$n" =~ ^[0-9]+$ ]] || die "pack size must be an integer, got $n"
    if [[ "$n" == 2 ]]; then prefill=${HOT2_PREFILL:-1536}
    elif [[ "$n" == 4 ]]; then prefill=${HOT4_PREFILL:-1536}
    else prefill=${HOT_PREFILL:-1536}; fi
    write_config "$n" "$WORK" "$WORK/n1214-hot$n.config" "$prefill"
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
    echo "== build N=$n pack -> $out_dir (source=$SOURCE_ARG, marker=$MARKER_SOURCE${select_only:+, select-only})"
    cmd="cd /workspace/cuteafd && python3 python/tools/hf/v41_hot_experts.py"
    cmd+=" --counts $(printf '%q' "$ROUTES_JSON")"
    cmd+=" --source $(printf '%q' "$SOURCE_ARG") --marker-source /marker"
    cmd+=" --k $n --rows-per-wave 27-44 --out $(printf '%q' "$out_dir") --layers 40 --experts 384$select_only"
    run_docker_bash "$cmd"
    verify_pack "$out_dir"
  done
  write_configs "$n_list"
}

ab_plan() {
  cat <<EOF
# --- Planner smoke (all hot arms and control use the same POOL_TOKENS) ---
cd "$REPO"
./run.sh --config "$WORK/n1214-hot3.config" --wip \${SLOT:-w4} --dry-run
# Expect GPU_MEMORY_CAP=31.25GiB, POOL_TOKENS=$HOT_POOL_TOKENS, a "V4.1 hot
# expert cache" charge ~2.1 GB (N=3: 1.49 GiB arena + 2-lane workspace bound
# + max-tensor staging), and "total v41 hot experts 40". The N=5 charge is
# ~2.9 GB and still fits at POOL_TOKENS=$HOT_POOL_TOKENS. Control configs are
# the same file with --set HOT_EXPERTS= so KV capacity is identical.

# --- Interleaved A/B at C4/C8/C16 (Mia bench) and agent replay C4/C8 ---
# Compare control, N=3 and N=5 with 3 ABBA pairs each, changing only
# HOT_EXPERTS; fix EXPERT_TOPP=0.85, POOL_TOKENS=$HOT_POOL_TOKENS,
# PREFILL_BATCH_TOKENS=1536, salt and the 400 W RTX limit.
BENCH="$HOME/Bureau/mia-recipe/tf1214/tools/bench.py"
python3 -I "\$BENCH" --url "$URL" --model "$MODEL_ID" \\
  --suite multi --streams 4,8,16 --decode-tokens 256 --reps 2 \\
  --salt hot1214ab --out "$WORK/ab-\${arm}-\${pair}.json"
python3 /home/hybr1d/Bureau/cuteafd-port-work/tools/agent_replay.py run \\
  --url "$URL" --model "$MODEL_ID" --concurrency 4 --max-requests 48 \\
  --out /home/hybr1d/Bureau/cuteafd-port-work/ar/hot-ab-\${arm}-\${pair}-c4.json
python3 /home/hybr1d/Bureau/cuteafd-port-work/tools/agent_replay.py run \\
  --url "$URL" --model "$MODEL_ID" --concurrency 8 --max-requests 48 \\
  --out /home/hybr1d/Bureau/cuteafd-port-work/ar/hot-ab-\${arm}-\${pair}-c8.json

# --- Lossless gates: hot.rs adds one extra BF16 partial plane before the
# single final rounding, so control-vs-hot addition order differs ---
# 1) DET hashes: run tools/det_check.py (w4arm does this) on every arm and
#    compare DETALL control vs N=3/N=5. Do not assume equality: record it; if
#    strict bitwise lossless is required, any mismatch rejects the pack.
# 2) spec==decode: run det_check.py on the hot arm with dSpark on and on a
#    copy launched with --set SPECULATOR=off; every prompt hash must match.
# 3) Generated-row fidelity: CONFIRM=1 ./run-v41-fidelity.sh (in
#    ~/Bureau/cuteafd-port-work, MODE=panel standard-v2) on control and hot
#    arms; require pass=true and no material top1/KL regression, not assumed
#    digit-identical top1/KL.
# 4) Reject any arm with DET mismatch that strict lossless policy forbids,
#    spec!=decode, fidelity failure, or planner rejection; kill packs with no
#    >=0.15 ms/round net gain at 128K.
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
