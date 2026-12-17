# DeepSeek V4.1 Flash

The v9 card set moves to the official `deepseek-ai/DeepSeek-V4.1-Flash-1214`
checkpoint with `ENGRAM_PLACEMENT=auto` (`local` / `mmap classic` on min `1×3`,
`spark` RemoteArena offload on max `2×6`) and retires both v8 StridedPLE cards
(alongside the earlier v6 Flash-1017 cards). The 1017 and StridedPLE
checkpoints, example configs, serving support, and historical measurements
remain available.

Automatic KV sizing uses the shared 2M-token target on every card, including
32 GB / RTX 5090. Placement and expert onboarding are fixed at that target;
the pool then grows into remaining admitted memory, within native encoding
limits. `KV_MAX_TOKENS` is unset by default and can explicitly cap growth.
See [memory policy](../options.md#memory-and-pools).

A core CuteAFD reference family. Releases are checked against this engine's own cards; correctness and memory safety gate, speed regressions are reported.

## Supported checkpoints / quants

- `deepseek-ai/DeepSeek-V4.1-Flash` / `deepseek-ai/DeepSeek-V4.1-Flash-1017` /
  `deepseek-ai/DeepSeek-V4.1-Flash-1214` — official releases: FP8 32x32-block
  coordinator weights (E4M3 + UE8M0 scales), native MXFP4 routed experts
  (E2M1 + UE8M0 per 32). `1214` keeps the identical checkpoint geometry and
  adds span-isolated chat control-token encoding (`encoding/encoding.py`
  `tokenize_prompt`), running directly from the official checkpoint with
  `ENGRAM_PLACEMENT=auto` (resolves to `local` / `mmap classic` on the 3-Spark
  min layout and `spark` RemoteArena offload on the 6-Spark max layout) and
  `HOST_CACHE_PLACEMENT=auto` (no StridedPLE repack).
- EXL3 K2–K4 routed-expert quants of the same checkpoint.
- NVIDIA ModelOpt NVFP4 release: native W4A4 routed experts (E2M1 weights
  and activations with E4M3 group-16 scales). The coordinator sends BF16
  hidden rows; Sparks quantize each routed row to FP4 before the MMA.
  **Not recommended**: fails the confident-top-1 fidelity check (see Known
  limits); use the official MXFP4 release.

**Starting configs** (v2.0.0 release cards, natural minimum and maximum; replace the
placeholder Spark hosts and addresses): Official MXFP4 [min](../../examples/configs/deepseek-v41-mxfp4-min.config) · [max](../../examples/configs/deepseek-v41-mxfp4-max.config).
Release-only limited-bandwidth showcases keep the same max topology and checkpoint:
[FP8/FP8 replies](../../examples/configs/deepseek-v41-mxfp4-max-fp8-reply.config) and
[NVFP4/NVFP4 replies](../../examples/configs/deepseek-v41-mxfp4-max-nvfp4-reply.config)
(prefill/decode). The standard configs keep BF16 replies; development artifacts
omit these optional combined compressed producers and reject explicit selection.
Official 1214 MXFP4 (`ENGRAM_PLACEMENT=auto`: `local` / `mmap classic` on min,
`spark` on max; `HOST_CACHE_PLACEMENT=auto`):
[min](../../examples/configs/v41-flash-1214-min.config) ·
[max](../../examples/configs/v41-flash-1214-max.config).
Byte-identical StridedPLE storage: [min](../../examples/configs/v41-flash-strided-min.config) · [max](../../examples/configs/v41-flash-strided-max.config).
Its U8 rows contain 256 FP8 weight bytes followed by eight UE8M0 scale bytes.
Three row-range parts per layer form one shared mapped row space;
`MAPPED_SCALE_PRELOAD_GIB` preloads both complete row tables (all parts, including embedded scales)
only when the full payload fits the cap and available host memory; smaller caps leave them mapped.
There is no separate scale-only preload. `ENGRAM_WARM` warms the whole mapped table.

## Routed-EXL3 hybrid snapshots (Mia-AiLab 2.9 bpw)

A hybrid checkpoint keeps the official coordinator (`config.json`, attention,
shared experts, router, head, Engram, dSpark and vision tensors) and replaces
only the 40 backbone routed experts with Mia-AiLab's 2.9 bpw EXL3 pack (MUL1
codebook: K3 on layers 0-17 and 23-39, K2 on layers 18-22, 384 experts, top-6).
The loader reads each projection's K from the tensor headers; nothing else in
the launch changes.

Compose the snapshot with `python/tools/hf/compose_v41_exl3_hybrid.py` (one
`--role coordinator` run on an RTX host, one `--role spark` run on every Spark
that already holds Mia's shards). Each run prints the snapshot revision, which
is the same on all hosts and is the value to pin as `MODEL_REVISION`:

```bash
python3 python/tools/hf/compose_v41_exl3_hybrid.py --role coordinator \
  --hub-dir "$HF_HOME/hub" --mia-source /path/to/mia/snapshot \
  --official-repo deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --official-rev 1bae0e1088993b9b82de08f59de5be5a34e42170 --engram-dir /path/to/engram
python3 python/tools/hf/compose_v41_exl3_hybrid.py --role spark \
  --hub-dir "$HF_HOME/hub" --mia-source /path/to/mia/snapshot
```

The composed `model.safetensors.index.json` partitions the inventory: every
official non-routed tensor and the two Engram tables in `model-dense-*` /
`model-00047/48-of-00048.safetensors`, and the routed experts'
`layers.L.ffn.experts.E.w{1,2,3}.{trellis,suh,svh,mul1}` in `mia-*` shards. The
coordinator snapshot holds real dense files plus sparse `mia-*` stubs (real
headers, `.mul1`/`.suh`/`.svh` payload, zeroed trellis) because it only plans
from those headers; every Spark opens the real Mia shards.

Serving layout: one RTX 5090 coordinator (attention, KV, dSpark, router, shared
experts) and two Sparks holding the routed experts as TP2 halves (about 92 GiB
resident each), package `exl3-v41-k23-mul1`, world 2 only. Whole-layer
onboarding on the 5090 is `RTX_EXPERT_LAYERS=auto` (the `-rtx` card below).
GPU-direct reply landing needs DMA-BUF support, which the RTX 5090 with the
open driver does not provide; `SPARK_INTAKE=pinned` is the working mode there
(`auto` caches one probe decision per process, from the first peer only).

### Mia-AiLab 1214 EXL3 v3 (2.9 bpw) on two Sparks

[`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
quantizes the routed experts at K3 (layers 0-17, 26-39) and a half-integer K2.5
(layers 18-25: 40 words per 256-weight tile, alternating 2- and 3-bit trellis steps).
The legacy workaround re-encoded those eight layers to K3 in the tile domain (no
Hessian: unpack the windows, decode with the mul1 codebook, quantize at K3, pack;
`suh`/`svh`/`mul1` are unchanged), adding 1.72% relative tile-domain error on those
layers and costing about 3 GiB per Spark (about 95 GiB each in total):

```bash
# in a CUDA container with exllamav3 1.7.4 built for the card (about 45 min on an RTX 5090)
python3 python/tools/hf/exl3_half_to_int_experts.py model-000{19..26}-of-00041.safetensors OUT/... --check
python3 python/tools/hf/exl3_patch_storage_map.py quantization_config.json OUT/quantization_config.json
```

Replace those shards and `quantization_config.json` in the Mia source directory on each
Spark, then run `compose_v41_exl3_hybrid.py` as above with
`--official-repo deepseek-ai/DeepSeek-V4.1-Flash-1214` (this re-encode workflow is
superseded by the native K2.5 path below). The composer prunes the module
map to the routed backbone experts, writes a `README.md` whose `base_model` names the
official 1214 repository and copies its `encoding/encoding.py`, so the served profile
resolves to the 1214 rules (`DropCompletedIsolated`). `VISION=spark` also needs the
official dense shards in each Spark snapshot. Measured on 1 RTX 5090 (400 W) + 2 Sparks
(`examples/configs/deepseek-v41-exl3-mia1214-2spark.config`, 1536-row chunks,
`GPU_MEMORY_CAP=31.25GiB`, 8.52M pool): C1 code / prose / json 124 / 61 / 122 tok/s,
C4 / C8 aggregate 123 / 145, 8K prefill 5,561 tok/s; the standard generated-row fidelity
against the pinned 1214 reference passes (KL 0.0374, top-1 93.8%).

Prefill chunk size on one 32 GB RTX 5090 + 2 Sparks (400 W, `GPU_MEMORY_CAP=30GiB`,
cold 8,192-token prompt in the release smoke): `PREFILL_BATCH_TOKENS` 768 / 1536
/ 2752 gave 4,311 / 5,565 / 6,852 tok/s (768 control repeated 4,300), with C1 /
C4 / C8 decode unchanged within noise (120-125 / 122-128 / 151-161). The cost is
KV pool: the planner admits 10.56M / 9.83M / 7.94M / 6.49M / 4.50M tokens at
768 / 1024 / 1536 / 2048 / 2752 rows. At the pinned `POOL_TOKENS=8519680` (eight
full 1M windows) the largest chunk that starts under `GPU_MEMORY_CAP=30GiB` is 1024
(4,948 tok/s, +15%); 1280 starts at 31GiB (5,004) and 1536 starts at 31.25GiB
(5,373 tok/s, +25%; needs the desktop session off the card, about 0.4 GiB). At 128K
/ 512K cold the 1536 chunk takes 32.2 s / 159 s against 39.8 s / 166 s at 1024:
its gain shrinks with context because the per-chunk wall time grows on the
coordinator while the Spark per-chunk busy time stays flat. Pick 2752 only if four
1M windows are enough.
The quick generated-row fidelity differed by chunk size only in the third digit
(1024: KL 0.0372, top-1 0.9563; 768: KL 0.0349, top-1 0.9575).

Decode kernel recipe (packaged default for the V4.1 Spark TP2 K2/K3 and K2.5/K3
`tp2-width1152` cells, bit-identical): the package bakes
`decode_schedule=l2=2,pf1=0,pf2=0,pdl=1` on the default m1/m16/m80 exports and
`blocks_per_sm=2` on m1/m80 (`python/tools/aot/package_exl3_aot.py`,
`SPARK_DECODE_CELLS`/`default_decode_schedule`; `verify()` enforces it), so a
plain `./wip.sh` build reproduces the measured recipe; no build-time env flags
are needed. `CUTEAFD_EXL3_DECODE_SCHEDULE` / `CUTEAFD_EXL3_DECODE_OCCUPANCY`
remain optional operator overrides (clear the native cache if changed). On a
GB10 replay the exports return identical digests at 0.85x (1 row) to 0.91-0.94x
(8-80 rows) kernel time. Measured on the
RTX 5090 + 2 Sparks (Mia `tools/bench.py`, random prompts, 512 tokens, two
candidate runs against three earlier controls of the same code): aggregate decode
174-181 / 229-242 / 324-331 tok/s at 8 / 16 / 32 streams against 159-163 /
215-222 / 293-300. The generated-row `verdict()` is unchanged to the digit
(top-1 0.95588, KL 0.019808). Other measured results on this layout: aggregate
407 tok/s at 64 streams (`CONCURRENCY=64`); decode speed is flat from 1K to 97K
context; fixed `DRAFT_LENGTH` 3/4, `DECODE_LANES=1`, `PREFILL_BATCH_TOKENS=4096`
with 2 waves and `CUTEAFD_DIAG_V41_LANE_PHASE=alternate` were all slower or
neutral.

Starting configs (WIP qualification; replace the Spark hosts and lanes):
[2 Sparks, all experts remote](../../examples/configs/deepseek-v41-exl3-mia-2spark.config) ·
[2 Sparks + RTX layer onboarding](../../examples/configs/deepseek-v41-exl3-mia-2spark-rtx.config).

### Native K2.5 path (tiers [25,3])

Tier 25 is the EXL3 K2.5 code (MUL1 codebook only; 20 uint32 / 80-byte tile,
16-byte aligned). A checkpoint with the eight K2.5 layers and thirty-two K3
layers resolves to checkpoint-wide tiers `[25, 3]` and builds the package
`exl3-v41-k2h3-mul1` (K25 renders as `2h` in the package tag). Configure it with
`CUTEAFD_EXPERT_FAMILIES=v41:exl3-k2h3-mul1` or let the WIP scope derive the
tag from the routed trellis headers (40 uint16 -> 25 only beside a `.mul1`
marker). Compose the hybrid with `compose_v41_exl3_hybrid.py --keep-half-int`
on the unconverted Mia source; the composer keeps the half-integer shards and
declares `bits_per_weight: 25` for their storage-map entries (the loader also
accepts the original snapshot's exact `2.5`). Users no longer need the K3
re-encode or `exl3_patch_storage_map.py` for 1214: the native path avoids the
re-encode's tile-domain error and saves about 3 GiB per Spark, and the
installed package name for 1214 changes from `exl3-v41-k23-mul1` to
`exl3-v41-k2h3-mul1`. Launch keys are unchanged.

Measured (RTX 5090 at 400 W + 2 Sparks TP2, DeepSeek V4.1 Flash 1214 Mia
EXL3 2.92 bpw, T=0, thinking off): GPU unit tests pass on SM120 and SM121
(3/3) and 9/9 mutations are caught. The standard-v2 fidelity panel gives
KL 0.015839 and top1 0.95437 (prefill KL 0.017356), against the K3
re-encode control's KL 0.01845 / top1 0.9521; GSM8K is 97.75% (391/400)
vs 97.25%. An interleaved same-day A/B (control C1 59.6/61.9, C4
122.6/125.5, C8 168.9/167.5; native K2.5 C1 62.0/62.0, C4 122.4/124.2,
C8 162.4/170.2) shows decode parity within noise, with the same-day
control ~5% below the previous session (day-to-day drift). SASS shows
~3.9% fewer instructions in the K25 loop; decode is latency/occupancy-
bound rather than bandwidth-bound, and the decode-schedule recipe and
candidate kernel patches remain under measurement.

## Engineering summary

- Attention: compressed MLA with a per-layer compression ratio schedule and
  CED (compressed encoder/decoder) KV sharing across index source layers
  `[2, 8, 14, 20]`.
- Engram memory-mapped embedding tables gate layers 1 and 14, read through
  the shared `MappedTable` path (page cache, bounded prefetch, pinned
  upload ring).
- Routed experts run on 2, 3, 4 or 6 Spark ranks over `expertd-native`
  (MXFP4, EXL3 K2–K4, or ModelOpt NVFP4); mHC hyper-connections mix the
  coordinator residual stream.
- Speculator: three-stage dSpark drafter (`markov_head`, `confidence_head`,
  `main_proj`) with the full native seven-position block. The shared `history`
  policy chooses verified lengths from per-position acceptance history; the
  calibrated head only skips an explore below 0.3. The opt-in
  `DRAFT_VERIFY_PRICING=on` path (default off) replaces that fixed cut and
  explore row for scored heads with confidence-head verify-row pricing:
  expected accepted tokens against a batch-dependent row cost `V(R)` plus an
  online learned non-row base, tuned by `DRAFT_ROW_MS`, `DRAFT_ROW_SHARE` and
  `DRAFT_CONF_GATE`. `DRAFT_UNION_PRICING=on` selects the causal fixed +
  expert-union marginal price (`DRAFT_ROW_FIXED_MS`, anchored to
  `DRAFT_ROW_MS`) and prices copy rows jointly from reaching survival.
  Unscored heads and non-`history` controls keep the ordinary policy.
- KV format: compressed MLA latent in FP8 32x32 blocks. Prefix cache: the
  shared engine cache (`ReuseRule::V41`: exact ancestors, official bounded
  replay for partial divergence, ranked by rows left to compute; see `PREFIX_PARTIAL`); shared
  FP4 source pages, a mark holding the window rings, odd compressor carry,
  Engram lookback and dSpark rings, snapshots at prompt end and turn end,
  shared `--prefix-cache-*`/`--host-cache-*` flags and pinned-host tier.
- RTX/Spark layouts: the v2 native MXFP4 minimum is 1 RTX + 3 Sparks;
  the v2 NVFP4 cards use 4 Sparks. Current MXFP4 and NVFP4 support TP3 as a
  fit-minimum option (see the TP3 decision in `PLAN.md`). The current MXFP4
  maximum is 2 RTX + 6 Sparks; 2 RTX + 4 Sparks is a reference layout.
  V4.1 keeps the coordinator layer-range split by default — the
  measured head-split hop cost on this fabric does not clear the bar its
  attention weights would need to win (see `PLAN.md` Phase 6).
- Vocabulary head: unset/`V41_FP8_HEAD=auto` selects `packed`, an exact
  12-bit copy of the BF16 target weights; dSpark reads its approximate coarse
  plane. Single RTX, vocabulary-row-split dual RTX and required push loading
  are supported. The transient BF16 source is retired before graphs; one
  target arena per GPU retains the packed planes. Compared with `all`, the
  retained head costs another 300.214 MiB total, or 150.107 MiB per dual-RTX
  GPU. Explicit `all` uses one shared E4M3 copy for target and dSpark (FP32
  scales per row and 128-wide K block); `off` keeps BF16; `draft` retains BF16
  plus E4M3 and remains mounted-load only ([#1572](https://github.com/tpurtell/cuteafd/issues/1572)).
  Earlier releases used `all`, not BF16, as their default. Ordinary memory
  admission decides fit; the packed qualification covers RTX PRO 6000 MXFP4
  min/max, not 5090/32 GB, NVFP4 or StridedPLE performance. Packed does not
  bypass independent expert/projection or StridedPLE+NVFP4 restrictions.
- Decode lanes: unset `DECODE_LANES` resolves by coordinator RTX count at
  `DECODE_ROWS=64` — **1 lane on 1× RTX** (wins C4–C16 and 32K C8 with +20.4%
  KV pool in [#2460](https://github.com/tpurtell/cuteafd/issues/2460#issuecomment-7165698474))
  and **2 lanes on 2× RTX** (keeps the C16 win and 2.28× larger KV pool).
  Explicit `DECODE_LANES=1|2` overrides either layout; `CONCURRENCY=1` always
  resolves to one lane. With two resolved lanes the lanes already run independent
  passes, streams and Spark owner streams; the opt-in `V41_LANE_STAGGER=on`
  selector adds a staging-aware exchange gate and per-decode-call layout choice
  (single, merged fallback, anti-phase stagger or lockstep) for one coordinator
  RTX with remote Spark decode links and no TP2 decode layer. Default off
  pending A/B; ordering-only and old Spark-worker compatible; expected small
  single-digit to low-double-digit percent at C2-C8, not 1.5x.
- Bundled vision tower (MoonViT-style) when the checkpoint carries
  `vision_config`. `VISION=auto` admits it whenever the KV pool still meets
  `KV_MIN_TOKENS`.

## Settings

| Setting | Default | Scope |
| --- | --- | --- |
 | `DECODE_LANES` | `1` on 1× RTX; `2` on 2× RTX (`1` at `CONCURRENCY=1`) | Independent decode lanes at `DECODE_ROWS=64`. Explicit `1` or `2` overrides the layout default; plan, admission and lane-scaled graph reserve follow the resolved count ([#2460](https://github.com/tpurtell/cuteafd/issues/2460#issuecomment-7165698474)). |
 | `V41_LANE_STAGGER` | `off` | Opt-in two-lane layout selector and staging-aware anti-phase exchange gate for one coordinator RTX, `DECODE_LANES=2`, remote Spark decode links and no TP2 decode layer. Lossless ordering-only; unmeasured; mutually exclusive with `CUTEAFD_DIAG_V41_LANE_PHASE=alternate` and `CUTEAFD_DIAG_V41_LANE_MERGE=on`; `V41_LANE_STAGGER_MIN_ACTIVE` defaults to `4`. See [options](../options.md#optional-performance-levers). |
| `TP2_DSPARK_EXPERTS` | `on` with two RTX GPUs and dSpark; otherwise `off` | Splits dSpark routed experts across the RTX pair. `off` keeps them on the draft GPU. Explicit `on` requires V4.1, two RTX GPUs and dSpark. |
| `EXPERT_TOPP` | `0.85` (Mia's recipe) | Row-local routed-expert top-p pruning on decode/verify waves: ranks each row's six routed weights by fraction, keeps min-k 3 or every slot whose predecessor fraction sum is below `p`, renormalises kept weights to the routed scaling factor and masks the rest. **Lossy and on by default**: `EXPERT_TOPP=off` (or `1.0`) restores exact routing. Prefill rows and local RTX layers stay exact; a verify row prunes exactly as it would decoded alone, so speculative verification stays lossless relative to the same pruned decode. |
| `PREDICTION`, `PREDICTION_MAX` | `on`, `65536` | OpenAI `prediction` (Predicted Outputs) copy-drafting: content parts are tokenized without BOS, joined with a sentinel and capped at `PREDICTION_MAX` tokens (0–262144), then seeded into the draft policy suffix index behind a sentinel before the prompt; tokens never enter the prompt/KV/penalties. Matching uses `n = 3` suffix n-grams and minimum match 4 with per-request decayed acceptance pricing, 8 → 15 adaptive offers, probe/backoff and dSpark fallback; copy-first skips the dSpark draft pass when every lane member has a priced hit. Strictly lossless for greedy (bitwise identical) and sample-and-match for sampled requests; usage reports `accepted_prediction_tokens` / `rejected_prediction_tokens`. `PREDICTION=off` ignores the request field. |
| `JUMP_FORWARD`, `FORCED_RUN_MAX` | `on`, `16` | Grammar-forced jump-forward draft rows for constrained decoding: when the request grammar's allowed mask has exactly one non-stop token, a private matcher fork walks up to `FORCED_RUN_MAX` (1–64; default 16, further capped by remaining output and decode/verify row budgets) forced tokens and places them as leading verify rows after the anchor. Forced rows are never rejected by draft pricing, consume row budget before prediction/history rows, and are charged their real rows in the policy cost model; the authoritative matcher advances only through emitted-token commits so rollback is exact. When every lane member has a forced run the dSpark draft pass is skipped (v1 appends no dSpark rows after a forced run). Stopping/EOS tokens are never forced; greedy output is bitwise identical and sampled verification stays sample-and-match. `/v1/stats` reports `forced_rows`, `forced_runs`, and `rounds_skipping_draft`. |

**`EXPERT_TOPP` is lossy and enabled by default for DeepSeek V4.1 serving**
(`EXPERT_TOPP=0.85`, matching Mia's TensorFold recipe: min-k 3, `min_w=0`, renormalised to the routed scale, no anchor rows — patch 0054's anchor-row protection is her separate default-off `TF_DSV41_DS_EXPERT_TOPP` DSpark knob, not backbone `EXPERT_TOPP`). On the 1214 EXL3 hybrid (RTX 5090 + 2 Sparks, EXL3 2.92 bpw), p=0.85 measured with the predecessor min-k-1 kernel delivered C1/C4/C8 72.1/155.2/205.6 tok/s against 62.5/135.3/171.7 exact, with generated-row fidelity KL 0.0200 vs 0.01845 and top-1 95.08% vs 95.21% (0.9508 vs 0.9521), and GSM8K 400 greedy C8 98.25% vs 97.25%. Set `EXPERT_TOPP=off` (or `1.0`) in the launch config to restore exact routing; the default min-k-3 rule keeps at least as many experts as the measured variant, so re-qualify fidelity before adopting a different `p`.

## Known limits

- `EXPERT_TOPP=0.85` is the lossy default (see Settings); use `EXPERT_TOPP=off` or `1.0` for exact routing. Measured fidelity above was collected with the predecessor min-k-1 kernel; Mia's min-k-3 semantics are now the kernel behavior and need a fresh generated-row panel.
- Opt-in `L2_PREFETCH=auto`: Hugh Madden measured +2.4% C1 on a 5090; no clear gain on the RTX PRO 6000. The default remains off.
- Opt-in `ENGRAM_WARM=on` (`serve-native --engram-warm`) reads both Engram tables (about 203 GB for the official checkpoint) once into the page cache on a background thread after readiness, for hosts with RAM for the tables whose checkpoint store has slow random reads. It costs host page cache equal to the table bytes (reclaimable; skipped when available memory is below the tables plus 16 GiB) and background read bandwidth after readiness. The default remains off.
- `MAPPED_SCALE_PRELOAD_GIB=N` (`--mapped-scale-preload-gib N`, default 0) preloads the Engram scales (about 6 GiB) when they fit N, and every Engram table, rows and scales (about 189 GiB for the official checkpoint), when all of them fit N and available host memory. The tables then load into host memory before readiness (8 readers, releasing the page cache behind them) and no row is read from storage again; the plan charges them to the host ledger.

<!-- release-v2-limits -->
- **V4.1 NVFP4 (`nvidia/DeepSeek-V4.1-Flash-NVFP4`): current calibrated W4A4.** Per-expert FC1 calibration replaced the old layer-maximum scale in `268e2ebd`; native W4A4 runs at every row count. [The fidelity policy (#230)](https://github.com/tpurtell/cuteafd/pull/230) treats absolute BF16-root KL/top-1 as informational for this calibrated checkpoint, not a pass/fail bar. The 2026-10-15 cards at `bac064ac` report KL 0.06235 / top-1 93.79% (one RTX + four Sparks) and KL 0.06551 / top-1 93.60% (two RTX + four Sparks); both pass exact cache and lossless speculation. See the [minimum report](../../benchmarks/deepseek_v41/2026-10-15-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min/report.svg) and [maximum report](../../benchmarks/deepseek_v41/2026-10-15-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max/report.svg). This is not a claim of BF16 parity or batch invariance.
- **Historical v2 NVFP4 FAIL:** confident top-1 was 96.7% / 97.1% / 96.5% (one RTX / two RTX / simulated 5090) against the then-required 98%; KL was 0.054-0.057. Those images used layer-maximum FC1 scales, unlike today's per-expert calibration. Their original FAIL cards and v2 recommendation remain historical findings, not a current arithmetic description or a new measurement.
- **Fidelity gate:** historical v2 cards applied the shared floor (KL ≤ 0.06, top-1 ≥ 90%, the reference's own floor) and default tripwires (confident top-1 ≥ 98%, top-3 ≥ 99%). Current calibrated NVFP4 cards report these absolute reference metrics as informational under #230; exact cache and lossless speculation still gate. Other V4.1 formats retain their fidelity gates. PLAN's calibrated V4.1 expectation (top-1 ≥ 94%, KL ≤ 0.04) is a quality target, not a replacement gate.
- **Historical v2 32 GB coordinator admission:** an earlier build's `v41-flash-sim5090` startup failure (a reconnecting expert session requested 419,495,936 B of Spark rings against a 302,120,960 B budget) is fixed: replaced endpoints release their rings before admission, and V4.1 ring admission is exact per Spark (1,024,851,968 B PRO MXFP4, 1,349,910,528 B PRO NVFP4, 302,120,960 B / 337,575,936 B at 31.8 GiB with 1,024 prefill rows). The v2 simulated-5090 card passes.
- Cold-prefill non-bit-reproducibility and prefill/decode stalls remain open; prefix snapshot restore exactness does not establish batch-invariant cold prefill.
- A historical small-card host-heap abort was not reproduced or root-caused. The hunt is closed for v2 unless it recurs; MALLOC_CHECK_=3 serving soaks remain required and no memory-safety qualification is claimed. The fixed graph bank addresses graph residency, not the heap cause.
- **TP3 fit-minimum support:** current MXFP4 and NVFP4 runtimes accept TP3; the former native-only TP3 launcher restriction is gone. `PLAN.md` records matched MXFP4 measurements and independent NVFP4 correctness qualification against release TP4. TP3 is not a speed default; TP4 remains default. The historical v2 NVFP4 reference cards use four Sparks and retain their original fidelity findings.

- The FP8 vocabulary head regressed short "hello" replies in its earlier
  comparison. The release C1 recheck covers the two-RTX code workload;
  it does not close the separate short-reply limitation.
- Prompt and turn-end prefix restores are byte-exact against their own
  snapshots. Cold prefill can differ because Spark FP32 atomic expert
  reductions are arrival-ordered at 256+ rows; batch-invariant prefill and
  verify remain deferred.
- Large index-selection and attention-query graph entries can be evicted
  between encoder and replay shapes, so warmed requests can recapture graphs.
- Remote expert layers run on the shared Spark exchange (#717): the router's
  routes and input rows stage from the device, the link's worker builds and
  posts the request, and the reduce waits on the device for the reply.
- NVFP4 uses W4A4 for prefill, decode and speculative verification, with
  per-expert checkpoint `input_scale` calibration for FC1 and FC2. The old
  FC1 layer-maximum substitution is gone; BF16 wire rows preserve the
  expert-specific activation quantization. Smaller wire rows and small-row
  kernel occupancy remain optimization work, not missing calibration support.
- One-RTX startup still waits on slow Spark layer reads after the
  coordinator-first placement handoff; further load-speed work is open.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| dev | 2026-11-08 | Default exact packed target/coarse dSpark vocabulary head; push delivery and TP2 load admission. Same-seal `3515fd45ee` warmed matched code decode, 192 tokens, one launch/arm: min C1/C16 `all` 120.02/464.44 to packed 120.06/462.27 tok/s; max 202.06/916.36 to 202.20/883.98. KL min 0.014390 to 0.014034 (BF16 0.014034), max 0.014316 to 0.013902; no KV pool loss or timed throttling. Max C16 acceptance improves 79.53% to 80.93%, mean accepted draft length 2.825 to 2.830; its 3.53% speed loss is per-step cost, attribution tracked in #1573. | [Qualification and measurements #1571](https://github.com/tpurtell/cuteafd/pull/1571); no release-table refresh. |
| v2 | 2026-10-09 | Spark-rank-0 vision with independent image admission; historical 2M PRO/1M small-card KV defaults (now a uniform 2M target with leftover-memory pool growth); measured startup/graph admission, host embedding and bounded small-card graphs; unified SM120 launch sizing; Spark ring release before endpoint replacement and exact V4.1 ring admission (32 GB coordinator starts); NVFP4 scored against the official reference: FAIL, not recommended. | <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-1rtx-3spark-v41-flash-rc3-sim5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-1rtx-3spark-v41-flash-rc3-sim5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-1rtx-3spark-v41-flash-min-rc3/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-1rtx-3spark-v41-flash-min-rc3/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-2rtx-4spark-v41-flash-max-rc3/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-2rtx-4spark-v41-flash-max-rc3/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-rc3-sim5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-rc3-sim5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min-rc3/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min-rc3/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max-rc3/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max-rc3/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (2× RTX)"></a> |
| v8 | 2026-12-05 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-12-05-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-05-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-04-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-04-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-11-28-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-28-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-28-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-28-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v6 | 2026-11-19 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v5 | 2026-11-10 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v4.1 | 2026-10-31 | Engram look-ahead into a bounded row cache with copy-first reads (#916), shared table look-ahead, one-L3 reader pin (#917): 8K prefill 10.3k → 11.2k (max), 7.0k → 8.2k (min). | <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v4 | 2026-10-30 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v3 | 2026-10-18 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-rtx5090-v41-flash-5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-rtx5090-v41-flash-5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-2rtx-4spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-2rtx-4spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> |
| v1 | 2026-10-04 | Coordinator-first loading and smaller one-RTX workspaces; opt-in device exchange and default shared single-copy FP8 head; exact turn-end restore check; matched dual-RTX C1 requalification. | <a href="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-1rtx-4spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-1rtx-4spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (min)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-05-smoke-deepseek-v4-1-flash-2rtx-4spark-rc2/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-05-smoke-deepseek-v4-1-flash-2rtx-4spark-rc2/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (max)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (min)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (max)"></a> |
| v0 | 2026-10-02 | First release | <a href="../../benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-1rtx-4spark/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-1rtx-4spark/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (min)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-2rtx-4spark/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-2rtx-4spark/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (max)"></a> |

## Additional benchmarks

| Engine version | Date | Profile | Hardware | Report |
| --- | --- | --- | --- | --- |

_No additional benchmark reports yet._
