//! V4.1 hot-expert pack: offline-selected experts resident on the coordinator.
//!
//! The offline tool (`python/tools/hf/v41_hot_experts.py`) writes one JSON index
//! plus one safetensors file per selected backbone layer. This module validates
//! that pack, prices it for the planner, and builds the compact per-layer
//! `V41Exl3Residency` the coordinator's RTX EXL3 kernel loads. The same pack
//! gives the Sparks their complement expert map (`hot -> -1`), so the unchanged
//! route ids are skipped by the Spark route pack without reading those weights.
use crate::{SafetensorsTensorMetadata, V41Exl3Layer, V41Exl3Load, V41Exl3Manifest,
    V41Exl3ProjectionKind, V41Exl3Residency, V41Exl3ResidentBuffer};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::LazyLock,
};

pub const HOT_EXPERTS_SCHEMA: &str = "cuteafd.v41-hot-experts.v1";
/// `HOT_EXPERTS=<pack directory>`; unset or empty means off.
pub const HOT_EXPERTS_KEY: &str = "HOT_EXPERTS";

#[derive(Debug, Deserialize)]
struct RawPack {
    schema: String,
    hidden: usize,
    intermediate: usize,
    experts: usize,
    topk: usize,
    layers: usize,
    decoder_tiers: Vec<usize>,
    #[serde(default)]
    selection: serde_json::Value,
    #[serde(default)]
    totals: serde_json::Value,
    layers_selected: Vec<RawLayer>,
}

#[derive(Debug, Deserialize)]
struct RawLayer {
    layer: usize,
    experts: Vec<usize>,
    #[serde(default)]
    bits: BTreeMap<String, usize>,
    #[serde(default)]
    file: String,
    #[serde(default)]
    codebook_marker_value: Option<i32>,
}

/// One selected expert's projection metadata, from the installed checkpoint
/// manifest (not from the pack, which only carries bytes).
#[derive(Debug, Clone)]
pub struct HotProjection {
    pub name: String,
    pub kind: V41Exl3ProjectionKind,
    pub bits: usize,
    pub input_features: usize,
    pub output_features: usize,
}

#[derive(Debug, Clone)]
pub struct HotLayer {
    pub layer: usize,
    /// Global routed-expert ids, sorted ascending and unique.
    pub experts: Vec<usize>,
    pub file: PathBuf,
    /// Artifact name -> physical header for the tensors in `file`.
    pub tensors: BTreeMap<String, SafetensorsTensorMetadata>,
    pub projection_bits: [usize; 3],
}

impl HotLayer {
    /// Local slot of a global expert id.
    pub fn slot(&self, expert: usize) -> Option<usize> {
        self.experts.binary_search(&expert).ok()
    }

    /// Device bytes of this layer's compact package, from its residency plan.
    pub fn arena_bytes(&self, manifest: &V41Exl3Manifest) -> Result<usize> {
        Ok(self.residency(manifest)?.device_arena_layout()?.1)
    }

    /// The compact per-layer residency: same global descriptor/map width the
    /// AOT package was compiled with, but payloads and rotations only for the
    /// resident experts.
    pub fn residency(&self, manifest: &V41Exl3Manifest) -> Result<V41Exl3Residency> {
        ensure!(self.experts.len() > 0, "hot layer {} has no experts", self.layer);
        ensure!(self.experts.windows(2).all(|w| w[0] < w[1]),
            "hot layer {} expert ids are not sorted/unique", self.layer);
        let shape = manifest.experts;
        ensure!(self.layer < shape.layers, "hot layer {} exceeds the routed layers", self.layer);
        let experts_total = shape.experts;
        ensure!(experts_total > 0 && experts_total <= 1024, "invalid routed-expert count {experts_total}");
        let tiers = manifest.decoder_tiers.clone();
        ensure!(!tiers.is_empty() && tiers.len() <= 2, "unsupported EXL3 tier family {tiers:?}");
        let kinds = V41Exl3ProjectionKind::for_gated(shape.activation.is_gated());
        let partition = crate::V41Exl3Projection {
            name: String::new(),
            kind: V41Exl3ProjectionKind::Gate,
            codebook: manifest.codebook,
            bits: tiers[0],
            input_features: shape.hidden,
            output_features: shape.intermediate,
        }
        .intermediate_partition(1, 0)?;
        ensure!(partition.start == 0 && partition.end == shape.intermediate,
            "coordinator hot residency requires the full intermediate width");
        let width = shape.intermediate;
        let hidden = shape.hidden;
        let selected = self.experts.len();
        let mut projections = Vec::with_capacity(selected);
        for &expert in &self.experts {
            let mut row = Vec::with_capacity(kinds.len());
            for &kind in kinds {
                let name = manifest.naming.projection(false, self.layer, expert, kind)
                    .with_context(|| format!("missing EXL3 projection naming for {kind:?}"))?;
                let projection = manifest.projections.get(&name)
                    .with_context(|| format!("hot projection {name} is absent from the manifest"))?;
                ensure!(crate::is_tier(projection.bits), "EXL3 projection tier outside K2..K6 or K2.5");
                ensure!(projection.bits != crate::K25
                    || projection.codebook == crate::formats::exl3_storage::Exl3Codebook::Mul1,
                    "EXL3 K2.5 projection requires the MUL1 codebook");
                row.push(projection.clone());
            }
            projections.push(row);
        }
        let descriptor_bits = if experts_total <= 512 { 9 } else { 10 };
        let stride = experts_total.checked_mul(tiers.len()).context("EXL3 descriptor stride overflow")?;
        let mut counts = vec![[0usize; 3]; tiers.len()];
        let mut descriptor = vec![-1i32; 3 * stride];
        let mut locals = vec![[0usize; 3]; selected];
        for (local, row) in projections.iter().enumerate() {
            for projection in row {
                let slot = projection.kind.slot();
                let tier = tiers.iter().position(|&tier| tier == projection.bits)
                    .ok_or_else(|| anyhow::anyhow!("projection decoder absent from checkpoint family"))?;
                let local_in_tier = counts[tier][slot];
                ensure!(local_in_tier < (1 << descriptor_bits), "EXL3 descriptor local exceeds its width");
                locals[local][slot] = local_in_tier;
                descriptor[slot * stride + local] = ((tier << descriptor_bits) | local_in_tier) as i32;
                counts[tier][slot] += 1;
            }
        }
        let mut buffers = Vec::new();
        let mut add = |name: String, bytes: usize, initial_words: Vec<i32>| {
            let index = buffers.len();
            buffers.push(V41Exl3ResidentBuffer { name, bytes, initial_words });
            index
        };
        let mut payload_buffers = Vec::new();
        for (tier, bits) in tiers.iter().enumerate() {
            let one = hidden * width * crate::k2(*bits) / 16;
            let w13 = add(format!("tier{tier}_w13"),
                (counts[tier][0] + counts[tier][1]) * one, Vec::new());
            let w2 = add(format!("tier{tier}_w2"), counts[tier][2] * one, Vec::new());
            payload_buffers.push([w13, w2]);
        }
        let gate = shape.activation.is_gated()
            .then(|| add("gate_suh".into(), selected * hidden * 2, Vec::new()));
        let up = add("up_suh".into(), selected * hidden * 2, Vec::new());
        let down = add("down_svh".into(), selected * hidden * 2, Vec::new());
        // Per resident expert: one rotation row per projection kind.
        let intermediate = add("intermediate_rotations".into(),
            selected * kinds.len() * width * 2, Vec::new());
        add("descriptor_map".into(), descriptor.len() * 4, descriptor);
        let mut map = vec![-1i32; experts_total];
        for (local, &expert) in self.experts.iter().enumerate() {
            map[expert] = local as i32;
        }
        add("global_to_combined".into(), experts_total * 4, map);
        add("dummy_scales".into(), 4, vec![0]);
        add("unit_scales".into(), experts_total * 4, vec![0x3f80_0000; experts_total]);
        let mut loads = Vec::new();
        for (local, row) in projections.iter().enumerate() {
            for (slot_idx, projection) in row.iter().enumerate() {
                let slot = projection.kind.slot();
                let tier = tiers.iter().position(|&tier| tier == projection.bits)
                    .ok_or_else(|| anyhow::anyhow!("projection decoder absent from checkpoint family"))?;
                let one = hidden * width * crate::k2(projection.bits) / 16;
                let payload_slot = locals[local][slot]
                    + if slot == 1 { counts[tier][0] } else { 0 };
                loads.push(V41Exl3Load {
                    tensor: format!("{}.trellis", projection.name),
                    expert: Some(self.experts[local]),
                    bytes: one,
                    destinations: vec![(payload_buffers[tier][usize::from(slot == 2)], payload_slot * one)],
                });
                for suffix in ["suh", "svh"] {
                    let is_hidden = (slot < 2 && suffix == "suh") || (slot == 2 && suffix == "svh");
                    let (buffer, bytes) = if is_hidden {
                        let buffer = match projection.kind {
                            V41Exl3ProjectionKind::Gate => gate.context("gated model has gate_suh")?,
                            V41Exl3ProjectionKind::Up => up,
                            V41Exl3ProjectionKind::Down => down,
                        };
                        (buffer, hidden * 2)
                    } else {
                        (intermediate, width * 2)
                    };
                    let offset = if is_hidden {
                        local * bytes
                    } else {
                        (local * kinds.len() + slot_idx) * bytes
                    };
                    loads.push(V41Exl3Load {
                        tensor: format!("{}.{suffix}", projection.name),
                        expert: Some(self.experts[local]),
                        bytes,
                        destinations: vec![(buffer, offset)],
                    });
                }
            }
        }
        Ok(V41Exl3Residency {
            layer: V41Exl3Layer::Backbone(self.layer),
            world: 1,
            rank: 0,
            codebook: manifest.codebook,
            intermediate_start: 0,
            // The AOT package is compiled for the whole checkpoint; the subset
            // rides the same descriptor/map width and the kernel's expert map
            // bounds every payload read to the resident slots.
            experts: experts_total,
            intermediate: width,
            tiers,
            projection_counts: counts,
            unit_map: None,
            buffers,
            loads,
        })
    }

    /// Artifact bytes for one load tensor (offset and length in `file`).
    pub fn tensor_range(&self, name: &str) -> Result<(u64, u64)> {
        self.tensors.get(name).map(|tensor| (tensor.byte_offset, tensor.byte_length))
            .with_context(|| format!("hot layer {} file lacks {name}", self.layer))
    }

    /// Physical header of one tensor in this layer's pack file.
    pub fn tensor(&self, name: &str) -> Option<&SafetensorsTensorMetadata> {
        self.tensors.get(name)
    }

    /// Read one tensor's exact bytes from the pack file.
    pub fn read_tensor(&self, name: &str) -> Result<Vec<u8>> {
        let (offset, bytes) = self.tensor_range(name)?;
        let bytes = usize::try_from(bytes)?;
        let offset = u64::try_from(offset)?;
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(&self.file)
            .with_context(|| format!("opening hot pack {}", self.file.display()))?;
        file.seek(SeekFrom::Start(offset))?;
        let mut out = vec![0; bytes];
        file.read_exact(&mut out)?;
        Ok(out)
    }
}

/// A validated hot-expert pack.
#[derive(Debug)]
pub struct HotExpertSet {
    pub directory: PathBuf,
    pub hidden: usize,
    pub intermediate: usize,
    pub experts: usize,
    pub topk: usize,
    pub layers: usize,
    pub tiers: Vec<usize>,
    pub selection: serde_json::Value,
    pub totals: serde_json::Value,
    pub layers_selected: Vec<HotLayer>,
    /// `(layer, spark_bytes_saved_per_wave)` from the tool, when present.
    pub expected_spark_bytes_saved_per_wave: Option<f64>,
}

impl HotExpertSet {
    /// Read and structurally validate a pack; projection metadata is checked
    /// against the checkpoint by [`Self::validate`] / [`Self::layers_for`].
    pub fn read(directory: &Path) -> Result<Self> {
        let path = directory.join("hot-experts.json");
        let raw: RawPack = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))?)?;
        ensure!(raw.schema == HOT_EXPERTS_SCHEMA,
            "hot pack schema {} is not {HOT_EXPERTS_SCHEMA}", raw.schema);
        ensure!(raw.hidden > 0 && raw.intermediate > 0 && raw.experts > 0
            && raw.layers > 0 && raw.topk > 0, "hot pack has zero geometry");
        ensure!(raw.decoder_tiers.len() == 2
            && raw.decoder_tiers.iter().all(|&bits| crate::is_tier(bits))
            && crate::k2(raw.decoder_tiers[0]) < crate::k2(raw.decoder_tiers[1])
            && (raw.decoder_tiers == [crate::K25, 3]
                || (matches!(raw.decoder_tiers[0], 2..=5)
                    && raw.decoder_tiers[1] == raw.decoder_tiers[0] + 1)),
            "hot pack decoder tiers {:?} are not one adjacent pair", raw.decoder_tiers);
        let mut seen = BTreeSet::new();
        let mut layers_selected = Vec::with_capacity(raw.layers_selected.len());
        for entry in raw.layers_selected {
            ensure!(entry.layer < raw.layers, "hot pack layer {} out of range", entry.layer);
            ensure!(seen.insert(entry.layer), "hot pack repeats layer {}", entry.layer);
            ensure!(!entry.experts.is_empty(), "hot pack layer {} has no experts", entry.layer);
            ensure!(entry.experts.windows(2).all(|w| w[0] < w[1])
                && entry.experts.iter().all(|&e| e < raw.experts),
                "hot pack layer {} experts are not sorted in range", entry.layer);
            ensure!(!entry.file.is_empty(), "hot pack layer {} has no file", entry.layer);
            let file = directory.join(&entry.file);
            let headers = crate::read_safetensors_metadata(&file)
                .with_context(|| format!("reading hot pack shard {}", file.display()))?;
            let mut tensors = BTreeMap::new();
            for tensor in headers {
                tensors.insert(tensor.name.clone(), tensor);
            }
            let mut projection_bits = [0usize; 3];
            for &expert in &entry.experts {
                for stem in ["w1", "w3", "w2"] {
                    let name = format!("layers.{}.ffn.experts.{expert}.{stem}.trellis", entry.layer);
                    let tensor = tensors.get(&name)
                        .with_context(|| format!("hot pack layer {} lacks {name}", entry.layer))?;
                    ensure!(tensor.byte_length >= 32 && tensor.byte_offset % 2 == 0,
                        "hot pack tensor {name} is malformed");
                }
            }
            if let Some(bits) = entry.bits.get("gate") {
                projection_bits[0] = *bits;
            }
            if let Some(bits) = entry.bits.get("up") {
                projection_bits[1] = *bits;
            }
            if let Some(bits) = entry.bits.get("down") {
                projection_bits[2] = *bits;
            }
            layers_selected.push(HotLayer {
                layer: entry.layer,
                experts: entry.experts,
                file,
                tensors,
                projection_bits,
            });
        }
        layers_selected.sort_by_key(|layer| layer.layer);
        let saved = raw.totals.get("estimated_spark_bytes_saved_per_wave")
            .and_then(serde_json::Value::as_f64);
        Ok(Self {
            directory: directory.to_owned(),
            hidden: raw.hidden,
            intermediate: raw.intermediate,
            experts: raw.experts,
            topk: raw.topk,
            layers: raw.layers,
            tiers: raw.decoder_tiers,
            selection: raw.selection,
            totals: raw.totals,
            layers_selected,
            expected_spark_bytes_saved_per_wave: saved,
        })
    }

    /// Check the pack against the installed checkpoint manifest and validate
    /// every selected tensor's header against its projection contract.
    pub fn validate(&self, manifest: &V41Exl3Manifest) -> Result<()> {
        let shape = manifest.experts;
        ensure!((shape.hidden, shape.intermediate, shape.experts, shape.topk as usize)
            == (self.hidden, self.intermediate, self.experts, self.topk),
            "hot pack geometry {}x{}x{}x{} differs from the checkpoint {}x{}x{}x{}",
            self.hidden, self.intermediate, self.experts, self.topk,
            shape.hidden, shape.intermediate, shape.experts, shape.topk);
        ensure!(self.layers <= shape.layers, "hot pack has more layers than the checkpoint");
        ensure!(self.tiers == manifest.decoder_tiers,
            "hot pack tiers {:?} differ from the checkpoint family {:?}", self.tiers, manifest.decoder_tiers);
        for layer in &self.layers_selected {
            let kinds = V41Exl3ProjectionKind::for_gated(shape.activation.is_gated());
            for &expert in &layer.experts {
                for &kind in kinds {
                    let name = manifest.naming.projection(false, layer.layer, expert, kind)
                        .with_context(|| format!("missing EXL3 naming for layer {} expert {expert}", layer.layer))?;
                    let projection = manifest.projections.get(&name)
                        .with_context(|| format!("hot tensor {name} is absent from the checkpoint"))?;
                    for suffix in ["trellis", "suh", "svh", manifest.codebook.marker()] {
                        let tensor_name = format!("{name}.{suffix}");
                        layer.tensor(&tensor_name)
                            .with_context(|| format!("hot pack layer {} lacks {tensor_name}", layer.layer))?;
                    }
                }
            }
            for &expert in &layer.experts {
                for &kind in kinds {
                    let name = manifest.naming.projection(false, layer.layer, expert, kind)
                        .context("hot projection naming")?;
                    let projection = &manifest.projections[&name];
                    let trellis = format!("{name}.trellis");
                    let (_, bytes) = layer.tensor_range(&trellis)?;
                    ensure!(bytes == projection.trellis_bytes() as u64,
                        "hot tensor {trellis} has {bytes} bytes, expected {}", projection.trellis_bytes());
                }
            }
            if let Some(value) = layer.tensors.keys().find_map(|name| name.strip_suffix(".mul1")) {
                let marker = layer.read_tensor(&format!("{value}.mul1"))?;
                ensure!(marker.len() == 4, "hot pack multiplier marker has {} bytes", marker.len());
                ensure!(u32::from_le_bytes([marker[0], marker[1], marker[2], marker[3]])
                    == manifest.codebook.multiplier(),
                    "hot pack {value}.mul1 multiplier differs from the checkpoint codebook");
            }
        }
        Ok(())
    }

    /// Layers present in the pack, in ascending order.
    pub fn resident_layers(&self) -> impl Iterator<Item = &HotLayer> {
        self.layers_selected.iter()
    }

    pub fn layer(&self, layer: usize) -> Option<&HotLayer> {
        self.layers_selected.binary_search_by_key(&layer, |l| l.layer).ok()
            .map(|index| &self.layers_selected[index])
    }

    /// Device bytes of one layer's compact arena.
    pub fn layer_arena_bytes(&self, layer: usize, manifest: &V41Exl3Manifest) -> Result<usize> {
        self.layer(layer).context("hot layer is absent")?.arena_bytes(manifest)
    }

    /// Total compact-arena bytes for every selected layer.
    pub fn arena_bytes(&self, manifest: &V41Exl3Manifest) -> Result<usize> {
        self.layers_selected.iter().try_fold(0usize, |total, layer| {
            total.checked_add(layer.arena_bytes(manifest)?).context("hot pack arena overflow")
        })
    }

    /// Exact planner owner bytes: compact arenas plus each lane's EXL3
    /// workspace (the caller supplies it from the installed package) and the
    /// pinned load staging (one tensor per lane-transfer bank).
    pub fn owner_bytes(&self, manifest: &V41Exl3Manifest, lane_workspace: usize, lanes: usize)
        -> Result<u64> {
        let arena = self.arena_bytes(manifest)? as u64;
        let workspace = (lane_workspace as u64).checked_mul(lanes as u64)
            .context("hot cache workspace overflow")?;
        arena.checked_add(workspace).context("hot cache owner bytes overflow")
    }

    /// Planner owner bytes: exact compact arenas plus each decode lane's EXL3
    /// workspace and mask/partial buffers. The workspace term is a documented
    /// upper bound (64 MiB per lane plus `decode_rows * hidden * 8`); the loader
    /// re-checks the exact workspace against this charge at startup.
    pub fn planner_bytes(&self, manifest: &V41Exl3Manifest, lanes: usize, decode_rows: u32)
        -> Result<u64> {
        ensure!(lanes > 0, "hot cache needs at least one decode lane");
        let arena = self.arena_bytes(manifest)? as u64;
        let lane = u64::from(decode_rows)
            .checked_mul(self.hidden as u64 * 8)
            .and_then(|bytes| bytes.checked_add(64 << 20))
            .context("hot cache lane workspace estimate overflow")?;
        let lanes = (lanes as u64).checked_mul(lane).context("hot cache lane count overflow")?;
        arena.checked_add(lanes)
            .and_then(|bytes| bytes.checked_add(self.staging_bytes()))
            .context("hot cache planner bytes overflow")
    }

    /// Largest tensor payload; the loader holds one per read lane and bank.
    pub fn staging_bytes(&self) -> u64 {
        self.layers_selected.iter().flat_map(|layer| layer.tensors.values())
            .map(|tensor| tensor.byte_length).max().unwrap_or(0)
    }
}

impl HotLayer {
    /// Projection metadata of one selected expert, in gate/up/down order.
    pub fn projections(&self, manifest: &V41Exl3Manifest, expert: usize) -> Result<Vec<HotProjection>> {
        let kinds = V41Exl3ProjectionKind::for_gated(manifest.experts.activation.is_gated());
        let mut out = Vec::with_capacity(kinds.len());
        for &kind in kinds {
            let name = manifest.naming.projection(false, self.layer, expert, kind)
                .context("hot projection naming")?;
            let projection = manifest.projections.get(&name)
                .with_context(|| format!("hot projection {name} is absent"))?;
            out.push(HotProjection {
                name,
                kind,
                bits: projection.bits,
                input_features: projection.input_features,
                output_features: projection.output_features,
            });
        }
        Ok(out)
    }
}

/// Parsed pack when `HOT_EXPERTS` names one; `None` means hot cache is off.
/// A bad pack is one cached error, not a panic: admission fails closed with
/// the path and reason.
pub fn configured() -> Result<Option<&'static HotExpertSet>> {
    static CONFIGURED: LazyLock<Option<std::result::Result<HotExpertSet, String>>> = LazyLock::new(|| {
        std::env::var_os(HOT_EXPERTS_KEY).filter(|value| !value.is_empty()).map(|path| {
            let directory = PathBuf::from(path);
            HotExpertSet::read(&directory).map_err(|error|
                format!("{HOT_EXPERTS_KEY}={} is invalid: {error:#}", directory.display()))
        })
    });
    match &*CONFIGURED {
        None => Ok(None),
        Some(Ok(set)) => Ok(Some(set)),
        Some(Err(error)) => Err(anyhow::anyhow!("{error}")),
    }
}

/// Configured pack, validated against `manifest`; `None` when off.
pub fn configured_for(manifest: &V41Exl3Manifest) -> Result<Option<&'static HotExpertSet>> {
    let Some(set) = configured()? else { return Ok(None) };
    set.validate(manifest)?;
    Ok(Some(set))
}

/// The hot pack directory a worker was launched with, if any.
pub fn configured_directory() -> Option<PathBuf> {
    std::env::var_os(HOT_EXPERTS_KEY).filter(|value| !value.is_empty()).map(PathBuf::from)
}

/// Serialize the exact per-layer plan for `cuteafd plan` and diagnostics.
pub fn plan_summary(set: &HotExpertSet, manifest: &V41Exl3Manifest) -> Result<serde_json::Value> {
    let mut layers = Vec::new();
    for layer in set.resident_layers() {
        layers.push(serde_json::json!({
            "layer": layer.layer,
            "experts": layer.experts,
            "arena_bytes": layer.arena_bytes(manifest)?,
            "bits": layer.projection_bits,
        }));
    }
    Ok(serde_json::json!({
        "directory": set.directory.display().to_string(),
        "expert_bytes": set.arena_bytes(manifest)?,
        "staging_bytes": set.staging_bytes(),
        "expected_spark_bytes_saved_per_wave": set.expected_spark_bytes_saved_per_wave,
        "layers": layers,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::V41Exl3Projection;
    use std::collections::BTreeMap;

    fn projection(name: &str, kind: V41Exl3ProjectionKind, bits: usize, hidden: usize, inter: usize)
        -> V41Exl3Projection {
        V41Exl3Projection {
            name: name.into(), kind,
            codebook: crate::formats::exl3_storage::Exl3Codebook::Mul1,
            bits, input_features: hidden, output_features: inter,
        }
    }

    fn manifest(layers: usize, experts: usize, hidden: usize, inter: usize, bits: [usize; 2])
        -> V41Exl3Manifest {
        let mut projections = BTreeMap::new();
        for layer in 0..layers {
            for expert in 0..experts {
                for kind in V41Exl3ProjectionKind::ALL {
                    let stem = match kind {
                        V41Exl3ProjectionKind::Gate => "w1",
                        V41Exl3ProjectionKind::Up => "w3",
                        V41Exl3ProjectionKind::Down => "w2",
                    };
                    let name = format!("layers.{layer}.ffn.experts.{expert}.{stem}");
                    let (input, output) = if kind == V41Exl3ProjectionKind::Down {
                        (inter, hidden)
                    } else { (hidden, inter) };
                    projections.insert(name.clone(), projection(&name, kind, bits[1], input, output));
                }
            }
        }
        V41Exl3Manifest {
            experts: crate::RoutedExpertShape { layers, first_layer: 0, experts, topk: 6,
                hidden, intermediate: inter, draft_stages: 0, draft_experts: 0,
                activation: cuteafd_core::ExpertActivation::SiluUnclamped },
            naming: crate::V41Exl3Naming::CheckpointNative,
            codebook: crate::formats::exl3_storage::Exl3Codebook::Mul1,
            projections,
            decoder_tiers: bits.to_vec(),
            storage: crate::formats::exl3_storage::Exl3StorageSource::Headers,
            resident_bytes: Default::default(),
        }
    }

    fn write_pack(root: &Path, manifest: &V41Exl3Manifest, selected: &[usize]) -> HotExpertSet {
        std::fs::create_dir_all(root).unwrap();
        let mut tensors = BTreeMap::new();
        for &expert in selected {
            for kind in V41Exl3ProjectionKind::ALL {
                let stem = match kind {
                    V41Exl3ProjectionKind::Gate => "w1",
                    V41Exl3ProjectionKind::Up => "w3",
                    V41Exl3ProjectionKind::Down => "w2",
                };
                let name = format!("layers.0.ffn.experts.{expert}.{stem}");
                let p = &manifest.projections[&name];
                let trellis = format!("{name}.trellis");
                let n = p.trellis_bytes();
                tensors.insert(trellis.clone(), n);
            }
        }
        let layer_bits = [3, 3, 3];
        let header: BTreeMap<String, serde_json::Value> = tensors.iter().map(|(name, bytes)|
            (name.clone(), serde_json::json!({"dtype": "I16", "shape": [4, 4, 48],
                "data_offsets": [0, *bytes]}))).collect();
        let mut raw = serde_json::to_vec(&header).unwrap();
        raw.resize(raw.len() + (8 - raw.len() % 8) % 8, b' ');
        let mut file_bytes = (raw.len() as u64).to_le_bytes().to_vec();
        file_bytes.extend_from_slice(&raw);
        file_bytes.extend(std::iter::repeat(0u8).take(tensors.values().sum()));
        std::fs::write(root.join("hot-000.safetensors"), file_bytes).unwrap();
        let doc = serde_json::json!({
            "schema": HOT_EXPERTS_SCHEMA, "hidden": manifest.experts.hidden,
            "intermediate": manifest.experts.intermediate, "experts": manifest.experts.experts,
            "topk": 6, "layers": manifest.experts.layers, "decoder_tiers": manifest.decoder_tiers,
            "layers_selected": [{"layer": 0, "experts": selected, "file": "hot-000.safetensors",
                "bits": {"gate": layer_bits[0], "up": layer_bits[1], "down": layer_bits[2]}}],
        });
        std::fs::write(root.join("hot-experts.json"), serde_json::to_vec(&doc).unwrap()).unwrap();
        HotExpertSet::read(root).unwrap()
    }

    #[test]
    fn pack_lookup_is_layer_indexed_and_absent_layers_are_off() {
        let m = manifest(2, 8, 5120, 128, [2, 3]);
        let set = write_pack(&std::env::temp_dir().join(format!("hot-map-{}", std::process::id())), &m, &[1, 5]);
        assert_eq!(set.layer(0).unwrap().experts, vec![1, 5]);
        assert_eq!(set.layer(0).unwrap().slot(5), Some(1));
        assert_eq!(set.layer(0).unwrap().slot(4), None);
        // Sparks keep the identity map; decode route masking is the
        // coordinator's job (see v41_experts::hot::mask_routes).
        assert!(set.layer(1).is_none());
        assert_eq!(set.resident_layers().count(), 1);
    }

    #[test]
    fn compact_residency_keeps_global_descriptor_width_but_only_hot_payloads() {
        let m = manifest(2, 384, 5120, 2304, [2, 3]);
        let set = write_pack(&std::env::temp_dir().join(format!("hot-plan-{}", std::process::id())), &m, &[3, 200]);
        let layer = set.layer(0).unwrap();
        let plan = layer.residency(&m).unwrap();
        assert_eq!((plan.experts, plan.intermediate, plan.world), (384, 2304, 1));
        let words = &plan.buffers.iter().find(|b| b.name == "global_to_combined").unwrap().initial_words;
        assert_eq!(words.len(), 384);
        assert_eq!((words[3], words[200], words[0], words[383]), (0, 1, -1, -1));
        let descriptor = plan.buffers.iter().find(|b| b.name == "descriptor_map").unwrap();
        assert_eq!(descriptor.bytes, 3 * 384 * 2 * 4);
        assert_eq!(descriptor.initial_words[0 * 768 + 0], (1 << 9) as i32);
        assert_eq!(descriptor.initial_words[0 * 768 + 1], (1 << 9 | 1) as i32);
        assert_eq!(descriptor.initial_words[2 * 768 + 0], (1 << 9) as i32);
        // Two hot experts: two full-width trellis rows per projection, rotations
        // compacted by local slot (not by the global expert id).
        let trellis: Vec<_> = plan.loads.iter().filter(|l| l.tensor.ends_with(".trellis")).collect();
        assert_eq!(trellis.len(), 6);
        assert!(trellis.iter().all(|load| load.bytes == 5120 * 2304 * 3 / 8));
        let rotations = plan.buffers.iter().find(|b| b.name == "intermediate_rotations").unwrap();
        assert_eq!(rotations.bytes, 2 * 3 * 2304 * 2);
        let down = plan.buffers.iter().find(|b| b.name == "down_svh").unwrap();
        assert_eq!(down.bytes, 2 * 5120 * 2);
        let dest: Vec<_> = plan.loads.iter().filter(|l| l.tensor.ends_with(".w2.svh")).collect();
        assert_eq!(dest[1].destinations[0].1, 5120 * 2);
        // Arena bytes stay proportional to the hot set, not the checkpoint.
        let full = m.residency(V41Exl3Layer::Backbone(0), 1, 0).unwrap()
            .device_arena_layout().unwrap().1;
        assert!(layer.arena_bytes(&m).unwrap() < full / 50);
    }

    #[test]
    fn k25_hot_residency_uses_half_tier_bytes_and_adjacent_tiers() {
        let mut m = manifest(2, 4, 512, 128, [2, 3]);
        for projection in m.projections.values_mut() { projection.bits = 25; }
        m.decoder_tiers = vec![25, 3];
        let set = write_pack(&std::env::temp_dir().join(format!("hot-k25-{}", std::process::id())),
            &m, &[1, 3]);
        assert_eq!(set.tiers, vec![25, 3]);
        let layer = set.layer(0).unwrap();
        let plan = layer.residency(&m).unwrap();
        assert_eq!(plan.tiers, vec![25, 3]);
        let trellis: Vec<_> = plan.loads.iter().filter(|l| l.tensor.ends_with(".trellis")).collect();
        assert_eq!(trellis.len(), 6);
        assert!(trellis.iter().all(|load| load.bytes == 512 * 128 * 5 / 16));
        let tier_payload: usize = plan.buffers.iter()
            .filter(|b| b.name.starts_with("tier"))
            .map(|b| b.bytes).sum();
        assert_eq!(tier_payload, 6 * 512 * 128 * 5 / 16);
        assert_eq!(plan.projection_counts, vec![[2, 2, 2], [0, 0, 0]]);
        // Tier pair validation accepts K2.5/K3 and still rejects non-adjacent pairs.
        let root = std::env::temp_dir().join(format!("hot-k25-bad-{}", std::process::id()));
        let set = write_pack(&root, &m, &[1]);
        let path = root.join("hot-experts.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        doc["decoder_tiers"] = serde_json::json!([25, 4]);
        std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        assert!(HotExpertSet::read(&root).is_err());
    }

    #[test]
    fn pack_validation_rejects_geometry_tier_and_range_mismatches() {
        let m = manifest(2, 8, 5120, 128, [2, 3]);
        let root = std::env::temp_dir().join(format!("hot-bad-{}", std::process::id()));
        let mut set = write_pack(&root, &m, &[1]);
        // Rewrite the index with a geometry that disagrees with the manifest.
        let path = root.join("hot-experts.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        doc["experts"] = 16.into();
        std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        set = HotExpertSet::read(&root).unwrap();
        assert!(set.validate(&m).is_err());
        // Out-of-range expert ids are rejected at read time.
        doc["experts"] = 8.into();
        doc["layers_selected"][0]["experts"] = serde_json::json!([9]);
        std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        let error = HotExpertSet::read(&root).unwrap_err().to_string();
        assert!(error.contains("sorted in range"), "{error}");
    }
}
