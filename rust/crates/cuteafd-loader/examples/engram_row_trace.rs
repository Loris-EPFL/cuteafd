//! Prints the Engram table rows a token stream reads, for offline cache studies.
//! Usage: TOKENIZER_JSON TOKENS_U32LE OUT_PREFIX
//! TOKENS is little-endian u32 token ids; documents are separated by u32::MAX.
//! Writes OUT_PREFIX.layerN.u64 (little-endian row ids, 24 per token, in token
//! order) and OUT_PREFIX.docs.u64 (the token count of every document).
use anyhow::{Context, Result};
use cuteafd_loader::EngramTokenMap;
use std::io::Write;
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let map = EngramTokenMap::from_file(Path::new(args.get(1).context("tokenizer.json")?))?;
    let bytes = std::fs::read(args.get(2).context("tokens")?)?;
    let out = args.get(3).context("out prefix")?;
    let ids: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut layers = [std::io::BufWriter::new(std::fs::File::create(format!("{out}.layer0.u64"))?),
        std::io::BufWriter::new(std::fs::File::create(format!("{out}.layer1.u64"))?)];
    let mut docs = std::io::BufWriter::new(std::fs::File::create(format!("{out}.docs.u64"))?);
    let mut start = 0usize;
    for end in (0..=ids.len()).filter(|&i| i == ids.len() || ids[i] == u32::MAX) {
        let doc = &ids[start..end];
        start = end + 1;
        if doc.is_empty() { continue; }
        let mut history = cuteafd_core::EngramHistory::new(map.pad_id())?;
        for chunk in doc.chunks(1024) {
            let tokens: Vec<Option<u32>> = chunk.iter().map(|&t| map.compress(t, false)).collect::<Result<_>>()?;
            let batch = history.prepare(history.position(), &tokens, tokens.len())?;
            for (layer, writer) in layers.iter_mut().enumerate() {
                for row in batch.prefetch_rows(layer)? { writer.write_all(&row.to_le_bytes())?; }
            }
            history.commit(&batch, tokens.len())?;
        }
        docs.write_all(&(doc.len() as u64).to_le_bytes())?;
    }
    Ok(())
}
