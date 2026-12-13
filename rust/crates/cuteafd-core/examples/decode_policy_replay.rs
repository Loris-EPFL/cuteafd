//! Offline host-side cost of Qwen-style MTP scheduling. The recorded accepted
//! prefix lengths are from the repository's V4.1 fixed-width coding trace,
//! not Qwen logits. This does not measure model throughput or attention.
use cuteafd_core::{DraftControl, DraftHistory, DraftOutcome, DrafterSpec, HeadScore};
use std::{hint::black_box, time::Instant};

const DEPTH: usize = 4;
const REPEATS: usize = 32;

fn replay<const N: usize>(trace: &[usize]) -> (usize, usize) {
    let mut policy = DraftHistory::new(
        DrafterSpec { block: DEPTH, head: HeadScore::None, copy: 0 },
        DraftControl::History,
    );
    let requests: [_; N] = std::array::from_fn(|i| (i as u64, DEPTH));
    let mut total = (0, 0);
    for round in 0..trace.len() {
        let lengths = policy.plan(&requests, 64);
        let outcomes: [_; N] = std::array::from_fn(|lane| {
            let proposed = lengths[lane];
            let accepted = trace[(round + lane * trace.len() / N) % trace.len()].min(proposed);
            total.0 += accepted + 1;
            total.1 += proposed + 1;
            DraftOutcome { id: lane as u64, proposed, accepted, censored: false }
        });
        policy.observe(&outcomes, false);
    }
    total
}

fn measure<const N: usize>(trace: &[usize]) -> f64 {
    let expected = replay::<N>(trace);
    assert!(expected.0 > trace.len() * N && expected.0 <= expected.1);
    let mut times = [0.; 7];
    for time in &mut times {
        let start = Instant::now();
        for _ in 0..REPEATS {
            assert_eq!(black_box(replay::<N>(black_box(trace))), expected);
        }
        *time = start.elapsed().as_secs_f64() * 1e9 / (REPEATS * expected.0) as f64;
    }
    times.sort_by(f64::total_cmp);
    println!("METRIC c{N}_policy_ns_per_token={:.4}", times[3]);
    println!("METRIC c{N}_emitted={}", expected.0);
    println!("METRIC c{N}_verified_rows={}", expected.1);
    times[3]
}

fn main() {
    let trace: Vec<_> = include_str!("../tests/fixtures/v41-fixed7-draft-rounds.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|row| row["content"] == "code")
        .map(|row| row["accepted"].as_u64().unwrap() as usize)
        .collect();
    assert_eq!(trace.len(), 646);
    let product = measure::<1>(&trace) * measure::<2>(&trace) * measure::<4>(&trace) * measure::<8>(&trace);
    println!("METRIC policy_ns_per_token={:.4}", product.sqrt().sqrt());
}
