//! Benchmark harness for **Aerie + Kestrel PCS** on Aerie's exact FN-DSA v1.2 statement,
//! fixtures, encodability tables, and Stages 1–3 PIOP.
//!
//! Usage:
//!   cargo bench -p aerie-bench --features falcon-bench --bench falcon_kestrel -- 32768 --common-salt --tail=all
//!   cargo bench -p aerie-bench --features falcon-bench --bench falcon_kestrel -- 32768 --tail=ultra

use std::env;
use std::error::Error;
use std::time::Instant;

use aerie_falcon::wire::{SaltMode, TRANSPORT_SALT_BYTES};
use aerie_falcon_native::Falcon512;
use aerie_falcon_witness::honest::{honest_aggregation, SaltMode as HonestSaltMode};
use aerie_prover::kestrel::{
    prove_aggregate_kestrel_measured, verify_aggregate_kestrel_measured, KestrelAggregateSetup,
    KestrelTailMode,
};

fn ms(ns: u128) -> f64 {
    ns as f64 / 1.0e6
}

fn parse_tail(s: &str) -> Vec<KestrelTailMode> {
    match s.to_ascii_lowercase().as_str() {
        "fanned" | "q64" => vec![KestrelTailMode::Fanned],
        "compact32" => vec![KestrelTailMode::Compact32],
        "tucked" | "ultra" => vec![KestrelTailMode::Tucked],
        "all" => vec![KestrelTailMode::Fanned, KestrelTailMode::Tucked],
        other => {
            eprintln!("Unknown --tail={other} (expected fanned|tucked|compact32|all)");
            std::process::exit(2);
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut sizes: Vec<usize> = Vec::new();
    let mut common_salt = false;
    let mut tails = vec![
        KestrelTailMode::Fanned,
        KestrelTailMode::Compact32,
        KestrelTailMode::Tucked,
    ];

    for arg in env::args().skip(1) {
        if arg == "--common-salt" {
            common_salt = true;
        } else if let Some(val) = arg.strip_prefix("--tail=") {
            tails = parse_tail(val);
        } else if arg == "--bench" {
            // Ignored when invoked via `cargo bench`.
        } else if let Ok(n) = arg.parse::<usize>() {
            sizes.push(n);
        } else {
            eprintln!("Unknown argument: {arg}");
            std::process::exit(2);
        }
    }
    if sizes.is_empty() {
        sizes = vec![1024, 32768];
    }

    let salt_mode = if common_salt {
        SaltMode::Common
    } else {
        SaltMode::PerRecord
    };
    let honest_salt = if common_salt {
        HonestSaltMode::Common
    } else {
        HonestSaltMode::PerRecord
    };
    let single_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .thread_name(|_| "aerie-kestrel-1t".to_owned())
        .build()?;

    println!(
        "# Aerie + Kestrel PCS (Falcon-512, salt_mode={}, threads={})",
        if common_salt { "common" } else { "per-record" },
        rayon::current_num_threads(),
    );
    println!(
        "records\ttail\tcl_bits\tpq_bits\tsetup_ms\tprove_ms\tcommit_ms\tpiop_ms\tpcs_open_ms\tver_par_ms\tpcs_ver_par_ms\tver_1t_ms\tpcs_ver_1t_ms\tcomm_bytes\tpcs_bytes\twire_bytes"
    );

    for &records in &sizes {
        let t_fix = Instant::now();
        let (stmt, wit) = honest_aggregation::<Falcon512>(records, 0xA3E1_5120, honest_salt)?;
        eprintln!(
            "# generated honest Falcon-512 corpus: records={records} salt_mode={} ({:.1}s)",
            if common_salt { "common" } else { "per-record" },
            t_fix.elapsed().as_secs_f64(),
        );

        for &tail in &tails {
            let tail_name = match tail {
                KestrelTailMode::Fanned => "fanned",
                KestrelTailMode::Compact36 => "compact36",
                KestrelTailMode::Compact32 => "compact32",
                KestrelTailMode::Tucked => "tucked",
            };

            let t_su = Instant::now();
            let setup = KestrelAggregateSetup::<Falcon512>::new(records, tail)?;
            let setup_ms = t_su.elapsed().as_secs_f64() * 1e3;
            let (pq_bits, cl_bits) = setup.params.core_svp_bits();

            let (proof_bytes, pm) =
                prove_aggregate_kestrel_measured(&setup, &stmt, &wit, salt_mode)?;
            let (_, vm_par) =
                verify_aggregate_kestrel_measured(setup.verifier(), &stmt, &proof_bytes)?;
            let (_, vm_1t) = single_pool.install(|| {
                verify_aggregate_kestrel_measured(setup.verifier(), &stmt, &proof_bytes)
            })?;

            let p = &pm.protocol;
            let piop_ms = ms(p.projection_ns + p.stage1_ns + p.stage2_ns + p.stage3_ns);
            let salts_bytes = match salt_mode {
                SaltMode::Common => TRANSPORT_SALT_BYTES,
                SaltMode::PerRecord => records * TRANSPORT_SALT_BYTES,
            };
            let pcs_total_bytes = p.commitment_bytes + 8 + p.pcs_proof_bytes;
            let header_piop_bytes = proof_bytes.len() - salts_bytes - pcs_total_bytes;

            println!(
                "{records}\t{tail_name}\t{cl_bits:.1}\t{pq_bits:.1}\t{setup_ms:.1}\t{:.1}\t{:.1}\t{piop_ms:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{}\t{}\t{}",
                ms(pm.total_ns),
                ms(p.commit_ns),
                ms(p.pcs_prove_ns),
                ms(vm_par.total_ns),
                ms(vm_par.pcs_verify_ns),
                ms(vm_1t.total_ns),
                ms(vm_1t.pcs_verify_ns),
                p.commitment_bytes,
                p.pcs_proof_bytes,
                proof_bytes.len(),
            );
            eprintln!(
                "# byte_breakdown records={records} tail={tail_name} salts_bytes={salts_bytes} header_piop_bytes={header_piop_bytes} pcs_bytes={pcs_total_bytes} (comm={} open={}) | prove_detail: prep={:.1}ms enc={:.1}ms mat_r={:.1}ms cm={:.1}ms proj={:.1}ms s1={:.1}ms s2={:.1}ms s3={:.1}ms pcs_op={:.1}ms",
                p.commitment_bytes,
                p.pcs_proof_bytes,
                ms(pm.preprocessing.native_verify_ns + pm.preprocessing.direct_witness_ns),
                ms(p.encodability_ns),
                ms(p.group_materialization_ns),
                ms(p.commit_ns),
                ms(p.projection_ns),
                ms(p.stage1_ns),
                ms(p.stage2_ns),
                ms(p.stage3_ns),
                ms(p.pcs_prove_ns),
            );
        }
    }
    Ok(())
}
