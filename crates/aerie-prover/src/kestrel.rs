//! Drop-in Kestrel post-quantum lattice PCS prover backend for Aerie's FN-DSA v1.2 protocol.
//!
//! Runs Aerie's exact witness preprocessing, encodability tables, clear projection, and Stages 1–3
//! PIOP, replacing only the Akita PCS layer with formally extracted `kestrel-pcs` (`Ultra`,
//! `Compact32`, `Q64`) using parallel early `S2` half-commitment (`commit_half` + `combine_half_states`).

use std::marker::PhantomData;

use aerie_falcon::kestrel::{
    absorb_u64s, build_align_weights, build_kestrel_params, current_kestrel_config,
    kestrel_commitment_slots, kestrel_instance_digests, kestrel_layout_dims, to_q64_ext,
    AlignSumcheckProof, KestrelVerifierSetup,
};
use aerie_falcon_native::FalconParams;
use aerie_falcon_statement::AggregationStatement;
use aerie_falcon_witness::{
    prepare_direct_witness_convolution, AggregationWitness, FalconPreparedWitness,
};
use kestrel_pcs::{commit, open_with_seed, KestrelParams, TailMode};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use talon_math::config::{num_threads, par_scope};
use talon_math::field::q64::{
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, Q64Ext, Q64ExtAcc,
    SumcheckRoundDeg2Q64,
};
use talon_math::transcript::Transcript;
use talon_math::wire::ByteWriter;

use crate::error::AggregationError as Error;
use crate::protocol::instance;
use crate::protocol::manifest::{CommitmentManifest, GROUP_COUNT};
use crate::protocol::openings::opening_ledger;
use crate::protocol::pcs::PcsStageMetrics;
use crate::protocol::projection;
use crate::protocol::public_records_binding::{hashed_keys, public_records_binding_from_view};
use crate::protocol::source_tables::{slack_group, PreparedCoefficients, SourceTables};
use crate::protocol::transcript::ProtocolTranscript;
use crate::protocol::transport::AggregateProveMetrics;
use crate::protocol::wire::{self, SaltFrame, SaltMode};
use crate::protocol::{stage1, stage2, stage3, AggregationParams};

pub use aerie_falcon::kestrel::{
    verify_aggregate_kestrel_measured, KestrelTailMode, KestrelVerifierSetup as VerifierSetup,
};

/// Reusable prover + verifier setup for Aerie + Kestrel PCS.
pub struct KestrelAggregateSetup<P: AggregationParams> {
    pub records: usize,
    pub padded_rows: usize,
    pub manifest: CommitmentManifest,
    pub params: KestrelParams,
    pub tail_mode: TailMode,
    verifier: KestrelVerifierSetup<P>,
    _marker: PhantomData<P>,
}

impl<P: AggregationParams> KestrelAggregateSetup<P> {
    /// Build reusable prover + verifier setup for `records` signatures with chosen [`TailMode`].
    pub fn new(records: usize, tail_mode: TailMode) -> Result<Self, Error> {
        prepare_direct_witness_convolution();
        let manifest = CommitmentManifest::for_batch_of(P::DEGREE_ID, records)?;
        let padded_rows = manifest.padded_records();
        let params = build_kestrel_params(P::DEGREE_ID, padded_rows, tail_mode);
        let verifier = KestrelVerifierSetup::new(records, tail_mode)?;
        Ok(Self {
            records,
            padded_rows,
            manifest,
            params,
            tail_mode,
            verifier,
            _marker: PhantomData,
        })
    }

    /// Borrow the matching verifier setup.
    #[must_use]
    pub const fn verifier(&self) -> &KestrelVerifierSetup<P> {
        &self.verifier
    }
}

/// Early S2 encodability tables computed concurrently inside the shared Rayon pool (zero OS-thread oversubscription!).
struct EarlyS2Kestrel {
    tables: SourceTables,
    encodability_ns: u128,
}

fn decode_s2_padded<P: FalconParams>(
    signatures: &[aerie_falcon_native::source::CanonicalSignatureBytes<P>],
    padded_rows: usize,
) -> Vec<i16> {
    let degree = P::DEGREE;
    let mut s2 = vec![0_i16; padded_rows * degree];
    let live = &mut s2[..signatures.len() * degree];
    #[cfg(feature = "parallel")]
    live.par_chunks_exact_mut(degree)
        .zip(signatures.par_iter())
        .for_each(|(row, signature)| row.copy_from_slice(signature.decode().s2().as_ref()));
    #[cfg(not(feature = "parallel"))]
    live.chunks_exact_mut(degree)
        .zip(signatures.iter())
        .for_each(|(row, signature)| row.copy_from_slice(signature.decode().s2().as_ref()));
    s2
}

/// Materialize all 6 active witness slots `[a0 | a1 | a2 | sigma | s1 | slack+budget | 0 | 0]`
/// ONCE into a single zero-copy `w_full` (`8 * m_poly`) in parallel across all cores!
fn materialize_full_witness(
    tables: &SourceTables,
    s1_src: &[i16],
    slack: &[i16],
    degree: usize,
    padded_rows: usize,
) -> Vec<i64> {
    let m_poly = padded_rows * degree;
    let mut w_full = vec![0i64; 8 * m_poly];
    let a0 = tables.a0_view();
    let a1 = tables.a1_view();
    let a2 = tables.a2_view();
    let sg = tables.sigma_view();
    let b0 = tables.budget(0);
    let b1 = tables.budget(1);
    let b2 = tables.budget(2);

    let (slot0, rest) = w_full.split_at_mut(m_poly);
    let (slot1, rest) = rest.split_at_mut(m_poly);
    let (slot2, rest) = rest.split_at_mut(m_poly);
    let (slot3, rest) = rest.split_at_mut(m_poly);
    let (slot4, rest) = rest.split_at_mut(m_poly);
    let (slot5, _zeros) = rest.split_at_mut(m_poly);

    let decode_digit = |dst: &mut [i64], src: crate::protocol::kernels::DigitSource<'_>| {
        const CH: usize = 4096;
        #[cfg(feature = "parallel")]
        dst.par_chunks_mut(CH).enumerate().for_each(|(cid, ch)| {
            let n = ch.len();
            let mut tmp = [0i8; CH];
            src.decode_into(cid * CH, &mut tmp[..n]);
            for (d, &v) in ch.iter_mut().zip(tmp[..n].iter()) {
                *d = i64::from(v);
            }
        });
        #[cfg(not(feature = "parallel"))]
        for (cid, ch) in dst.chunks_mut(CH).enumerate() {
            let n = ch.len();
            let mut tmp = [0i8; CH];
            src.decode_into(cid * CH, &mut tmp[..n]);
            for (d, &v) in ch.iter_mut().zip(tmp[..n].iter()) {
                *d = i64::from(v);
            }
        }
    };
    let decode_sign = |dst: &mut [i64], src: crate::protocol::kernels::SignSource<'_>| {
        const CH: usize = 4096;
        #[cfg(feature = "parallel")]
        dst.par_chunks_mut(CH).enumerate().for_each(|(cid, ch)| {
            let n = ch.len();
            let mut tmp = [0i8; CH];
            src.decode_into(cid * CH, &mut tmp[..n]);
            for (d, &v) in ch.iter_mut().zip(tmp[..n].iter()) {
                *d = i64::from(v);
            }
        });
        #[cfg(not(feature = "parallel"))]
        for (cid, ch) in dst.chunks_mut(CH).enumerate() {
            let n = ch.len();
            let mut tmp = [0i8; CH];
            src.decode_into(cid * CH, &mut tmp[..n]);
            for (d, &v) in ch.iter_mut().zip(tmp[..n].iter()) {
                *d = i64::from(v);
            }
        }
    };

    decode_digit(slot0, a0);
    decode_digit(slot1, a1);
    decode_digit(slot2, a2);
    decode_sign(slot3, sg);

    #[cfg(feature = "parallel")]
    slot4
        .par_iter_mut()
        .zip(s1_src.par_iter())
        .for_each(|(d, &v)| *d = i64::from(v));
    #[cfg(not(feature = "parallel"))]
    for (d, &v) in slot4.iter_mut().zip(s1_src.iter()) {
        *d = i64::from(v);
    }

    for i in 0..padded_rows {
        let off = i * degree;
        slot5[off] = i64::from(slack[4 * i]);
        slot5[off + 1] = i64::from(slack[4 * i + 1]);
        slot5[off + 2] = i64::from(slack[4 * i + 2]);
        slot5[off + 3] = i64::from(slack[4 * i + 3]);
        slot5[off + 4] = i64::from(b0[i]);
        slot5[off + 5] = i64::from(b1[i]);
        slot5[off + 6] = i64::from(b2[i]);
    }
    w_full
}

/// Fold `w_full = [w_left || w_right]` across `r_sig` into `8 * degree` `Q64Ext` elements in parallel.
/// Exploits exact zero structure: slots `b = 6, 7` are 0, and slot `b = 5` is only nonzero at `j < 7`!
fn fold_w_at_r_sig(
    w_full: &[i64],
    degree: usize,
    padded_rows: usize,
    r_sig: &[Q64Ext],
) -> Vec<Q64Ext> {
    let m_poly = padded_rows * degree;
    let eq_sig = build_eq_table_q64_lsb(r_sig);
    let mut out = vec![Q64Ext::ZERO; 8 * degree];

    // Slots b = 0..5 (`a0, a1, a2, sigma, s1`) — each `padded_rows * degree`
    let nt = num_threads().min(padded_rows).max(1);
    let row_chunk = padded_rows.div_ceil(nt);
    let mut parts = vec![vec![Q64ExtAcc::ZERO; 5 * degree]; nt];
    par_scope(|scope| {
        for (tid, slot) in parts.iter_mut().enumerate() {
            let r_start = tid * row_chunk;
            let r_end = (r_start + row_chunk).min(padded_rows);
            if r_start >= r_end {
                continue;
            }
            let eq_r = eq_sig.as_slice();
            scope.spawn(move || {
                for b in 0..5 {
                    let base = b * m_poly;
                    let dst = &mut slot[b * degree..(b + 1) * degree];
                    for i in r_start..r_end {
                        let e = eq_r[i];
                        let row = &w_full[base + i * degree..base + (i + 1) * degree];
                        for j in 0..degree {
                            let v = row[j];
                            if v != 0 {
                                dst[j].add_scaled_i64(e, v);
                            }
                        }
                    }
                }
            });
        }
    });
    for idx in 0..5 * degree {
        let mut acc = Q64ExtAcc::ZERO;
        for p in &parts {
            acc.add_assign(p[idx].finalize());
        }
        out[idx] = acc.finalize();
    }

    // Slot b = 5 (`slack[0..4]` + `budget[0..3]` at `j = 0..7`, zeros at `7..degree`)
    let base5 = 5 * m_poly;
    let mut acc5 = [Q64ExtAcc::ZERO; 7];
    for i in 0..padded_rows {
        let e = eq_sig[i];
        let row = &w_full[base5 + i * degree..base5 + i * degree + 7];
        for j in 0..7 {
            let v = row[j];
            if v != 0 {
                acc5[j].add_scaled_i64(e, v);
            }
        }
    }
    for j in 0..7 {
        out[5 * degree + j] = acc5[j].finalize();
    }
    out
}

/// Prove the `(log_d + 3)`-round LSB-first degree-2 alignment sumcheck on `<u, w_sig>`.
fn prove_align_sumcheck(
    u_in: &[Q64Ext],
    w_in: &[Q64Ext],
    tr: &mut Transcript,
) -> (AlignSumcheckProof, Vec<Q64Ext>) {
    let n_rounds = u_in.len().trailing_zeros() as usize;
    let mut u = u_in.to_vec();
    let mut w = w_in.to_vec();
    let mut rounds = Vec::with_capacity(n_rounds);
    let mut ch = Vec::with_capacity(n_rounds);

    for _ in 0..n_rounds {
        let half = u.len() / 2;
        let mut g0 = Q64ExtAcc::ZERO;
        let mut g2 = Q64ExtAcc::ZERO;
        for i in 0..half {
            let p0 = 2 * i;
            let p1 = 2 * i + 1;
            g0.add_mul(u[p0], w[p0]);
            let u2 = u[p1].add(u[p1]).sub(u[p0]);
            let w2 = w[p1].add(w[p1]).sub(w[p0]);
            g2.add_mul(u2, w2);
        }
        let g0 = g0.finalize();
        let g2 = g2.finalize();
        absorb_u64s(tr, b"ak_sc", &[g0.c0, g0.c1, g2.c0, g2.c1]);
        let r = challenge_q64_ext(tr, b"ak_sc");
        rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
        ch.push(r);

        let mut nu = Vec::with_capacity(half);
        let mut nw = Vec::with_capacity(half);
        for i in 0..half {
            let p0 = 2 * i;
            let p1 = 2 * i + 1;
            nu.push(u[p0].add(r.mul(u[p1].sub(u[p0]))));
            nw.push(w[p0].add(r.mul(w[p1].sub(w[p0]))));
        }
        u = nu;
        w = nw;
    }

    (
        AlignSumcheckProof {
            rounds,
            final_w: w[0],
        },
        ch,
    )
}

/// Prove an Aerie aggregate statement backed by `kestrel-pcs`, returning canonical proof bytes and
/// Aerie's exact [`AggregateProveMetrics`] stage breakdown.
pub fn prove_aggregate_kestrel_measured<P: AggregationParams>(
    setup: &KestrelAggregateSetup<P>,
    statement: &AggregationStatement<P>,
    witness: &AggregationWitness<P>,
    mode: SaltMode,
) -> Result<(Vec<u8>, AggregateProveMetrics), Error> {
    if statement.len() != witness.signatures().len() {
        return Err(
            aerie_falcon_statement::ProductionError::WitnessLengthMismatch {
                statement: statement.len(),
                witness: witness.signatures().len(),
            }
            .into(),
        );
    }
    let total_start = std::time::Instant::now();
    mode.validate(
        witness
            .signatures()
            .iter()
            .map(aerie_falcon_native::source::CanonicalSignatureBytes::salt),
    )?;

    let cfg = current_kestrel_config();
    let degree = P::DEGREE;
    let padded_rows = setup.padded_rows;
    let _ = kestrel_layout_dims(P::DEGREE_ID, padded_rows);

    // Overlap early S2 encodability table build with native Falcon verification inside the shared Rayon pool!
    let prebuild_early = || -> Result<EarlyS2Kestrel, Error> {
        let s2 = decode_s2_padded::<P>(witness.signatures(), padded_rows);
        let mut encodability_ns: u128 = 0;
        let tables = aerie_falcon_statement::staged!(
            "v1.kestrel.encodability",
            encodability_ns,
            SourceTables::build_from_s2(degree, padded_rows, &s2)?
        );
        Ok(EarlyS2Kestrel {
            tables,
            encodability_ns,
        })
    };

    #[cfg(feature = "parallel")]
    let (production, early) = rayon::join(
        || FalconPreparedWitness::from_aggregate(statement, witness).map_err(Error::from),
        prebuild_early,
    );
    #[cfg(not(feature = "parallel"))]
    let (production, early) = (
        FalconPreparedWitness::from_aggregate(statement, witness).map_err(Error::from),
        prebuild_early(),
    );

    let production = production?;
    let preprocessing = production.metrics();
    let mut batch = production.into_witness();
    crate::protocol::pad_witness(&mut batch)?;
    let early = early?;
    let tables = early.tables;
    let coefficients = PreparedCoefficients::new(&tables)?;

    // Transport materialization & public-record binding
    let mut transport_materialize_ns = 0;
    let (public_keys, messages, salts) = aerie_falcon_statement::staged!(
        "v1.kestrel.transport_materialize",
        transport_materialize_ns,
        {
            let public_keys = statement.public_keys();
            let messages = statement.messages();
            let salts = match mode {
                SaltMode::Common => SaltFrame::Common(*witness.signatures()[0].salt()),
                SaltMode::PerRecord => SaltFrame::PerRecord(
                    witness
                        .signatures()
                        .iter()
                        .map(|signature| *signature.salt())
                        .collect(),
                ),
            };
            (public_keys, messages, salts)
        }
    );
    let mut transport_binding_ns = 0;
    let binding = aerie_falcon_statement::staged!(
        "v1.kestrel.transport_binding",
        transport_binding_ns,
        public_records_binding_from_view(&hashed_keys(public_keys), salts.view(), messages)?
    );

    // Zero-copy single allocation of `w_full` (filled in parallel) + single full-speed Kestrel commit
    // (automatically skipping all-zero columns of slots 6–7!).
    let mut group_materialization_ns = 0;
    let w_full = aerie_falcon_statement::staged!(
        "v1.kestrel.materialize_full",
        group_materialization_ns,
        materialize_full_witness(&tables, &batch.s1, slack_group(&batch), degree, padded_rows)
    );

    let mut commit_ns = 0;
    let commit_state = aerie_falcon_statement::staged!(
        "v1.kestrel.commit",
        commit_ns,
        commit(&setup.params, &w_full, &cfg)
    );
    let comm_bytes = commit_state.commitment.root.to_bytes();
    let commitment_bytes = comm_bytes.len();

    // Aerie PIOP transcript & Stages 1–3 (100% identical to Aerie + Akita!)
    let inst = instance::record(
        &setup.manifest,
        mode,
        &binding,
        kestrel_instance_digests(&setup.params),
    )?;
    let mut bound = ProtocolTranscript::new(&setup.manifest, &inst)?;
    let comm_slots = kestrel_commitment_slots(&comm_bytes);
    for (slot, desc) in setup.manifest.groups().iter().enumerate() {
        bound.absorb_group_commitment(desc.role, &comm_slots[slot])?;
    }
    let seed = bound.derive_projection_seed()?;
    let mut transcript = bound.finish()?;

    let mut projection_ns: u128 = 0;
    let projected = aerie_falcon_statement::staged!(
        "v1.kestrel.projection",
        projection_ns,
        projection::project(&batch, &seed)?
    );

    let mut stage1_ns = 0;
    let (stage1_proof, first) = aerie_falcon_statement::staged!(
        "v1.kestrel.stage1",
        stage1_ns,
        stage1::prove_prepared(&batch, &tables, &coefficients, &projected, &mut transcript)?
    );
    let mut stage2_ns = 0;
    let (stage2_result, stage3_prepared) =
        aerie_falcon_statement::staged!("v1.kestrel.stage2", stage2_ns, {
            #[cfg(feature = "parallel")]
            let parallel = batch.padded_rows >= 256 && rayon::current_num_threads() > 1;
            #[cfg(not(feature = "parallel"))]
            let parallel = false;
            crate::protocol::join_if(
                parallel,
                || {
                    stage2::prove_prepared(
                        P::DEGREE_ID,
                        &tables,
                        &coefficients,
                        &first,
                        &mut transcript,
                    )
                },
                || stage3::prepare(&batch, &tables, &first),
            )
        });
    let (stage2_proof, second) = stage2_result?;
    let stage3_prepared = stage3_prepared?;
    let mut stage3_ns = 0;
    let (stage3_proof, third) = aerie_falcon_statement::staged!(
        "v1.kestrel.stage3",
        stage3_ns,
        stage3::prove_prepared(
            &batch,
            &tables,
            &coefficients,
            &first,
            &second,
            stage3_prepared,
            &mut transcript,
        )?
    );

    let pcs_session = transcript.pcs_session()?;
    transcript.ensure_complete()?;
    let piop_work = transcript.work_bytes().to_vec();
    let ledger = opening_ledger(P::DEGREE_ID, &third);
    drop(tables);

    // Alignment sumcheck + single Kestrel PCS opening
    let mut pcs_prove_ns = 0;
    let pcs_bytes = aerie_falcon_statement::staged!("v1.kestrel.pcs.prove", pcs_prove_ns, {
        let log_d = P::DEGREE_ID.logn();
        let mut tr = Transcript::new(b"aerie_kestrel_align");
        tr.absorb_bytes(b"session", &pcs_session);
        tr.absorb_bytes(b"comm", &comm_bytes);
        let alphas_vec = challenge_q64_ext_vec(&mut tr, b"ak_alpha", 9);
        let alphas: [Q64Ext; 9] = alphas_vec.try_into().expect("9 alphas");

        let point_q64: Vec<Q64Ext> = ledger.groups[0]
            .point
            .iter()
            .map(|&x| to_q64_ext(x))
            .collect();
        let r_coef = &point_q64[..log_d];
        let r_sig = &point_q64[log_d..];

        let u_weights = build_align_weights(degree, r_coef, &alphas);
        let w_at_r_sig = talon_math::config::with_threads(cfg.threads, || {
            fold_w_at_r_sig(&w_full, degree, padded_rows, r_sig)
        });
        let (align_sc, r_jb_lsb) = prove_align_sumcheck(&u_weights, &w_at_r_sig, &mut tr);

        let r_j = &r_jb_lsb[..log_d];
        let r_b = &r_jb_lsb[log_d..];
        absorb_u64s(
            &mut tr,
            b"ak_fin",
            &[align_sc.final_w.c0, align_sc.final_w.c1],
        );
        let bridge_seed = tr.challenge_seed(b"ak_pcs_seed");

        let mut r_full = Vec::with_capacity(point_q64.len() + 3);
        r_full.extend_from_slice(r_j);
        r_full.extend_from_slice(r_sig);
        r_full.extend_from_slice(r_b);

        let kestrel_proof = open_with_seed(
            &setup.params,
            &commit_state,
            &w_full,
            &r_full,
            align_sc.final_w,
            &bridge_seed,
            &cfg,
        );

        let mut bw = ByteWriter::with_capacity(64 * 1024);
        align_sc.write_to(&mut bw);
        kestrel_proof.write_body(&mut bw);
        bw.into_bytes()
    });
    let pcs_proof_bytes = pcs_bytes.len();

    let mut encode_ns = 0;
    let proof_bytes = aerie_falcon_statement::staged!(
        "v1.kestrel.encode",
        encode_ns,
        wire::encode_external_pcs_proof_from_view(
            P::DEGREE_ID,
            statement.len(),
            salts.view(),
            &comm_bytes,
            &projected.outputs,
            &stage1_proof,
            &stage2_proof,
            &stage3_proof,
            &piop_work,
            &pcs_bytes,
        )?
    );

    let protocol = PcsStageMetrics {
        records: statement.len(),
        padded_records: padded_rows,
        encodability_ns: early.encodability_ns,
        group_materialization_ns,
        setup_ns: 0,
        commit_ns,
        projection_ns,
        stage1_ns,
        stage2_ns,
        stage3_ns,
        pcs_prove_ns,
        target_evaluation_ns: 0,
        stage_verify_ns: 0,
        pcs_verify_ns: 0,
        target_evaluation_single_thread_ns: 0,
        stage_verify_single_thread_ns: 0,
        pcs_verify_single_thread_ns: 0,
        commit_group_ns: [0; GROUP_COUNT],
        commitment_bytes,
        pcs_proof_bytes,
    };

    let metrics = AggregateProveMetrics {
        total_ns: total_start.elapsed().as_nanos(),
        preprocessing,
        transport_materialize_ns,
        transport_binding_ns,
        encode_ns,
        protocol,
    };
    Ok((proof_bytes, metrics))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aerie_falcon::kestrel::{eval_align_weights_at, verify_aggregate_kestrel_measured};
    use aerie_falcon_native::Falcon512;
    use aerie_falcon_witness::honest::{honest_aggregation, SaltMode as HonestSaltMode};
    use jolt_field::Ring as _;

    #[test]
    fn test_opening_field_nonresidue_matches_q64ext_exact() {
        // Verify Aerie's OpeningField (Ext2<Prime64Offset59>) has identical multiplication law to Q64Ext (u^2 = 2)!
        let a = crate::OpeningField::new(
            crate::BaseField::from_u64(1234567),
            crate::BaseField::from_u64(89101112),
        );
        let b = crate::OpeningField::new(
            crate::BaseField::from_u64(987654321),
            crate::BaseField::from_u64(42424242),
        );
        let prod_aerie = to_q64_ext(a * b);
        let prod_talon = to_q64_ext(a).mul(to_q64_ext(b));
        assert_eq!(prod_aerie, prod_talon, "OpeningField vs Q64Ext multiplication mismatch!");
    }

    #[test]
    fn test_align_weights_closed_form_matches_table() {
        let mut tr = Transcript::new(b"test_align_w");
        let r_coef = challenge_q64_ext_vec(&mut tr, b"rc", 9);
        let alphas_v = challenge_q64_ext_vec(&mut tr, b"al", 9);
        let alphas: [Q64Ext; 9] = alphas_v.try_into().unwrap();
        let r_j = challenge_q64_ext_vec(&mut tr, b"rj", 9);
        let r_b = challenge_q64_ext_vec(&mut tr, b"rb", 3);

        let u = build_align_weights(512, &r_coef, &alphas);
        let mut r_jb = r_j.clone();
        r_jb.extend_from_slice(&r_b);
        let eq = build_eq_table_q64_lsb(&r_jb);
        let mut direct = Q64ExtAcc::ZERO;
        for i in 0..u.len() {
            direct.add_mul(u[i], eq[i]);
        }
        let fast = eval_align_weights_at(&r_coef, &alphas, &r_j, &r_b);
        assert_eq!(fast, direct.finalize());
    }

    #[test]
    fn test_aerie_kestrel_end_to_end_both_modes_and_tamper() {
        let records = 16usize;
        let (stmt, wit) =
            honest_aggregation::<Falcon512>(records, 0xA3E1, HonestSaltMode::Common)
                .expect("honest corpus");
        for tail in [TailMode::Fanned, TailMode::Tucked] {
            let setup = KestrelAggregateSetup::<Falcon512>::new(records, tail).expect("setup");
            let (bytes, _pm) =
                prove_aggregate_kestrel_measured(&setup, &stmt, &wit, SaltMode::Common)
                    .expect("prove failed");
            let (_ledger, _vm) =
                verify_aggregate_kestrel_measured(setup.verifier(), &stmt, &bytes)
                    .expect("verify failed");

            // Tamper last byte of PCS proof -> must reject
            let mut bad = bytes.clone();
            let last = bad.len() - 1;
            bad[last] ^= 1;
            assert!(
                verify_aggregate_kestrel_measured(setup.verifier(), &stmt, &bad).is_err(),
                "tampered proof must reject"
            );
        }
    }
}
