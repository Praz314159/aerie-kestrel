//! Drop-in Kestrel post-quantum lattice PCS verifier backend for Aerie's FN-DSA v1.2 protocol.
//!
//! Preserves Aerie's exact statement, public-record binding, `HashToPoint`, streaming public-key
//! evaluation, clear projection, and Stages 1–3 PIOP byte-for-byte, replacing only the Akita PCS
//! layer with formally extracted `kestrel-pcs` (`TailMode::Tucked`, `Compact32`, `Q64`).

use std::marker::PhantomData;

use aerie_falcon_native::preprocess::PrehashedHashToPointBatch;
use aerie_falcon_native::source::CanonicalPublicKeyBytes;
use aerie_falcon_statement::AggregationStatement;
use jolt_field::CanonicalEncoding as _;
use kestrel_pcs::{
    verify_with_seed, KestrelCommitment, KestrelParams, KestrelProfile, KestrelProof, Q64SisNode,
    TailMode,
};
use talon_math::config::ProverConfig;
use talon_math::error::WireError;
use talon_math::field::q64::{
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, eval_eq_q64_lsb, Q64Ext,
    Q64ExtAcc, SumcheckRoundDeg2Q64, Q64_P,
};
use talon_math::transcript::Transcript;
use talon_math::wire::{ByteReader, ByteWriter};

use crate::error::{AggregationError as Error, MalformedProof, RejectionStage, StatementMismatch, UnsupportedBatch};
use crate::protocol::instance;
use crate::protocol::manifest::CommitmentManifest;
use crate::protocol::openings::{opening_ledger, OpeningLedger};
use crate::protocol::projection;
use crate::protocol::public_inputs::PublicInputs;
use crate::protocol::public_records_binding::{hashed_keys, public_records_binding_from_view};
use crate::protocol::ring::PublicTargets;
use crate::protocol::transcript::VerifierProtocolTranscript;
use crate::protocol::transport::AggregateVerifyMetrics;
use crate::protocol::wire::{self, SaltView};
use crate::protocol::{stage1, stage2, stage3, AggregationParams, FalconDegree};
use crate::substrate::OpeningField;

/// Re-exported Kestrel tail compression mode (`Ultra`, `Compact32`, `Compact36`, `Q64`).
pub use kestrel_pcs::TailMode as KestrelTailMode;

/// Deterministic transparent setup seed for Aerie + Kestrel.
pub const AERIE_KESTREL_SEED: [u8; 32] = *b"aerie/falcon/v1/kestrel-pcs-seed";

/// Bit-exact conversion from Aerie's `OpeningField` ($\F_{q_{64}^2}$, $q_{64} = 2^{64} - 59$)
/// to Talon's `Q64Ext`.
#[inline]
#[must_use]
pub fn to_q64_ext(x: OpeningField) -> Q64Ext {
    let c0 = u64::try_from(
        x.c0()
            .to_u128_checked()
            .expect("fp64 canonical encoding fits u128"),
    )
    .expect("fp64 element fits u64");
    let c1 = u64::try_from(
        x.c1()
            .to_u128_checked()
            .expect("fp64 canonical encoding fits u128"),
    )
    .expect("fp64 element fits u64");
    Q64Ext { c0, c1 }
}

/// Absorb `u64` words into a Talon transcript as little-endian bytes.
#[inline]
pub fn absorb_u64s(tr: &mut Transcript, label: &[u8], vals: &[u64]) {
    let mut buf = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    tr.absorb_bytes(label, &buf);
}

/// Compute `(m_poly, m_len, ell_w)` for Aerie's unified 8-slot Kestrel witness layout.
#[must_use]
pub fn kestrel_layout_dims(degree: FalconDegree, padded_rows: usize) -> (usize, usize, usize) {
    let d = degree.degree();
    let m_poly = padded_rows * d;
    let m_len = 8 * m_poly;
    // Falcon-512: |s1| <= 6144, |slack| <= 5833, |s2_sources|, |budget| <= 15 -> all <= 6144 < 8127 (ell_w = 2).
    // Falcon-1024: |slack| <= 8382 -> ell_w = 3.
    let ell_w = match degree {
        FalconDegree::Falcon512 => 2,
        FalconDegree::Falcon1024 => 3,
    };
    (m_poly, m_len, ell_w)
}

/// Build `KestrelParams` choosing the smallest [`KestrelProfile`] meeting `>= 128`-bit PQ Core-SVP.
#[must_use]
pub fn build_kestrel_params(
    degree: FalconDegree,
    padded_rows: usize,
    tail_mode: TailMode,
) -> KestrelParams {
    let (_, m_len, ell_w) = kestrel_layout_dims(degree, padded_rows);
    for profile in [KestrelProfile::Profile160, KestrelProfile::Profile192] {
        let params = KestrelParams::setup_with_tail_mode(
            &AERIE_KESTREL_SEED,
            m_len,
            profile,
            ell_w,
            None,
            tail_mode,
        );
        let (pq_bits, _) = params.core_svp_bits();
        if pq_bits >= 128.0 {
            return params;
        }
    }
    KestrelParams::setup_with_tail_mode(
        &AERIE_KESTREL_SEED,
        m_len,
        KestrelProfile::Profile192,
        ell_w,
        None,
        tail_mode,
    )
}

/// Derive four 128-byte domain-separated BLAKE3 digests binding the Kestrel commitment into
/// Aerie's exact 4×128-byte `EventCursor` commitment absorption slots.
#[must_use]
pub fn kestrel_commitment_slots(comm_bytes: &[u8]) -> [[u8; 128]; 4] {
    let mut tr = Transcript::new(b"aerie_kestrel_comm_slots");
    tr.absorb_bytes(b"comm_root", comm_bytes);
    std::array::from_fn(|slot| {
        let mut out = [0u8; 128];
        for blk in 0..4 {
            let tag = [slot as u8, blk as u8];
            let d = tr.challenge_seed(&tag);
            out[blk * 32..(blk + 1) * 32].copy_from_slice(&d);
        }
        out
    })
}

/// Canonical 3×32-byte PCS context digest bound into Aerie's instance record.
#[must_use]
pub fn kestrel_instance_digests(params: &KestrelParams) -> [[u8; 32]; 3] {
    let mut tr = Transcript::new(b"aerie_kestrel_instance");
    tr.absorb_bytes(b"seed", &AERIE_KESTREL_SEED);
    tr.absorb_bytes(b"m_len", &(params.m_len as u64).to_le_bytes());
    tr.absorb_bytes(b"kappa", &(params.commit_kappa() as u64).to_le_bytes());
    tr.absorb_bytes(b"params_digest", &params.params_digest());
    let mode_tag: u8 = match params.tail_mode {
        TailMode::Fanned => 0,
        TailMode::Compact36 => 1,
        TailMode::Compact32 => 2,
        TailMode::Tucked => 3,
    };
    tr.absorb_bytes(b"tail_mode", &[mode_tag]);
    let d1 = tr.challenge_seed(b"d1");
    let d2 = tr.challenge_seed(b"d2");
    [AERIE_KESTREL_SEED, d1, d2]
}

/// Tiny `(log_d + 3)`-round LSB-first degree-2 alignment sumcheck proof reducing all 9 Aerie
/// ledger claims (across 4 groups / 3 points sharing `r_sig`) to ONE Kestrel PCS point (`~400 B`).
#[derive(Clone, Debug)]
pub struct AlignSumcheckProof {
    pub rounds: Vec<SumcheckRoundDeg2Q64>,
    pub final_w: Q64Ext,
}

impl AlignSumcheckProof {
    /// Serialize into canonical bytes.
    pub fn write_to(&self, w: &mut ByteWriter) {
        w.write_u8(self.rounds.len() as u8);
        for rd in &self.rounds {
            rd.g0.write_to(w);
            rd.g2.write_to(w);
        }
        self.final_w.write_to(w);
    }

    /// Deserialize strictly validating expected round count.
    pub fn read_from(r: &mut ByteReader<'_>, expected_rounds: usize) -> Result<Self, WireError> {
        let n = r.read_u8()? as usize;
        if n != expected_rounds {
            return Err(WireError::LengthMismatch {
                expected: expected_rounds,
                got: n,
            });
        }
        let mut rounds = Vec::with_capacity(n);
        for _ in 0..n {
            let g0 = Q64Ext::read_from(r)?;
            let g2 = Q64Ext::read_from(r)?;
            rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
        }
        let final_w = Q64Ext::read_from(r)?;
        Ok(Self { rounds, final_w })
    }
}

/// Build the `8 * degree` public alignment weight vector `u[b * degree + j]` for the 9 Aerie claims:
/// - `alphas[0]`: `S1` (`b = 4`, full `eq(r_coef)`)
/// - `alphas[1]`: `Slack` (`b = 5`, `j in 0..4`, `eq(r_coef[log_d-2..log_d])`)
/// - `alphas[2..6]`: `S2Sources` (`b = 0..4`, full `eq(r_coef)`)
/// - `alphas[6..9]`: `Budget[0..3]` (`b = 5`, `j = 4, 5, 6`)
#[must_use]
pub fn build_align_weights(
    degree: usize,
    r_coef: &[Q64Ext],
    alphas: &[Q64Ext; 9],
) -> Vec<Q64Ext> {
    let log_d = degree.trailing_zeros() as usize;
    let eq_rcoef = build_eq_table_q64_lsb(r_coef);
    let eq_rslack = build_eq_table_q64_lsb(&r_coef[log_d - 2..log_d]);
    let mut u = vec![Q64Ext::ZERO; 8 * degree];
    // b = 0..4: S2Sources (a0, a1, a2, sigma) -> alphas[2..6]
    for b in 0..4 {
        let al = alphas[2 + b];
        let dst = &mut u[b * degree..(b + 1) * degree];
        for j in 0..degree {
            dst[j] = al.mul(eq_rcoef[j]);
        }
    }
    // b = 4: S1 -> alphas[0]
    {
        let al = alphas[0];
        let dst = &mut u[4 * degree..5 * degree];
        for j in 0..degree {
            dst[j] = al.mul(eq_rcoef[j]);
        }
    }
    // b = 5: Slack (j=0..4) + Budget[0..3] (j=4,5,6)
    {
        let dst = &mut u[5 * degree..6 * degree];
        for c in 0..4 {
            dst[c] = alphas[1].mul(eq_rslack[c]);
        }
        dst[4] = alphas[6];
        dst[5] = alphas[7];
        dst[6] = alphas[8];
    }
    u
}

/// Evaluate `u~(r_j || r_b)` directly in `O(log d)` time (`< 1 µs`)!
#[must_use]
pub fn eval_align_weights_at(
    r_coef: &[Q64Ext],
    alphas: &[Q64Ext; 9],
    r_j: &[Q64Ext],
    r_b: &[Q64Ext],
) -> Q64Ext {
    let log_d = r_coef.len();
    let eq_b = build_eq_table_q64_lsb(r_b);
    let eq_rc_rj = eval_eq_q64_lsb(r_coef, r_j);

    // b = 0..4 (S2Sources) and b = 4 (S1)
    let mut coeff_s = alphas[0].mul(eq_b[4]);
    for b in 0..4 {
        coeff_s = coeff_s.add(alphas[2 + b].mul(eq_b[b]));
    }
    let term_full = eq_rc_rj.mul(coeff_s);

    // b = 5: Slack at j = 0..4, Budget[0..3] at j = 4, 5, 6
    let mut hi_zero = Q64Ext::ONE;
    for &rj in &r_j[2..log_d] {
        hi_zero = hi_zero.mul(Q64Ext::ONE.sub(rj));
    }
    let eq_rslack_rj = eval_eq_q64_lsb(&r_coef[log_d - 2..log_d], &r_j[0..2]);
    let slack_term = alphas[1].mul(hi_zero).mul(eq_rslack_rj);

    let eq_j_idx = |idx: usize| -> Q64Ext {
        let mut prod = Q64Ext::ONE;
        for (bit, &rj) in r_j.iter().enumerate() {
            if ((idx >> bit) & 1) == 1 {
                prod = prod.mul(rj);
            } else {
                prod = prod.mul(Q64Ext::ONE.sub(rj));
            }
        }
        prod
    };
    let budget_term = alphas[6]
        .mul(eq_j_idx(4))
        .add(alphas[7].mul(eq_j_idx(5)))
        .add(alphas[8].mul(eq_j_idx(6)));

    term_full.add(eq_b[5].mul(slack_term.add(budget_term)))
}

/// Extract the 9 Aerie ledger values in canonical order:
/// `[S1, Slack, a0, a1, a2, sigma, budget0, budget1, budget2]`.
#[must_use]
pub fn extract_ledger_values_q64(ledger: &OpeningLedger) -> [Q64Ext; 9] {
    [
        to_q64_ext(ledger.groups[0].values[0]),
        to_q64_ext(ledger.groups[1].values[0]),
        to_q64_ext(ledger.groups[2].values[0]),
        to_q64_ext(ledger.groups[2].values[1]),
        to_q64_ext(ledger.groups[2].values[2]),
        to_q64_ext(ledger.groups[2].values[3]),
        to_q64_ext(ledger.groups[3].values[0]),
        to_q64_ext(ledger.groups[3].values[1]),
        to_q64_ext(ledger.groups[3].values[2]),
    ]
}

/// Verify the `(log_d + 3)`-round LSB-first alignment sumcheck.
pub fn verify_align_rounds(
    rounds: &[SumcheckRoundDeg2Q64],
    initial_claim: Q64Ext,
    tr: &mut Transcript,
) -> (Vec<Q64Ext>, Q64Ext) {
    const INV2: u64 = (Q64_P + 1) / 2;
    let mut claim = initial_claim;
    let mut ch = Vec::with_capacity(rounds.len());
    for rd in rounds {
        let g1 = claim.sub(rd.g0);
        absorb_u64s(tr, b"ak_sc", &[rd.g0.c0, rd.g0.c1, rd.g2.c0, rd.g2.c1]);
        let r = challenge_q64_ext(tr, b"ak_sc");
        let r_m1 = r.sub(Q64Ext::ONE);
        let r_m2 = r.sub(Q64Ext::from_base(2));
        let l0 = r_m1.mul(r_m2).scale_base(INV2);
        let l1 = r.mul(r_m2).neg();
        let l2 = r.mul(r_m1).scale_base(INV2);
        claim = rd.g0.mul(l0).add(g1.mul(l1)).add(rd.g2.mul(l2));
        ch.push(r);
    }
    (ch, claim)
}

/// Standalone verifier setup for Aerie + Kestrel PCS (transparent, fast setup, zero huge SRS).
pub struct KestrelVerifierSetup<P: AggregationParams> {
    pub records: usize,
    pub padded_rows: usize,
    pub manifest: CommitmentManifest,
    pub params: KestrelParams,
    pub tail_mode: TailMode,
    _marker: PhantomData<P>,
}

impl<P: AggregationParams> KestrelVerifierSetup<P> {
    /// Build a standalone verifier setup for `records` signatures with chosen Kestrel [`TailMode`].
    pub fn new(records: usize, tail_mode: TailMode) -> Result<Self, Error> {
        let manifest = CommitmentManifest::for_batch_of(P::DEGREE_ID, records)?;
        let padded_rows = manifest.padded_records();
        let params = build_kestrel_params(P::DEGREE_ID, padded_rows, tail_mode);
        Ok(Self {
            records,
            padded_rows,
            manifest,
            params,
            tail_mode,
            _marker: PhantomData,
        })
    }

    /// Exact canonical wire byte length of the single Kestrel root commitment.
    #[must_use]
    pub fn commitment_wire_bytes(&self) -> usize {
        self.params.commit_kappa() * 128 * 8
    }
}

/// Determine `ProverConfig` respecting the active Rayon thread pool (so single-thread verification
/// inside a 1-worker Rayon pool runs `kestrel-pcs` single-threaded too!).
#[must_use]
pub fn current_kestrel_config() -> ProverConfig {
    #[cfg(feature = "parallel")]
    {
        ProverConfig::with_threads(rayon::current_num_threads().max(1))
    }
    #[cfg(not(feature = "parallel"))]
    {
        ProverConfig::with_threads(1)
    }
}

/// Verify an Aerie + Kestrel aggregate proof end-to-end from wire bytes, returning Aerie's exact
/// [`AggregateVerifyMetrics`] breakdown.
pub fn verify_aggregate_kestrel_measured<P: AggregationParams>(
    setup: &KestrelVerifierSetup<P>,
    statement: &AggregationStatement<P>,
    proof: &[u8],
) -> Result<(OpeningLedger, AggregateVerifyMetrics), Error> {
    verify_aggregate_kestrel_impl(setup, statement.public_keys(), statement.messages(), proof)
}

/// Core wire-verifier implementation for Aerie + Kestrel.
pub fn verify_aggregate_kestrel_impl<P: AggregationParams>(
    setup: &KestrelVerifierSetup<P>,
    public_keys: &[CanonicalPublicKeyBytes<P>],
    messages: &[Vec<u8>],
    proof: &[u8],
) -> Result<(OpeningLedger, AggregateVerifyMetrics), Error> {
    let total_start = std::time::Instant::now();
    let (_, records) = wire::peek_pcs_proof_header(P::DEGREE_ID, proof)?;
    if public_keys.len() != records {
        return Err(StatementMismatch::RecordCount {
            expected: public_keys.len(),
            actual: records,
        }
        .into());
    }
    if records != setup.records {
        return Err(UnsupportedBatch::SetupSize {
            expected: setup.records,
            actual: records,
        }
        .into());
    }

    let mut decode_ns = 0;
    let decoded = aerie_falcon_statement::staged!(
        "v1.kestrel.verify.decode",
        decode_ns,
        wire::decode_external_pcs_proof(P::DEGREE_ID, setup.commitment_wire_bytes(), proof)?
    );

    let mut hashed_keys_ns = 0;
    let hpk = aerie_falcon_statement::staged!(
        "v1.kestrel.verify.hashed_keys",
        hashed_keys_ns,
        hashed_keys(public_keys)
    );

    let mut binding_ns = 0;
    let binding = aerie_falcon_statement::staged!(
        "v1.kestrel.verify.binding",
        binding_ns,
        public_records_binding_from_view(&hpk, decoded.salts.view(), messages)?
    );

    let target_inputs = match decoded.salts.view() {
        SaltView::Common(salt) => PrehashedHashToPointBatch::new_common(&hpk, salt, messages),
        SaltView::PerRecord(salts) => PrehashedHashToPointBatch::new(&hpk, salts, messages),
    }
    .map_err(|_| Error::StatementMismatch(StatementMismatch::PublicInputShape))?;

    let public: PublicInputs<'_, i16> = PublicInputs {
        degree: P::DEGREE_ID,
        records,
        salt_mode: decoded.salts.view().mode(),
        public_records: &binding,
        h: P::ring_keys(public_keys),
        t: PublicTargets::SourceBound(target_inputs),
    };

    let inst = instance::record(
        &setup.manifest,
        public.salt_mode,
        public.public_records,
        kestrel_instance_digests(&setup.params),
    )?;
    let mut bound = VerifierProtocolTranscript::new(&setup.manifest, &inst, &decoded.piop_work)?;
    let comm_slots = kestrel_commitment_slots(&decoded.commitment_bytes);
    for (slot, desc) in setup.manifest.groups().iter().enumerate() {
        bound.absorb_group_commitment(desc.role, &comm_slots[slot])?;
    }
    let seed = bound.derive_projection_seed()?;
    let mut transcript = bound.finish()?;

    let mut stage_verify_inclusive_ns: u128 = 0;
    let mut target_evaluation_ns: u128 = 0;
    let ledger = aerie_falcon_statement::staged!("v1.kestrel.stages.verify", stage_verify_inclusive_ns, {
        if !projection::check_outputs(P::DEGREE_ID, &decoded.projection_outputs) {
            return Err(Error::ProofRejected {
                stage: RejectionStage::Stage1,
            });
        }
        let first = stage1::verify(
            P::DEGREE_ID,
            setup.padded_rows,
            records,
            &seed,
            &decoded.projection_outputs,
            &decoded.stage1,
            &mut transcript,
        )?;
        let second = stage2::verify(
            P::DEGREE_ID,
            setup.padded_rows,
            &first,
            &decoded.stage2,
            &mut transcript,
        )?;
        let third = stage3::verify(
            setup.padded_rows,
            &public,
            &first,
            &second,
            &decoded.stage3,
            &mut transcript,
            &mut target_evaluation_ns,
        )?;
        opening_ledger(P::DEGREE_ID, &third)
    });

    let stage_verify_ns = stage_verify_inclusive_ns.saturating_sub(target_evaluation_ns);
    let pcs_session = transcript.pcs_session()?;
    transcript.ensure_complete()?;

    // Verify Kestrel commitment + alignment sumcheck + Kestrel PCS opening
    let mut pcs_verify_ns = 0;
    aerie_falcon_statement::staged!("v1.kestrel.pcs.verify", pcs_verify_ns, {
        let root = Q64SisNode::from_bytes(&decoded.commitment_bytes, setup.params.commit_kappa())
            .map_err(|_| Error::MalformedProof(MalformedProof::CommitmentShape))?;
        let comm = KestrelCommitment { root };

        let log_d = P::DEGREE_ID.logn();
        let align_rounds = log_d + 3;
        let mut rdr = ByteReader::new(&decoded.pcs);
        let align_sc = AlignSumcheckProof::read_from(&mut rdr, align_rounds)
            .map_err(|_| Error::MalformedProof(MalformedProof::NonCanonicalEncoding))?;
        let kestrel_proof = KestrelProof::read_body(&mut rdr, &setup.params)
            .map_err(|_| Error::MalformedProof(MalformedProof::NonCanonicalEncoding))?;
        rdr.finish()
            .map_err(|_| Error::MalformedProof(MalformedProof::NonCanonicalEncoding))?;

        let mut tr = Transcript::new(b"aerie_kestrel_align");
        tr.absorb_bytes(b"session", &pcs_session);
        tr.absorb_bytes(b"comm", &decoded.commitment_bytes);
        let alphas_vec = challenge_q64_ext_vec(&mut tr, b"ak_alpha", 9);
        let alphas: [Q64Ext; 9] = alphas_vec.try_into().expect("9 alphas");

        let point_q64: Vec<Q64Ext> = ledger.groups[0]
            .point
            .iter()
            .map(|&x| to_q64_ext(x))
            .collect();
        let r_coef = &point_q64[..log_d];
        let r_sig = &point_q64[log_d..];
        let vals = extract_ledger_values_q64(&ledger);

        let mut init_claim = Q64ExtAcc::ZERO;
        for k in 0..9 {
            init_claim.add_mul(alphas[k], vals[k]);
        }
        let (r_jb_lsb, align_final) =
            verify_align_rounds(&align_sc.rounds, init_claim.finalize(), &mut tr);
        let r_j = &r_jb_lsb[..log_d];
        let r_b = &r_jb_lsb[log_d..];
        let u_eval = eval_align_weights_at(r_coef, &alphas, r_j, r_b);
        if u_eval.mul(align_sc.final_w) != align_final {
            return Err(Error::ProofRejected {
                stage: RejectionStage::PcsOpening,
            });
        }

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

        let cfg = current_kestrel_config();
        verify_with_seed(
            &setup.params,
            &comm,
            &r_full,
            align_sc.final_w,
            &kestrel_proof,
            &bridge_seed,
            &cfg,
        )
        .map_err(|_| Error::ProofRejected {
            stage: RejectionStage::PcsOpening,
        })?;
    });

    let hash_to_point_ns = hashed_keys_ns.saturating_add(target_evaluation_ns);
    let metrics = AggregateVerifyMetrics {
        total_ns: total_start.elapsed().as_nanos(),
        decode_ns,
        hashed_keys_ns,
        hash_to_point_ns,
        target_evaluation_ns,
        binding_ns,
        stage_verify_ns,
        pcs_verify_ns,
    };
    Ok((ledger, metrics))
}
