//! Reproducible public-interface consumer example for FrankenOS UCR-38
//! (`frankentorch-fos-ucr-38-yi6`).
//!
//! Uses ONLY public `ft_api` exports to verify:
//! 1. G4 shared encoder isolated vs batched bit-exact parity across a page boundary.
//! 2. Authority / generation / numeric-route cache miss enforcement.
//! 3. G5 contiguous vs ragged-paged causal attention across varied batch neighbors,
//!    varied page sizes, and caller-private continuations (bit-exact parity).
//! 4. Delayed completion fences, allocation byte accounting, budget refusals,
//!    and a cancellation/reset trace distinguishing logical release from physical reuse.
//!
//! Pass `--failing-control` to inject an intentional 1-ULP / physical-order
//! divergence on the G5 paged-attention parity check, emitting `FIRST_DIVERGENCE:`
//! and exiting non-zero.

#![forbid(unsafe_code)]

use std::process::ExitCode;

use ft_api::FrankenTorchSession;
use ft_api::shared_inference::{
    AttentionMaskMode, GenerationId, ImmutableAttentionPage, LookupMissReason, ModelId,
    NumericRouteSpec, PagedAttentionBatchItem, PoolBudget, PoolTraceEvent,
    PrivateContinuationState, Sha256Hasher, SharedInferencePool, SharedPrefixKey,
    SharedStorageError, SharingAuthority, dense_tensor_from_f32, first_bit_divergence_f32,
    sha256_bytes, sha256_dense_tensor, sha256_f32_bits,
};
use ft_core::ExecutionMode;

fn det_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            #[allow(clippy::cast_precision_loss)]
            let out = ((v >> 40) as i32 as f32) / 3_500_000.0_f32 - 2.25_f32;
            out
        })
        .collect()
}

fn hex_preview_f32(vals: &[f32], n: usize) -> String {
    vals.iter()
        .take(n)
        .map(|v| format!("0x{:08x}", v.to_bits()))
        .collect::<Vec<_>>()
        .join(",")
}

fn main() -> ExitCode {
    let failing_control = std::env::args().any(|a| a == "--failing-control");

    let mut passed = 0usize;
    let mut failed = 0usize;
    let unrun = 0usize;

    let route = NumericRouteSpec::f32_accum_f64(7, 4, 6);
    let route_alt = NumericRouteSpec::f32_accum_f64(11, 4, 6);
    let g4_model = ModelId::new("g4-shared-encoder", sha256_bytes(b"ucr38-g4-weights-v1"));
    let g5_model = ModelId::new("g5-text-decoder", sha256_bytes(b"ucr38-g5-weights-v1"));
    let auth_a = SharingAuthority::new("tenant-alpha", "ucr38", "cap-a");
    let auth_b = SharingAuthority::new("tenant-beta", "ucr38", "cap-b");

    // Pinned fixture inputs.
    let (enc_seq, enc_k, enc_n) = (11, 19, 13);
    let enc_x = det_f32(enc_seq * enc_k, 1001);
    let enc_w = det_f32(enc_k * enc_n, 2002);

    let (num_heads, seq_q, prefix_tokens, cont_tokens, d_k, d_v) = (3, 4, 13, 4, 11, 9);
    let total_seq_k = prefix_tokens + cont_tokens;
    let q_a = det_f32(num_heads * seq_q * d_k, 501);
    let prefix_k = det_f32(num_heads * prefix_tokens * d_k, 502);
    let prefix_v = det_f32(num_heads * prefix_tokens * d_v, 503);
    let priv_k_a = det_f32(num_heads * cont_tokens * d_k, 504);
    let priv_v_a = det_f32(num_heads * cont_tokens * d_v, 505);
    let priv_k_b = det_f32(num_heads * cont_tokens * d_k, 604);
    let priv_v_b = det_f32(num_heads * cont_tokens * d_v, 605);

    let mut fixture_hasher = Sha256Hasher::new();
    fixture_hasher.update(b"ucr38:consumer-fixture:v1:");
    fixture_hasher.update(route.route_digest().as_bytes());
    fixture_hasher.update(sha256_f32_bits(&enc_x).as_bytes());
    fixture_hasher.update(sha256_f32_bits(&enc_w).as_bytes());
    fixture_hasher.update(sha256_f32_bits(&q_a).as_bytes());
    fixture_hasher.update(sha256_f32_bits(&prefix_k).as_bytes());
    fixture_hasher.update(sha256_f32_bits(&prefix_v).as_bytes());
    fixture_hasher.update(sha256_f32_bits(&priv_k_a).as_bytes());
    fixture_hasher.update(sha256_f32_bits(&priv_v_a).as_bytes());
    fixture_hasher.update(sha256_f32_bits(&priv_k_b).as_bytes());
    fixture_hasher.update(sha256_f32_bits(&priv_v_b).as_bytes());
    let fixture_digest = fixture_hasher.finalize();

    println!("=== FRANKENOS UCR-38 SHARED INFERENCE CONSUMER ===");
    println!("TARGET={}-{}", std::env::consts::ARCH, std::env::consts::OS);
    println!("FEATURES=default");
    println!("ROUTE_ID={}", route.route_id);
    println!("ROUTE_DIGEST={}", route.route_digest());
    println!("FIXTURE_DIGEST={fixture_digest}");
    println!("FAILING_CONTROL={failing_control}");

    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

    // ── Case 1: G4 Encoder isolated vs batched bit-exact parity + authority/gen/route misses ──
    let enc_pool = SharedInferencePool::new(PoolBudget::new(64 * 1024, 8));
    let x_node = session
        .tensor_variable_f32(enc_x.clone(), vec![enc_seq, enc_k], false)
        .expect("enc_x");
    let w_node = session
        .tensor_variable_f32(enc_w.clone(), vec![enc_k, enc_n], false)
        .expect("enc_w");
    let enc_key = SharedPrefixKey::for_encoder_state(
        sha256_dense_tensor(&session.tensor_snapshot(x_node).expect("snap")).expect("digest"),
        g4_model,
        auth_a.clone(),
        GenerationId(1),
        &route,
        enc_seq,
    );
    let enc_first = session
        .encode_or_reuse_shared_state(&enc_pool, enc_key.clone(), x_node, w_node, &route, None)
        .expect("encode publish");
    let enc_hit = session
        .encode_or_reuse_shared_state(&enc_pool, enc_key.clone(), x_node, w_node, &route, None)
        .expect("encode hit");
    let enc_iso = enc_first
        .lease
        .as_encoder_state()
        .expect("encoder state")
        .hidden_states()
        .contiguous_values_f32()
        .expect("f32")
        .to_vec();

    let mut bx = Vec::with_capacity(3 * enc_x.len());
    let mut bw = Vec::with_capacity(3 * enc_w.len());
    bx.extend(vec![1e15_f32; enc_x.len()]);
    bw.extend(vec![-1e15_f32; enc_w.len()]);
    bx.extend_from_slice(&enc_x);
    bw.extend_from_slice(&enc_w);
    bx.extend(vec![f32::NAN; enc_x.len()]);
    bw.extend(vec![f32::INFINITY; enc_w.len()]);
    let bx_n = session
        .tensor_variable_f32(bx, vec![3, enc_seq, enc_k], false)
        .expect("bx");
    let bw_n = session
        .tensor_variable_f32(bw, vec![3, enc_k, enc_n], false)
        .expect("bw");
    let enc_batched_node = session
        .tensor_deterministic_matmul(bx_n, bw_n, &route, None)
        .expect("batched matmul");
    let enc_batched = session
        .tensor_values_f32(enc_batched_node)
        .expect("batched vals");
    let enc_obs = &enc_batched[enc_seq * enc_n..2 * enc_seq * enc_n];
    let g4_div = first_bit_divergence_f32(&enc_iso, enc_obs);
    println!(
        "PARITY_VECTOR[g4_encoder_iso_vs_batched]: expected_sha256={} observed_sha256={} first8=[{}]",
        sha256_f32_bits(&enc_iso),
        sha256_f32_bits(enc_obs),
        hex_preview_f32(&enc_iso, 8)
    );
    if !enc_first.cache_hit && enc_hit.cache_hit && g4_div.is_none() {
        passed += 1;
        println!("CASE[g4_encoder_iso_vs_batched]=PASS");
    } else {
        failed += 1;
        println!("CASE[g4_encoder_iso_vs_batched]=FAIL");
    }

    // ── Case 2: Authority, Generation, Route miss isolation ──
    let mut k_auth = enc_key.clone();
    k_auth.sharing_authority = auth_b;
    let mut k_gen = enc_key.clone();
    k_gen.generation = GenerationId(2);
    let mut k_route = enc_key.clone();
    k_route.numeric_route_digest = route_alt.route_digest();
    let miss_auth = enc_pool.lookup(&k_auth).err();
    let miss_gen = enc_pool.lookup(&k_gen).err();
    let miss_route = enc_pool.lookup(&k_route).err();
    if miss_auth == Some(LookupMissReason::AuthorityMismatch)
        && miss_gen == Some(LookupMissReason::GenerationMismatch)
        && miss_route == Some(LookupMissReason::RouteMismatch)
    {
        passed += 1;
        println!("CASE[key_isolation_authority_gen_route]=PASS");
    } else {
        failed += 1;
        println!(
            "CASE[key_isolation_authority_gen_route]=FAIL auth={miss_auth:?} gen={miss_gen:?} route={miss_route:?}"
        );
    }

    // ── Case 3: G5 Contiguous vs ragged-paged causal attention with varied neighbors & private continuations ──
    let assemble = |pk: &[f32], pv: &[f32], ck: &[f32], cv: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut fk = Vec::with_capacity(num_heads * total_seq_k * d_k);
        let mut fv = Vec::with_capacity(num_heads * total_seq_k * d_v);
        for h in 0..num_heads {
            fk.extend_from_slice(&pk[h * prefix_tokens * d_k..(h + 1) * prefix_tokens * d_k]);
            fk.extend_from_slice(&ck[h * cont_tokens * d_k..(h + 1) * cont_tokens * d_k]);
            fv.extend_from_slice(&pv[h * prefix_tokens * d_v..(h + 1) * prefix_tokens * d_v]);
            fv.extend_from_slice(&cv[h * cont_tokens * d_v..(h + 1) * cont_tokens * d_v]);
        }
        (fk, fv)
    };
    let (full_k_a, full_v_a) = assemble(&prefix_k, &prefix_v, &priv_k_a, &priv_v_a);
    let (full_k_b, full_v_b) = assemble(&prefix_k, &prefix_v, &priv_k_b, &priv_v_b);
    let scale = 1.0_f64 / (d_k as f64).sqrt();
    let mask_mode = AttentionMaskMode::Causal {
        query_offset: prefix_tokens,
    };

    let q_node = session
        .tensor_variable_f32(q_a.clone(), vec![1, num_heads, seq_q, d_k], false)
        .expect("q_a");
    let ka_node = session
        .tensor_variable_f32(
            full_k_a.clone(),
            vec![1, num_heads, total_seq_k, d_k],
            false,
        )
        .expect("k_a");
    let va_node = session
        .tensor_variable_f32(
            full_v_a.clone(),
            vec![1, num_heads, total_seq_k, d_v],
            false,
        )
        .expect("v_a");
    let contig_a_node = session
        .tensor_deterministic_attention_contiguous(
            q_node, ka_node, va_node, scale, mask_mode, &route, None,
        )
        .expect("contig_a");
    let contig_a = session
        .tensor_values_f32(contig_a_node)
        .expect("contig_a vals");

    let kb_node = session
        .tensor_variable_f32(full_k_b, vec![1, num_heads, total_seq_k, d_k], false)
        .expect("k_b");
    let vb_node = session
        .tensor_variable_f32(full_v_b, vec![1, num_heads, total_seq_k, d_v], false)
        .expect("v_b");
    let contig_b_node = session
        .tensor_deterministic_attention_contiguous(
            q_node, kb_node, vb_node, scale, mask_mode, &route, None,
        )
        .expect("contig_b");
    let contig_b = session
        .tensor_values_f32(contig_b_node)
        .expect("contig_b vals");

    // Publish shared 13-token prefix in ragged physical pages [3, 5, 2, 3] (misaligned with kv_tile=6).
    let partition = [3usize, 5, 2, 3];
    let total_prefix_bytes = num_heads * prefix_tokens * (d_k + d_v) * std::mem::size_of::<f32>();
    // Tight budget = exact bytes of the 4 pages so reuse MUST wait for fence resolution!
    let kv_pool = SharedInferencePool::new(PoolBudget::new(total_prefix_bytes, 4));
    let mut leases = Vec::new();
    let mut offset = 0usize;
    for (pidx, &ptoks) in partition.iter().enumerate() {
        let mut pk = Vec::with_capacity(num_heads * ptoks * d_k);
        let mut pv = Vec::with_capacity(num_heads * ptoks * d_v);
        for h in 0..num_heads {
            for t in 0..ptoks {
                let g = offset + t;
                let kb = (h * prefix_tokens + g) * d_k;
                let vb = (h * prefix_tokens + g) * d_v;
                pk.extend_from_slice(&prefix_k[kb..kb + d_k]);
                pv.extend_from_slice(&prefix_v[vb..vb + d_v]);
            }
        }
        let kt = dense_tensor_from_f32(pk, vec![num_heads, ptoks, d_k]).expect("kt");
        let vt = dense_tensor_from_f32(pv, vec![num_heads, ptoks, d_v]).expect("vt");
        let key = SharedPrefixKey::for_attention_page(
            sha256_bytes(format!("g5-prefix-page-{pidx}").as_bytes()),
            g5_model.clone(),
            auth_a.clone(),
            GenerationId(1),
            &route,
            pidx as u32,
            offset,
            offset + ptoks,
        );
        leases.push(
            kv_pool
                .publish_attention_page(key, kt, vt, None)
                .expect("publish page"),
        );
        offset += ptoks;
    }

    let priv_a = PrivateContinuationState::new(
        auth_a.clone(),
        10,
        prefix_tokens,
        dense_tensor_from_f32(priv_k_a, vec![num_heads, cont_tokens, d_k]).expect("pk_a"),
        dense_tensor_from_f32(priv_v_a, vec![num_heads, cont_tokens, d_v]).expect("pv_a"),
    )
    .expect("priv_a");
    let priv_b = PrivateContinuationState::new(
        auth_a.clone(),
        20,
        prefix_tokens,
        dense_tensor_from_f32(priv_k_b, vec![num_heads, cont_tokens, d_k]).expect("pk_b"),
        dense_tensor_from_f32(priv_v_b, vec![num_heads, cont_tokens, d_v]).expect("pv_b"),
    )
    .expect("priv_b");

    let page_refs: Vec<&ImmutableAttentionPage> = leases
        .iter()
        .map(|l| l.as_attention_page().expect("page"))
        .collect();
    let mut bq = Vec::with_capacity(2 * q_a.len());
    bq.extend_from_slice(&q_a);
    bq.extend_from_slice(&q_a);
    let bq_node = session
        .tensor_variable_f32(bq, vec![2, num_heads, seq_q, d_k], false)
        .expect("bq");
    let items = vec![
        PagedAttentionBatchItem {
            pages: &page_refs,
            private_continuation: Some(&priv_a),
            caller_authority: &auth_a,
            caller_session_id: 10,
        },
        PagedAttentionBatchItem {
            pages: &page_refs,
            private_continuation: Some(&priv_b),
            caller_authority: &auth_a,
            caller_session_id: 20,
        },
    ];
    let paged_node = session
        .tensor_deterministic_attention_paged(bq_node, &items, d_v, scale, mask_mode, &route, None)
        .expect("paged attn");
    let paged_out = session.tensor_values_f32(paged_node).expect("paged vals");
    let item_len = num_heads * seq_q * d_v;
    let mut obs_a = paged_out[0..item_len].to_vec();
    let obs_b = &paged_out[item_len..2 * item_len];

    if failing_control {
        // Intentional negative control: perturb element 3 by 1 ULP to simulate a
        // non-page-invariant reduction drift and verify the harness catches it.
        obs_a[3] = f32::from_bits(obs_a[3].to_bits() ^ 1);
    }

    println!(
        "PARITY_VECTOR[g5_contiguous_vs_paged_caller_a]: expected_sha256={} observed_sha256={} first8=[{}]",
        sha256_f32_bits(&contig_a),
        sha256_f32_bits(&obs_a),
        hex_preview_f32(&obs_a, 8)
    );
    println!(
        "PARITY_VECTOR[g5_contiguous_vs_paged_caller_b]: expected_sha256={} observed_sha256={} first8=[{}]",
        sha256_f32_bits(&contig_b),
        sha256_f32_bits(obs_b),
        hex_preview_f32(obs_b, 8)
    );

    match (
        first_bit_divergence_f32(&contig_a, &obs_a),
        first_bit_divergence_f32(&contig_b, obs_b),
    ) {
        (None, None) => {
            passed += 1;
            println!("CASE[g5_contiguous_vs_paged_parity]=PASS");
        }
        (Some(div), _) => {
            failed += 1;
            println!("FIRST_DIVERGENCE: case=g5_contiguous_vs_paged_caller_a {div}");
            println!("CASE[g5_contiguous_vs_paged_parity]=FAIL");
        }
        (None, Some(div)) => {
            failed += 1;
            println!("FIRST_DIVERGENCE: case=g5_contiguous_vs_paged_caller_b {div}");
            println!("CASE[g5_contiguous_vs_paged_parity]=FAIL");
        }
    }

    // ── Case 4: Delayed completion fence + cancellation/reset trace distinguishing logical release from physical reuse ──
    let pinned_slot = leases[1].slot_id();
    let f1 = kv_pool
        .attach_fence(pinned_slot, "delayed-attention-read-1")
        .expect("fence1");
    let f2 = kv_pool
        .attach_fence(pinned_slot, "delayed-attention-read-2")
        .expect("fence2");

    // Drop all reader leases EXCEPT leases[1], then cancel_and_reset!
    let lease_pinned = leases.remove(1);
    drop(leases);
    let reset = kv_pool.cancel_and_reset("consumer-generation-reset");
    let acct_post_reset = kv_pool.accounting();

    // Re-occupy the 3 unfenced slots (sizes 3, 2, 3), then attempt to reuse the 5-token fenced slot.
    let mut refill_leases = Vec::new();
    for (idx, ptoks) in [(0u32, 3usize), (2u32, 2usize), (3u32, 3usize)] {
        let kt = dense_tensor_from_f32(
            vec![0.5; num_heads * ptoks * d_k],
            vec![num_heads, ptoks, d_k],
        )
        .expect("kt");
        let vt = dense_tensor_from_f32(
            vec![0.5; num_heads * ptoks * d_v],
            vec![num_heads, ptoks, d_v],
        )
        .expect("vt");
        let key = SharedPrefixKey::for_attention_page(
            sha256_bytes(format!("gen2-page-{idx}").as_bytes()),
            g5_model.clone(),
            auth_a.clone(),
            GenerationId(2),
            &route,
            idx,
            0,
            ptoks,
        );
        refill_leases.push(
            kv_pool
                .publish_attention_page(key, kt, vt, None)
                .expect("refill unfenced"),
        );
    }

    let key_reuse = SharedPrefixKey::for_attention_page(
        sha256_bytes(b"gen2-page-reusing-pinned"),
        g5_model,
        auth_a,
        GenerationId(2),
        &route,
        1,
        0,
        5,
    );
    let kt5 = dense_tensor_from_f32(vec![0.25; num_heads * 5 * d_k], vec![num_heads, 5, d_k])
        .expect("kt5");
    let vt5 = dense_tensor_from_f32(vec![0.25; num_heads * 5 * d_v], vec![num_heads, 5, d_v])
        .expect("vt5");

    // Must fail while reader lease is still held.
    let blocked_with_reader = matches!(
        kv_pool.publish_attention_page(key_reuse.clone(), kt5.clone(), vt5.clone(), None),
        Err(SharedStorageError::BudgetExceeded { .. }
            | SharedStorageError::SlotLimitExceeded { .. })
    );
    drop(lease_pinned);
    // Must still fail while fence f1 and f2 remain pending.
    let blocked_with_fences = kv_pool
        .publish_attention_page(key_reuse.clone(), kt5.clone(), vt5.clone(), None)
        .is_err();
    let res1 = kv_pool.resolve_fence(f1).expect("resolve f1");
    let blocked_after_f1 = kv_pool
        .publish_attention_page(key_reuse.clone(), kt5.clone(), vt5.clone(), None)
        .is_err();
    let res2 = kv_pool.resolve_fence(f2).expect("resolve f2");
    let reused = kv_pool
        .publish_attention_page(key_reuse, kt5, vt5, None)
        .expect("reuse after last fence");
    let final_acct = kv_pool.accounting();

    println!(
        "ACCOUNTING_POST_RESET: live_bytes={} retired_pending_bytes={} free_reusable_bytes={} logically_released={} still_pinned={}",
        acct_post_reset.live_bytes,
        acct_post_reset.retired_pending_bytes,
        acct_post_reset.free_reusable_bytes,
        reset.logically_released_slots,
        reset.still_pinned_by_readers_or_fences
    );
    println!(
        "ACCOUNTING_FINAL: live_bytes={} retired_pending_bytes={} free_reusable_bytes={} peak_allocated_bytes={} total_allocations={} physical_reuses={} budget_refusals={}",
        final_acct.live_bytes,
        final_acct.retired_pending_bytes,
        final_acct.free_reusable_bytes,
        final_acct.peak_allocated_bytes,
        final_acct.total_physical_allocations,
        final_acct.total_physical_reuses,
        final_acct.budget_refusals
    );
    println!("TRACE_PINNED_SLOT[slot={}]:", pinned_slot.0);
    for event in kv_pool.trace() {
        match event {
            PoolTraceEvent::LogicalRelease {
                seq,
                slot_id,
                active_readers,
                pending_fences,
                ..
            } if slot_id == pinned_slot => println!(
                "  seq={seq} LogicalRelease slot={} active_readers={active_readers} pending_fences={pending_fences}",
                slot_id.0
            ),
            PoolTraceEvent::LeaseReleased {
                seq,
                slot_id,
                active_readers,
            } if slot_id == pinned_slot => println!(
                "  seq={seq} LeaseReleased slot={} active_readers={active_readers}",
                slot_id.0
            ),
            PoolTraceEvent::FenceResolved {
                seq,
                slot_id,
                fence_id,
                pending_fences,
            } if slot_id == pinned_slot => println!(
                "  seq={seq} FenceResolved slot={} fence={} remaining_fences={pending_fences}",
                slot_id.0, fence_id.0
            ),
            PoolTraceEvent::PhysicalReclaimReady {
                seq,
                slot_id,
                bytes,
            } if slot_id == pinned_slot => println!(
                "  seq={seq} PhysicalReclaimReady slot={} bytes={bytes}",
                slot_id.0
            ),
            PoolTraceEvent::PhysicalReuse {
                seq,
                slot_id,
                prev_epoch,
                new_epoch,
                bytes,
            } if slot_id == pinned_slot => println!(
                "  seq={seq} PhysicalReuse slot={} epoch={prev_epoch}->{new_epoch} bytes={bytes}",
                slot_id.0
            ),
            _ => {}
        }
    }

    if blocked_with_reader
        && blocked_with_fences
        && !res1.physically_reclaimed
        && blocked_after_f1
        && res2.physically_reclaimed
        && reused.slot_id() == pinned_slot
        && reused.reuse_epoch() == 2
        && final_acct.peak_allocated_bytes == total_prefix_bytes
    {
        passed += 1;
        println!("CASE[fenced_reuse_and_accounting]=PASS");
    } else {
        failed += 1;
        println!("CASE[fenced_reuse_and_accounting]=FAIL");
    }

    drop(refill_leases);
    drop(reused);
    println!("COUNTS: passed={passed} failed={failed} unrun={unrun}");
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
