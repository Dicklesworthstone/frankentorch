//! Integration tests for FrankenOS UCR-38 (`frankentorch-fos-ucr-38-yi6`):
//! deterministic batch- and page-invariant reductions, versioned immutable
//! encoder-state & KV-page storage, typed prefix keys, private continuation
//! isolation, allocation accounting, cooperative cancellation, and completion
//! fences.

#![forbid(unsafe_code)]

use ft_api::FrankenTorchSession;
use ft_api::shared_inference::{
    AttentionMaskMode, CancellationToken, GenerationId, ImmutableAttentionPage, LookupMissReason,
    ModelId, NumericRouteSpec, PagedAttentionBatchItem, PoolBudget, PoolTraceEvent,
    PrivateContinuationState, SHARED_INFERENCE_INTERFACE_VERSION, SharedInferencePool,
    SharedPrefixKey, SharedStorageError, SharingAuthority, SlotLifecycleState,
    dense_tensor_from_f32, first_bit_divergence_f32, first_bit_divergence_f64, sha256_bytes,
    sha256_dense_tensor, sha256_f32_bits, sha256_f64_bits,
};
use ft_core::{DType, ExecutionMode};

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

fn det_f64(len: usize, seed: u64) -> Vec<f64> {
    let mut x = seed.wrapping_add(0xd1b5_4a32_d192_ed03);
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            #[allow(clippy::cast_precision_loss)]
            let out = ((v >> 11) as f64) / ((1u64 << 53) as f64) * 4.0 - 2.0;
            out
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn publish_partitioned_f32_pages(
    pool: &SharedInferencePool,
    k_flat: &[f32],
    v_flat: &[f32],
    num_heads: usize,
    total_seq_k: usize,
    prefix_tokens: usize,
    d_k: usize,
    d_v: usize,
    partition: &[usize],
    model: &ModelId,
    auth: &SharingAuthority,
    generation: GenerationId,
    route: &NumericRouteSpec,
    prefix_tag: &str,
) -> Vec<ft_api::shared_inference::SharedStateLease> {
    let mut leases = Vec::with_capacity(partition.len());
    let mut offset = 0usize;
    for (pidx, &ptoks) in partition.iter().enumerate() {
        let mut pk = Vec::with_capacity(num_heads * ptoks * d_k);
        let mut pv = Vec::with_capacity(num_heads * ptoks * d_v);
        for h in 0..num_heads {
            for t in 0..ptoks {
                let g = offset + t;
                let kbase = (h * total_seq_k + g) * d_k;
                let vbase = (h * total_seq_k + g) * d_v;
                pk.extend_from_slice(&k_flat[kbase..kbase + d_k]);
                pv.extend_from_slice(&v_flat[vbase..vbase + d_v]);
            }
        }
        let k_tensor = dense_tensor_from_f32(pk, vec![num_heads, ptoks, d_k]).unwrap();
        let v_tensor = dense_tensor_from_f32(pv, vec![num_heads, ptoks, d_v]).unwrap();
        let mut digest_input = Vec::new();
        digest_input.extend_from_slice(prefix_tag.as_bytes());
        digest_input.extend_from_slice(sha256_dense_tensor(&k_tensor).unwrap().as_bytes());
        digest_input.extend_from_slice(sha256_dense_tensor(&v_tensor).unwrap().as_bytes());
        let key = SharedPrefixKey::for_attention_page(
            sha256_bytes(&digest_input),
            model.clone(),
            auth.clone(),
            generation,
            route,
            pidx as u32,
            offset,
            offset + ptoks,
        );
        let lease = pool
            .publish_attention_page(key, k_tensor, v_tensor, None)
            .unwrap();
        leases.push(lease);
        offset += ptoks;
    }
    assert_eq!(offset, prefix_tokens);
    leases
}

#[allow(clippy::too_many_arguments)]
fn build_private_f32_continuation(
    k_flat: &[f32],
    v_flat: &[f32],
    num_heads: usize,
    total_seq_k: usize,
    prefix_tokens: usize,
    d_k: usize,
    d_v: usize,
    auth: SharingAuthority,
    caller_session_id: u64,
) -> PrivateContinuationState {
    let cont_tokens = total_seq_k - prefix_tokens;
    let mut ck = Vec::with_capacity(num_heads * cont_tokens * d_k);
    let mut cv = Vec::with_capacity(num_heads * cont_tokens * d_v);
    for h in 0..num_heads {
        for t in 0..cont_tokens {
            let g = prefix_tokens + t;
            let kbase = (h * total_seq_k + g) * d_k;
            let vbase = (h * total_seq_k + g) * d_v;
            ck.extend_from_slice(&k_flat[kbase..kbase + d_k]);
            cv.extend_from_slice(&v_flat[vbase..vbase + d_v]);
        }
    }
    PrivateContinuationState::new(
        auth,
        caller_session_id,
        prefix_tokens,
        dense_tensor_from_f32(ck, vec![num_heads, cont_tokens, d_k]).unwrap(),
        dense_tensor_from_f32(cv, vec![num_heads, cont_tokens, d_v]).unwrap(),
    )
    .unwrap()
}

#[test]
fn g4_isolated_vs_batched_encoder_across_page_boundary_bit_exact() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let model = ModelId::new("g4-shared-encoder", sha256_bytes(b"enc-weights-rev-1"));
    let auth = SharingAuthority::new("tenant-alpha", "g4-encoder", "cap-enc-01");
    let pool = SharedInferencePool::new(PoolBudget::new(1 << 20, 32));

    for (route_idx, route) in [
        NumericRouteSpec::f32_accum_f64(7, 4, 6),
        NumericRouteSpec::f32_accum_f32(7, 4, 6),
    ]
    .into_iter()
    .enumerate()
    {
        // Dimensions intentionally span multiple logical k_tiles (k=19, tile=7) and
        // cross a physical KV page boundary (seq_len=11, page boundary at 4/8).
        let (seq, d_in, d_out) = (11, 19, 13);
        let x0_vals = det_f32(seq * d_in, 1001);
        let w0_vals = det_f32(d_in * d_out, 2002);

        let x0 = s
            .tensor_variable_f32(x0_vals.clone(), vec![seq, d_in], false)
            .unwrap();
        let w0 = s
            .tensor_variable_f32(w0_vals.clone(), vec![d_in, d_out], false)
            .unwrap();

        let input_digest = sha256_dense_tensor(&s.tensor_snapshot(x0).unwrap()).unwrap();
        let key = SharedPrefixKey::for_encoder_state(
            input_digest,
            model.clone(),
            auth.clone(),
            GenerationId(1),
            &route,
            seq,
        );

        // First call computes & publishes immutable G4 encoder state (cold NotFound on
        // first route; RouteMismatch on second route because the same input/model/auth/gen
        // is already live under the first numeric route).
        let first = s
            .encode_or_reuse_shared_state(&pool, key.clone(), x0, w0, &route, None)
            .unwrap();
        assert!(!first.cache_hit);
        let expected_miss = if route_idx == 0 {
            LookupMissReason::NotFound
        } else {
            LookupMissReason::RouteMismatch
        };
        assert_eq!(first.prior_miss_reason, Some(expected_miss));
        assert_eq!(
            first.lease.as_encoder_state().unwrap().interface_version(),
            SHARED_INFERENCE_INTERFACE_VERSION
        );
        let isolated_out = first
            .lease
            .as_encoder_state()
            .unwrap()
            .hidden_states()
            .contiguous_values_f32()
            .unwrap()
            .to_vec();

        // Second call with identical key hits without recomputation.
        let second = s
            .encode_or_reuse_shared_state(&pool, key.clone(), x0, w0, &route, None)
            .unwrap();
        assert!(second.cache_hit);
        assert_eq!(second.lease.slot_id(), first.lease.slot_id());
        assert_eq!(second.lease.reuse_epoch(), first.lease.reuse_epoch());

        // Compare against batched [B=4, seq, d_in] @ [B=4, d_in, d_out] where
        // batch item 2 is x0 @ w0 and neighbors carry extreme / NaN / opposite values.
        let mut bx = Vec::with_capacity(4 * seq * d_in);
        let mut bw = Vec::with_capacity(4 * d_in * d_out);
        bx.extend(vec![1e18_f32; seq * d_in]);
        bw.extend(vec![-1e18_f32; d_in * d_out]);
        bx.extend(vec![f32::NAN; seq * d_in]);
        bw.extend(vec![f32::NEG_INFINITY; d_in * d_out]);
        bx.extend_from_slice(&x0_vals);
        bw.extend_from_slice(&w0_vals);
        bx.extend(det_f32(seq * d_in, 9999));
        bw.extend(det_f32(d_in * d_out, 8888));

        let bx_node = s
            .tensor_variable_f32(bx, vec![4, seq, d_in], false)
            .unwrap();
        let bw_node = s
            .tensor_variable_f32(bw, vec![4, d_in, d_out], false)
            .unwrap();
        let batched_node = s
            .tensor_deterministic_matmul(bx_node, bw_node, &route, None)
            .unwrap();
        assert_eq!(s.tensor_dtype(batched_node).unwrap(), DType::F32);
        assert!(!s.tensor_requires_grad(batched_node).unwrap());
        let batched_vals = s.tensor_values_f32(batched_node).unwrap();
        let item2 = &batched_vals[2 * seq * d_out..3 * seq * d_out];

        assert_eq!(
            first_bit_divergence_f32(&isolated_out, item2),
            None,
            "isolated vs batched encoder projection diverged for route {}",
            route.route_id
        );
        assert_eq!(sha256_f32_bits(&isolated_out), sha256_f32_bits(item2));
    }

    // Also verify F64 route isolated vs batched bit-exactness.
    let route_f64 = NumericRouteSpec::f64_accum_f64(5, 4, 6);
    let (seq, d_in, d_out) = (9, 17, 7);
    let x0_f64 = det_f64(seq * d_in, 303);
    let w0_f64 = det_f64(d_in * d_out, 404);
    let x_iso = s
        .tensor_variable(x0_f64.clone(), vec![seq, d_in], false)
        .unwrap();
    let w_iso = s
        .tensor_variable(w0_f64.clone(), vec![d_in, d_out], false)
        .unwrap();
    let iso_node = s
        .tensor_deterministic_matmul(x_iso, w_iso, &route_f64, None)
        .unwrap();
    let iso_out = s.tensor_values(iso_node).unwrap();

    let mut bx = Vec::new();
    let mut bw = Vec::new();
    bx.extend(vec![f64::NAN; seq * d_in]);
    bw.extend(vec![f64::INFINITY; d_in * d_out]);
    bx.extend_from_slice(&x0_f64);
    bw.extend_from_slice(&w0_f64);
    let bx_n = s.tensor_variable(bx, vec![2, seq, d_in], false).unwrap();
    let bw_n = s.tensor_variable(bw, vec![2, d_in, d_out], false).unwrap();
    let batch_node = s
        .tensor_deterministic_matmul(bx_n, bw_n, &route_f64, None)
        .unwrap();
    let batch_out = s.tensor_values(batch_node).unwrap();
    assert_eq!(
        first_bit_divergence_f64(&iso_out, &batch_out[seq * d_out..2 * seq * d_out]),
        None
    );
    assert_eq!(
        sha256_f64_bits(&iso_out),
        sha256_f64_bits(&batch_out[seq * d_out..2 * seq * d_out])
    );
}

#[test]
fn authority_generation_route_model_and_input_key_isolation() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let pool = SharedInferencePool::new(PoolBudget::new(1 << 16, 16));
    let route_a = NumericRouteSpec::f32_accum_f64(16, 8, 16);
    let route_b = NumericRouteSpec::f32_accum_f64(8, 8, 16);
    let model_a = ModelId::new("g4-enc", sha256_bytes(b"weights-a"));
    let model_b = ModelId::new("g4-enc", sha256_bytes(b"weights-b"));
    let auth_a = SharingAuthority::new("tenant-a", "infer", "cap-1");
    let auth_b = SharingAuthority::new("tenant-b", "infer", "cap-1");
    let auth_a_scope2 = SharingAuthority::new("tenant-a", "eval", "cap-1");

    let x = s
        .tensor_variable_f32(det_f32(32, 7), vec![4, 8], false)
        .unwrap();
    let w = s
        .tensor_variable_f32(det_f32(32, 8), vec![8, 4], false)
        .unwrap();
    let digest = sha256_dense_tensor(&s.tensor_snapshot(x).unwrap()).unwrap();
    let base_key = SharedPrefixKey::for_encoder_state(
        digest,
        model_a.clone(),
        auth_a.clone(),
        GenerationId(1),
        &route_a,
        4,
    );

    let first = s
        .encode_or_reuse_shared_state(&pool, base_key.clone(), x, w, &route_a, None)
        .unwrap();
    assert!(!first.cache_hit);

    // Changing ONLY tenant -> AuthorityMismatch.
    let mut k_tenant = base_key.clone();
    k_tenant.sharing_authority = auth_b;
    assert_eq!(
        pool.lookup(&k_tenant).unwrap_err(),
        LookupMissReason::AuthorityMismatch
    );

    // Changing ONLY scope inside same tenant -> AuthorityMismatch.
    let mut k_scope = base_key.clone();
    k_scope.sharing_authority = auth_a_scope2;
    assert_eq!(
        pool.lookup(&k_scope).unwrap_err(),
        LookupMissReason::AuthorityMismatch
    );

    // Changing ONLY generation -> GenerationMismatch.
    let mut k_gen = base_key.clone();
    k_gen.generation = GenerationId(2);
    assert_eq!(
        pool.lookup(&k_gen).unwrap_err(),
        LookupMissReason::GenerationMismatch
    );

    // Changing ONLY numeric route -> RouteMismatch.
    let mut k_route = base_key.clone();
    k_route.numeric_route_digest = route_b.route_digest();
    assert_eq!(
        pool.lookup(&k_route).unwrap_err(),
        LookupMissReason::RouteMismatch
    );

    // Changing ONLY model weights digest -> ModelMismatch.
    let mut k_model = base_key.clone();
    k_model.model = model_b;
    assert_eq!(
        pool.lookup(&k_model).unwrap_err(),
        LookupMissReason::ModelMismatch
    );

    // Changing ONLY exact input digest -> InputDigestMismatch.
    let mut k_input = base_key.clone();
    k_input.exact_input_digest = sha256_bytes(b"one-bit-changed");
    assert_eq!(
        pool.lookup(&k_input).unwrap_err(),
        LookupMissReason::InputDigestMismatch
    );

    // Original key still hits cleanly.
    let hit = pool.lookup(&base_key).unwrap();
    assert_eq!(hit.slot_id(), first.lease.slot_id());
}

#[test]
fn g5_contiguous_vs_paged_attention_varied_pages_neighbors_and_private_continuation() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let route = NumericRouteSpec::f32_accum_f64(5, 3, 6);
    let model = ModelId::new("g5-text-decoder", sha256_bytes(b"dec-weights-rev-1"));
    let auth_a = SharingAuthority::new("tenant-a", "g5-decode", "cap-kv-a");
    let auth_b = SharingAuthority::new("tenant-b", "g5-decode", "cap-kv-b");

    // Shared prefix has 13 tokens; caller A appends 4 private continuation tokens (total 17);
    // caller B shares the exact same 13-token prefix under auth_a (different session) OR
    // has completely different private continuation tokens.
    let (num_heads, seq_q, prefix_tokens, cont_tokens, d_k, d_v) = (3, 4, 13, 4, 11, 9);
    let total_seq_k = prefix_tokens + cont_tokens;
    let scale = 1.0_f64 / (d_k as f64).sqrt();
    let mask_mode = AttentionMaskMode::Causal {
        query_offset: prefix_tokens,
    };

    let q_a = det_f32(num_heads * seq_q * d_k, 501);
    let prefix_k = det_f32(num_heads * prefix_tokens * d_k, 502);
    let prefix_v = det_f32(num_heads * prefix_tokens * d_v, 503);
    let priv_k_a = det_f32(num_heads * cont_tokens * d_k, 504);
    let priv_v_a = det_f32(num_heads * cont_tokens * d_v, 505);
    let priv_k_b = det_f32(num_heads * cont_tokens * d_k, 604);
    let priv_v_b = det_f32(num_heads * cont_tokens * d_v, 605);

    // Assemble contiguous K/V for caller A and caller B (identical prefix, divergent private suffix).
    let assemble = |pk: &[f32], pv: &[f32], ck: &[f32], cv: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut full_k = Vec::with_capacity(num_heads * total_seq_k * d_k);
        let mut full_v = Vec::with_capacity(num_heads * total_seq_k * d_v);
        for h in 0..num_heads {
            full_k.extend_from_slice(&pk[h * prefix_tokens * d_k..(h + 1) * prefix_tokens * d_k]);
            full_k.extend_from_slice(&ck[h * cont_tokens * d_k..(h + 1) * cont_tokens * d_k]);
            full_v.extend_from_slice(&pv[h * prefix_tokens * d_v..(h + 1) * prefix_tokens * d_v]);
            full_v.extend_from_slice(&cv[h * cont_tokens * d_v..(h + 1) * cont_tokens * d_v]);
        }
        (full_k, full_v)
    };
    let (full_k_a, full_v_a) = assemble(&prefix_k, &prefix_v, &priv_k_a, &priv_v_a);
    let (full_k_b, full_v_b) = assemble(&prefix_k, &prefix_v, &priv_k_b, &priv_v_b);

    // Reference contiguous isolated attention for caller A and caller B.
    let q_a_node = s
        .tensor_variable_f32(q_a.clone(), vec![1, num_heads, seq_q, d_k], false)
        .unwrap();
    let k_a_node = s
        .tensor_variable_f32(
            full_k_a.clone(),
            vec![1, num_heads, total_seq_k, d_k],
            false,
        )
        .unwrap();
    let v_a_node = s
        .tensor_variable_f32(
            full_v_a.clone(),
            vec![1, num_heads, total_seq_k, d_v],
            false,
        )
        .unwrap();
    let contig_a_node = s
        .tensor_deterministic_attention_contiguous(
            q_a_node, k_a_node, v_a_node, scale, mask_mode, &route, None,
        )
        .unwrap();
    let contig_a = s.tensor_values_f32(contig_a_node).unwrap();

    let k_b_node = s
        .tensor_variable_f32(
            full_k_b.clone(),
            vec![1, num_heads, total_seq_k, d_k],
            false,
        )
        .unwrap();
    let v_b_node = s
        .tensor_variable_f32(
            full_v_b.clone(),
            vec![1, num_heads, total_seq_k, d_v],
            false,
        )
        .unwrap();
    let contig_b_node = s
        .tensor_deterministic_attention_contiguous(
            q_a_node, k_b_node, v_b_node, scale, mask_mode, &route, None,
        )
        .unwrap();
    let contig_b = s.tensor_values_f32(contig_b_node).unwrap();
    // Caller A and B MUST diverge because their private continuations differ.
    assert!(first_bit_divergence_f32(&contig_a, &contig_b).is_some());

    // Build private continuations for caller A (session 10) and caller B (session 20).
    let priv_a = build_private_f32_continuation(
        &full_k_a,
        &full_v_a,
        num_heads,
        total_seq_k,
        prefix_tokens,
        d_k,
        d_v,
        auth_a.clone(),
        10,
    );
    let priv_b = build_private_f32_continuation(
        &full_k_b,
        &full_v_b,
        num_heads,
        total_seq_k,
        prefix_tokens,
        d_k,
        d_v,
        auth_a.clone(),
        20,
    );

    // Test across uniform page sizes (1, 2, 4, 8, 13) AND ragged uneven pages ([3, 5, 2, 3])
    // that deliberately cross kv_tile_size=6 at arbitrary offsets, AND batch caller A + B
    // together with an adversarial neighbor!
    let partitions: &[&[usize]] = &[
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        &[2, 2, 2, 2, 2, 2, 1],
        &[4, 4, 4, 1],
        &[3, 5, 2, 3],
        &[8, 5],
        &[13],
    ];
    for partition in partitions {
        let pool = SharedInferencePool::new(PoolBudget::new(1 << 20, 64));
        let leases = publish_partitioned_f32_pages(
            &pool,
            &full_k_a,
            &full_v_a,
            num_heads,
            total_seq_k,
            prefix_tokens,
            d_k,
            d_v,
            partition,
            &model,
            &auth_a,
            GenerationId(1),
            &route,
            "shared-prefix",
        );
        let page_refs: Vec<&ImmutableAttentionPage> = leases
            .iter()
            .map(|l| l.as_attention_page().unwrap())
            .collect();

        // Batched heterogeneous query: slot 0 = caller A, slot 1 = caller B (same shared pages,
        // separate private continuation!), slot 2 = adversarial neighbor with extreme/NaN query.
        let mut batch_q = Vec::with_capacity(3 * q_a.len());
        batch_q.extend_from_slice(&q_a);
        batch_q.extend_from_slice(&q_a);
        batch_q.extend(vec![1e15_f32; q_a.len()]);
        let batch_q_node = s
            .tensor_variable_f32(batch_q, vec![3, num_heads, seq_q, d_k], false)
            .unwrap();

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
            PagedAttentionBatchItem {
                pages: &page_refs,
                private_continuation: None,
                caller_authority: &auth_a,
                caller_session_id: 30,
            },
        ];

        let out_node = s
            .tensor_deterministic_attention_paged(
                batch_q_node,
                &items,
                d_v,
                scale,
                mask_mode,
                &route,
                None,
            )
            .unwrap();
        let out_vals = s.tensor_values_f32(out_node).unwrap();
        let item_len = num_heads * seq_q * d_v;
        let obs_a = &out_vals[0..item_len];
        let obs_b = &out_vals[item_len..2 * item_len];

        assert_eq!(
            first_bit_divergence_f32(&contig_a, obs_a),
            None,
            "caller A diverged for partition {partition:?}"
        );
        assert_eq!(
            first_bit_divergence_f32(&contig_b, obs_b),
            None,
            "caller B diverged for partition {partition:?}"
        );
        assert_eq!(sha256_f32_bits(&contig_a), sha256_f32_bits(obs_a));
        assert_eq!(sha256_f32_bits(&contig_b), sha256_f32_bits(obs_b));

        // Security negative controls:
        // 1) Caller B (session 20) attempting to attach caller A's private continuation -> MUST fail!
        let bad_session_item = vec![PagedAttentionBatchItem {
            pages: &page_refs,
            private_continuation: Some(&priv_a),
            caller_authority: &auth_a,
            caller_session_id: 20,
        }];
        assert!(
            s.tensor_deterministic_attention_paged(
                q_a_node,
                &bad_session_item,
                d_v,
                scale,
                mask_mode,
                &route,
                None,
            )
            .is_err()
        );

        // 2) Tenant B attempting to read tenant A's shared pages -> MUST fail!
        let bad_auth_item = vec![PagedAttentionBatchItem {
            pages: &page_refs,
            private_continuation: None,
            caller_authority: &auth_b,
            caller_session_id: 99,
        }];
        assert!(
            s.tensor_deterministic_attention_paged(
                q_a_node,
                &bad_auth_item,
                d_v,
                scale,
                mask_mode,
                &route,
                None,
            )
            .is_err()
        );
    }
}

#[test]
fn fenced_retirement_blocks_physical_reuse_until_last_fence_resolves_with_accounting_and_trace() {
    let route = NumericRouteSpec::f32_accum_f64(8, 4, 8);
    let model = ModelId::new("g5-text-decoder", sha256_bytes(b"weights-v1"));
    let auth = SharingAuthority::new("tenant-a", "decode", "cap-1");

    // Each page: K [2, 4, 8] f32 (256 B) + V [2, 4, 8] f32 (256 B) = 512 B.
    // Exact budget for 2 physical pages (1024 B, 2 slots).
    let page_bytes = 2 * 2 * 4 * 8 * 4;
    assert_eq!(page_bytes, 512);
    let pool = SharedInferencePool::new(PoolBudget::new(page_bytes * 2, 2));

    let mk_page = |seed: u64, page_idx: u32, generation: u64| {
        let k = dense_tensor_from_f32(det_f32(64, seed), vec![2, 4, 8]).unwrap();
        let v = dense_tensor_from_f32(det_f32(64, seed + 1), vec![2, 4, 8]).unwrap();
        let key = SharedPrefixKey::for_attention_page(
            sha256_bytes(format!("page-{seed}-{generation}").as_bytes()),
            model.clone(),
            auth.clone(),
            GenerationId(generation),
            &route,
            page_idx,
            (page_idx as usize) * 4,
            (page_idx as usize + 1) * 4,
        );
        (key, k, v)
    };

    let (key0, k0, v0) = mk_page(10, 0, 1);
    let (key1, k1, v1) = mk_page(20, 1, 1);
    let lease0 = pool
        .publish_attention_page(key0.clone(), k0, v0, None)
        .unwrap();
    let lease1 = pool
        .publish_attention_page(key1.clone(), k1, v1, None)
        .unwrap();
    let slot0 = lease0.slot_id();
    let slot1 = lease1.slot_id();
    assert_eq!(pool.accounting().live_bytes, 1024);

    // Attach two delayed completion fences on slot0; leave slot1 unfenced.
    let fence_early = pool.attach_fence(slot0, "prefill-dma-0").unwrap();
    let fence_late = pool.attach_fence(slot0, "decode-stage-1").unwrap();

    // Drop slot1's lease BEFORE reset; keep slot0's lease held across reset.
    drop(lease1);
    let reset = pool.cancel_and_reset("request-cancelled");
    assert_eq!(reset.logically_released_slots, 2);
    assert_eq!(reset.immediately_reclaimed_slots, 1);
    assert_eq!(reset.still_pinned_by_readers_or_fences, 1);

    // Check explicit separation: slot1 is FreeReusable (512B), slot0 is RetiredPendingFence (512B).
    assert_eq!(
        pool.slot_snapshot(slot1).unwrap().state,
        SlotLifecycleState::FreeReusable
    );
    assert_eq!(
        pool.slot_snapshot(slot0).unwrap().state,
        SlotLifecycleState::RetiredPendingFence
    );
    let acct_after_reset = pool.accounting();
    assert_eq!(acct_after_reset.live_bytes, 0);
    assert_eq!(acct_after_reset.retired_pending_bytes, 512);
    assert_eq!(acct_after_reset.free_reusable_bytes, 512);

    // Publishing page2 reuses slot1 (epoch 2), occupying 512B live + 512B retired_pending = 1024B full!
    let (key2, k2, v2) = mk_page(30, 0, 2);
    let lease2 = pool.publish_attention_page(key2, k2, v2, None).unwrap();
    assert_eq!(lease2.slot_id(), slot1);
    assert_eq!(lease2.reuse_epoch(), 2);

    // Publishing page3 MUST FAIL while slot0 has reader OR fences (cannot reuse slot0!).
    let (key3, k3, v3) = mk_page(40, 1, 2);
    assert!(matches!(
        pool.publish_attention_page(key3.clone(), k3.clone(), v3.clone(), None),
        Err(SharedStorageError::SlotLimitExceeded { .. }
            | SharedStorageError::BudgetExceeded { .. })
    ));

    // Drop reader lease0 -> still 2 pending fences -> MUST STILL FAIL!
    drop(lease0);
    assert!(
        pool.publish_attention_page(key3.clone(), k3.clone(), v3.clone(), None)
            .is_err()
    );

    // Resolve first fence -> 1 fence still unresolved -> MUST STILL FAIL!
    let r1 = pool.resolve_fence(fence_early).unwrap();
    assert!(!r1.physically_reclaimed);
    assert_eq!(r1.remaining_fences, 1);
    assert!(
        pool.publish_attention_page(key3.clone(), k3.clone(), v3.clone(), None)
            .is_err()
    );

    // Resolve last fence -> slot0 transitions to FreeReusable -> page3 reuses slot0 at epoch 2!
    let r2 = pool.resolve_fence(fence_late).unwrap();
    assert!(r2.physically_reclaimed);
    assert_eq!(r2.remaining_fences, 0);
    assert_eq!(pool.accounting().retired_pending_bytes, 0);
    assert_eq!(pool.accounting().free_reusable_bytes, 512);

    let lease3 = pool.publish_attention_page(key3, k3, v3, None).unwrap();
    assert_eq!(lease3.slot_id(), slot0);
    assert_eq!(lease3.reuse_epoch(), 2);

    let final_acct = pool.accounting();
    assert_eq!(final_acct.live_bytes, 1024);
    assert_eq!(final_acct.peak_allocated_bytes, 1024);
    assert_eq!(final_acct.total_physical_allocations, 2);
    assert_eq!(final_acct.total_physical_reuses, 2);
    assert_eq!(final_acct.budget_refusals, 3);

    // Verify trace ordering for slot0:
    // LogicalRelease(slot0) < FenceResolved(fence_early) < FenceResolved(fence_late)
    // < PhysicalReclaimReady(slot0) < PhysicalReuse(slot0, epoch 1->2).
    let trace = pool.trace();
    let seq_logical = trace
        .iter()
        .find_map(|e| match e {
            PoolTraceEvent::LogicalRelease { seq, slot_id, .. } if *slot_id == slot0 => Some(*seq),
            _ => None,
        })
        .unwrap();
    let seq_fence_late = trace
        .iter()
        .find_map(|e| match e {
            PoolTraceEvent::FenceResolved { seq, fence_id, .. } if *fence_id == fence_late => {
                Some(*seq)
            }
            _ => None,
        })
        .unwrap();
    let seq_reclaim = trace
        .iter()
        .find_map(|e| match e {
            PoolTraceEvent::PhysicalReclaimReady { seq, slot_id, .. } if *slot_id == slot0 => {
                Some(*seq)
            }
            _ => None,
        })
        .unwrap();
    let seq_reuse = trace
        .iter()
        .find_map(|e| match e {
            PoolTraceEvent::PhysicalReuse {
                seq,
                slot_id,
                prev_epoch: 1,
                new_epoch: 2,
                ..
            } if *slot_id == slot0 => Some(*seq),
            _ => None,
        })
        .unwrap();
    assert!(seq_logical < seq_fence_late);
    assert!(seq_fence_late < seq_reclaim);
    assert!(seq_reclaim < seq_reuse);
}

#[test]
fn cooperative_cancellation_never_publishes_partial_state_and_immune_to_poly_exp() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let route = NumericRouteSpec::f32_accum_f64(8, 4, 8);
    let model = ModelId::new("g4-enc", sha256_bytes(b"w"));
    let auth = SharingAuthority::new("tenant-c", "infer", "cap-c");
    let pool = SharedInferencePool::new(PoolBudget::new(4096, 8));

    let x = s
        .tensor_variable_f32(det_f32(32, 1), vec![4, 8], false)
        .unwrap();
    let w = s
        .tensor_variable_f32(det_f32(32, 2), vec![8, 4], false)
        .unwrap();
    let key = SharedPrefixKey::for_encoder_state(
        sha256_dense_tensor(&s.tensor_snapshot(x).unwrap()).unwrap(),
        model,
        auth,
        GenerationId(1),
        &route,
        4,
    );

    // Pre-cancelled token refuses matmul & never publishes anything into the pool.
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(matches!(
        s.encode_or_reuse_shared_state(&pool, key.clone(), x, w, &route, Some(&cancel)),
        Err(SharedStorageError::Cancelled)
    ));
    assert_eq!(pool.lookup(&key).unwrap_err(), LookupMissReason::NotFound);
    assert_eq!(pool.accounting().live_slots, 0);

    // Verify global sdpa_poly_exp toggle has ZERO effect on deterministic attention output bits.
    let q = s
        .tensor_variable_f32(det_f32(2 * 3 * 9, 11), vec![1, 2, 3, 9], false)
        .unwrap();
    let k = s
        .tensor_variable_f32(det_f32(2 * 7 * 9, 12), vec![1, 2, 7, 9], false)
        .unwrap();
    let v = s
        .tensor_variable_f32(det_f32(2 * 7 * 5, 13), vec![1, 2, 7, 5], false)
        .unwrap();
    let prev_poly = ft_kernel_cpu::sdpa_poly_exp();
    ft_kernel_cpu::set_sdpa_poly_exp(false);
    let out_off_node = s
        .tensor_deterministic_attention_contiguous(
            q,
            k,
            v,
            1.0 / 3.0,
            AttentionMaskMode::Bidirectional,
            &route,
            None,
        )
        .unwrap();
    let out_off = s.tensor_values_f32(out_off_node).unwrap();
    ft_kernel_cpu::set_sdpa_poly_exp(true);
    let out_on_node = s
        .tensor_deterministic_attention_contiguous(
            q,
            k,
            v,
            1.0 / 3.0,
            AttentionMaskMode::Bidirectional,
            &route,
            None,
        )
        .unwrap();
    let out_on = s.tensor_values_f32(out_on_node).unwrap();
    ft_kernel_cpu::set_sdpa_poly_exp(prev_poly);
    assert_eq!(first_bit_divergence_f32(&out_off, &out_on), None);
}
