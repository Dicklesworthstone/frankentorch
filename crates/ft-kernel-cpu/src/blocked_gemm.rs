//! `C = A B` for `f32` on processors with AVX2, FMA and F16C, blocked as in BLIS,
//! and attention on the same kernel.
//!
//! The kernel computes 6 rows by 16 columns at a time, the shape BLIS uses for
//! Haswell and Zen 3, with the same depth and row blocks. `B` is packed once for
//! all threads. The tasks take whole rows of `C`. `B` may be in half precision:
//! it is widened as it is packed.
//!
//! Every value of `C` is a sum over blocks of [`DEPTH`] products that start at
//! fixed places, so the result has the same bits at any number of threads. They
//! are not the bits of `matrixmultiply`, which adds in another order.
#![allow(unsafe_code)]

use ft_core::Float16;
use rayon::prelude::*;
use std::arch::x86_64::{
    __m256, _MM_HINT_T0, _mm_loadu_si128, _mm_prefetch, _mm256_add_ps, _mm256_broadcast_ss,
    _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_load_ps, _mm256_loadu_ps, _mm256_permute2f128_ps,
    _mm256_setzero_ps, _mm256_shuffle_ps, _mm256_store_ps, _mm256_storeu_ps, _mm256_unpackhi_ps,
    _mm256_unpacklo_ps,
};
use std::cell::Cell;
use std::mem::MaybeUninit;

/// Rows of the kernel. Its sums take twelve registers of the sixteen, a row of
/// `B` two and a value of `A` one.
const ROWS: usize = 6;
/// Columns of the kernel, two registers.
const COLUMNS: usize = 16;
/// Products added up before the sums go to `C`. A packed panel of `B` takes
/// 16 KiB then, half of a 32 KiB first-level cache.
const DEPTH: usize = 256;
/// Most rows of a task. Packed they take 144 KiB of the second-level cache.
const MOST_ROWS: usize = 144;
/// Fewest rows of a task. A panel of `B` serves four strips of `A` then.
const FEWEST_ROWS: usize = 24;
/// Fewest columns of a product. The last panel is computed in full, which for
/// one column would be sixteen times the work, and from here on at most a fifth.
const FEWEST_COLUMNS: usize = 4 * COLUMNS;
/// Products below this many multiplications do not pay for the packing.
const LEAST_WORK: usize = 1 << 24;
/// Panels of `B` that one task packs.
const PANELS_PER_TASK: usize = 8;
/// Queries of an attention task. Their scores against 1500 keys take 288 KiB.
const QUERIES: usize = 48;
/// Attention below this many multiplications a head keeps the other route.
const LEAST_HEAD_WORK: usize = 1 << 20;
/// Stands in for the rows that a last strip of fewer than [`ROWS`] lacks.
static MISSING: [f32; DEPTH] = [0.0; DEPTH];
/// Stands in for the columns that a last panel of fewer than [`COLUMNS`] lacks.
static MISSING_HALVES: [Float16; DEPTH] = [Float16::ZERO; DEPTH];

/// Proof that the processor has AVX2, FMA and F16C.
#[derive(Clone, Copy)]
pub(super) struct BlockedGemm {
    _private: (),
}

/// `B` as it lies in memory, without gaps.
#[derive(Clone, Copy)]
pub(super) enum Right<'a> {
    /// `[k, n]`, row by row.
    Rows(&'a [f32]),
    /// `[k, n]`, column by column and in half precision, as a Whisper model file
    /// has the weights of a layer.
    HalfColumns(&'a [Float16]),
}

/// The size of each head of an attention.
#[derive(Clone, Copy)]
pub(super) struct HeadShape {
    pub(super) queries: usize,
    pub(super) keys: usize,
    pub(super) key_width: usize,
    pub(super) value_width: usize,
}

/// One row of a packed panel of `B`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct PanelRow([f32; COLUMNS]);

/// The most panel rows packed at once, 8 MiB, unless one block needs more. The
/// threads meet after packing and after multiplying, so fewer rounds waste less
/// of their time; more than this no longer fits into a shared cache.
const MOST_PACKED: usize = (8 << 20) / size_of::<PanelRow>();

thread_local! {
    /// Empty between products. Kept, because the system would hand out and clear
    /// this much memory anew for every product.
    static PACKING_SPACE: Cell<Vec<PanelRow>> = const { Cell::new(Vec::new()) };
}

impl BlockedGemm {
    pub(super) fn detect() -> Option<Self> {
        (std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c"))
        .then_some(Self { _private: () })
    }

    /// Whether a product of `[m, k]` and `[k, n]` is large enough to gain.
    pub(super) fn suits(m: usize, k: usize, n: usize) -> bool {
        m >= FEWEST_ROWS
            && n >= FEWEST_COLUMNS
            && m.saturating_mul(k).saturating_mul(n) >= LEAST_WORK
    }

    /// Whether attention with heads of this size is large enough to gain. The
    /// products of queries and keys have to fit into one block.
    pub(super) fn suits_attention(head: HeadShape) -> bool {
        head.queries >= FEWEST_ROWS
            && head.key_width <= DEPTH
            && head.value_width >= COLUMNS
            && head
                .queries
                .saturating_mul(head.keys)
                .saturating_mul(head.key_width)
                >= LEAST_HEAD_WORK
    }

    /// Overwrite `c` with `a b`; `a` and `c` are row-major without gaps.
    pub(super) fn multiply(
        self,
        m: usize,
        k: usize,
        n: usize,
        a: &[f32],
        b: Right<'_>,
        c: &mut [f32],
    ) {
        assert!(m > 0 && k > 0 && n > 0, "empty product");
        assert_eq!(a.len(), m * k, "left matrix size");
        let b_len = match b {
            Right::Rows(b) => b.len(),
            Right::HalfColumns(b) => b.len(),
        };
        assert_eq!(b_len, k * n, "right matrix size");
        assert_eq!(c.len(), m * n, "output size");
        // About three tasks for each thread, so that a slow one can be made up for.
        let task_rows = m
            .div_ceil(3 * rayon::current_num_threads())
            .next_multiple_of(ROWS)
            .clamp(FEWEST_ROWS, MOST_ROWS);
        let panels = n.div_ceil(COLUMNS);
        let together = (MOST_PACKED / (panels * DEPTH)).max(1) * DEPTH;
        let mut space = PACKING_SPACE.take();
        space.clear();
        space.reserve_exact(panels * together.min(k));
        for start in (0..k).step_by(together) {
            let blocks = space.spare_capacity_mut()[..panels * together.min(k - start)]
                .par_chunks_mut(panels * DEPTH)
                .enumerate()
                .map(|(index, space)| {
                    let first = start + index * DEPTH;
                    let depth = space.len() / panels;
                    match b {
                        Right::Rows(b) => pack(space, &b[first * n..(first + depth) * n], n),
                        Right::HalfColumns(b) => self.pack_half_columns(space, b, k, first),
                    }
                })
                .collect::<Vec<_>>();
            c.par_chunks_mut(task_rows * n)
                .zip(a.par_chunks(task_rows * k))
                .for_each_init(Vec::new, |near, (c, a)| {
                    for (index, packed_b) in blocks.iter().enumerate() {
                        let first = start + index * DEPTH;
                        let depth = packed_b.len() / panels;
                        // Rows of a wide matrix lie so far apart that they compete
                        // for the same places in the cache. Copied, they do not.
                        near.clear();
                        for row in a.chunks_exact(k) {
                            near.extend_from_slice(&row[first..first + depth]);
                        }
                        self.multiply_rows(near.chunks_exact(depth), packed_b, c, n, first > 0);
                    }
                });
        }
        if space.capacity() <= MOST_PACKED {
            PACKING_SPACE.set(space);
        }
    }

    /// Overwrite `out` with `softmax(Q Kᵀ) V` for each head. All four hold one
    /// head after the other, row-major. `softmax` gets the products of one query
    /// with all keys.
    pub(super) fn attention(
        self,
        head: HeadShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        softmax: &(dyn Fn(&mut [f32]) + Sync),
        out: &mut [f32],
    ) {
        let HeadShape {
            queries,
            keys,
            key_width,
            value_width,
        } = head;
        assert!(Self::suits_attention(head), "attention size");
        let heads = out.len() / (queries * value_width);
        assert_eq!(out.len(), heads * queries * value_width, "output size");
        assert_eq!(q.len(), heads * queries * key_width, "query size");
        assert_eq!(k.len(), heads * keys * key_width, "key size");
        assert_eq!(v.len(), heads * keys * value_width, "value size");
        let score_width = keys.next_multiple_of(COLUMNS);
        let value_panels = value_width.div_ceil(COLUMNS);
        out.par_chunks_mut(queries * value_width)
            .zip(q.par_chunks(queries * key_width))
            .zip(k.par_chunks(keys * key_width))
            .zip(v.par_chunks(keys * value_width))
            .for_each(|(((out, q), k), v)| {
                let mut key_space = Vec::with_capacity(score_width / COLUMNS * key_width);
                let packed_k = pack_transposed(
                    &mut key_space.spare_capacity_mut()[..score_width / COLUMNS * key_width],
                    k,
                    key_width,
                );
                let mut value_space = Vec::with_capacity(keys * value_panels);
                let packed_v = value_space.spare_capacity_mut()[..keys * value_panels]
                    .chunks_mut(DEPTH * value_panels)
                    .zip(v.chunks(DEPTH * value_width))
                    .map(|(space, v)| pack(space, v, value_width))
                    .collect::<Vec<_>>();
                out.par_chunks_mut(QUERIES * value_width)
                    .zip(q.par_chunks(QUERIES * key_width))
                    .for_each_init(Vec::new, |scores, (out, q)| {
                        scores.resize(q.len() / key_width * score_width, 0.0);
                        self.multiply_rows(
                            q.chunks_exact(key_width),
                            packed_k,
                            scores,
                            score_width,
                            false,
                        );
                        for row in scores.chunks_exact_mut(score_width) {
                            softmax(&mut row[..keys]);
                        }
                        for (block, packed_v) in packed_v.iter().enumerate() {
                            let first = block * DEPTH;
                            let depth = packed_v.len() / value_panels;
                            self.multiply_rows(
                                scores
                                    .chunks_exact(score_width)
                                    .map(|row| &row[first..first + depth]),
                                packed_v,
                                out,
                                value_width,
                                block > 0,
                            );
                        }
                    });
            });
    }

    /// Pack the rows of `B` from `first` on, as many as `space` has room for, like
    /// [`pack`]. The columns of `B` lie one after the other, `k` values each.
    fn pack_half_columns<'a>(
        self,
        space: &'a mut [MaybeUninit<PanelRow>],
        b: &[Float16],
        k: usize,
        first: usize,
    ) -> &'a [PanelRow] {
        let panels = (b.len() / k).div_ceil(COLUMNS);
        let depth = space.len() / panels;
        assert_eq!(space.len(), panels * depth, "packing space");
        space
            .par_chunks_mut(PANELS_PER_TASK * depth)
            .zip(b.par_chunks(PANELS_PER_TASK * COLUMNS * k))
            .for_each(|(panels, columns)| {
                let columns = columns.chunks(COLUMNS * k);
                for (panel, present) in panels.chunks_exact_mut(depth).zip(columns) {
                    let mut columns = [&MISSING_HALVES[..depth]; COLUMNS];
                    for (column, present) in columns.iter_mut().zip(present.chunks_exact(k)) {
                        *column = &present[first..first + depth];
                    }
                    // SAFETY: `self` proves AVX2 and F16C.
                    unsafe { widen_columns(&columns, panel) };
                }
            });
        // SAFETY: `space` holds `depth` rows for each panel, there are as many
        // panels as groups of COLUMNS columns in `b`, and `widen_columns` writes
        // every row of a panel.
        unsafe { space.assume_init_ref() }
    }

    /// `c = a b`, or `c += a b` if `add`, for some rows of `A` and of `C`, which
    /// has `n` columns, and one block of `B`.
    fn multiply_rows<'a>(
        self,
        mut a: impl ExactSizeIterator<Item = &'a [f32]>,
        packed_b: &[PanelRow],
        c: &mut [f32],
        n: usize,
        add: bool,
    ) {
        let rows = a.len();
        assert_eq!(c.len(), rows * n, "rows of the output");
        let depth = packed_b.len() / n.div_ceil(COLUMNS);
        let strips = (0..rows.div_ceil(ROWS))
            .map(|_| std::array::from_fn(|_| a.next().unwrap_or(&MISSING[..depth])))
            .collect::<Vec<[&[f32]; ROWS]>>();
        for (panel, b) in packed_b.chunks_exact(depth).enumerate() {
            let column = panel * COLUMNS;
            let width = COLUMNS.min(n - column);
            for (strip, a) in strips.iter().enumerate() {
                let row = strip * ROWS;
                let height = ROWS.min(rows - row);
                if height == ROWS && width == COLUMNS {
                    let start = row * n + column;
                    let target = &mut c[start..start + (ROWS - 1) * n + COLUMNS];
                    // SAFETY: `self` proves AVX2 and FMA, and `target` ends with
                    // the last value of ROWS rows of COLUMNS values that lie `n`
                    // apart.
                    unsafe { kernel(a, b, target.as_mut_ptr(), n, add) };
                } else {
                    let mut block = [[0.0_f32; COLUMNS]; ROWS];
                    let target = block.as_flattened_mut().as_mut_ptr();
                    // SAFETY: as above, with rows of `block` COLUMNS apart.
                    unsafe { kernel(a, b, target, COLUMNS, false) };
                    for (offset, values) in block.iter().take(height).enumerate() {
                        let start = (row + offset) * n + column;
                        for (target, value) in c[start..start + width].iter_mut().zip(values) {
                            *target = if add { *target + value } else { *value };
                        }
                    }
                }
            }
        }
    }
}

/// Pack rows of `B`, which has `n` columns, into panels of [`COLUMNS`] columns,
/// each panel row by row. The last panel is filled up with zeros.
fn pack<'a>(space: &'a mut [MaybeUninit<PanelRow>], b: &[f32], n: usize) -> &'a [PanelRow] {
    let depth = b.len() / n;
    assert_eq!(space.len(), n.div_ceil(COLUMNS) * depth, "packing space");
    space
        .par_chunks_mut(PANELS_PER_TASK * depth)
        .enumerate()
        .for_each(|(task, panels)| {
            let first = task * PANELS_PER_TASK * COLUMNS;
            for (index, row) in b.chunks_exact(n).enumerate() {
                let columns = row[first..].chunks(COLUMNS);
                for (panel, columns) in panels.chunks_exact_mut(depth).zip(columns) {
                    let values = <[f32; COLUMNS]>::try_from(columns).unwrap_or_else(|_| {
                        let mut values = [0.0; COLUMNS];
                        values[..columns.len()].copy_from_slice(columns);
                        values
                    });
                    panel[index].write(PanelRow(values));
                }
            }
        });
    // SAFETY: `space` holds `depth` rows for each panel of `n` columns. The tasks
    // cover all panels, and each writes every row of its panels.
    unsafe { space.assume_init_ref() }
}

/// Pack the transpose of a matrix with rows of `depth` values: a panel takes
/// [`COLUMNS`] of its rows as columns. The last panel is filled up with zeros.
fn pack_transposed<'a>(
    space: &'a mut [MaybeUninit<PanelRow>],
    b: &[f32],
    depth: usize,
) -> &'a [PanelRow] {
    let rows = b.len() / depth;
    assert_eq!(space.len(), rows.div_ceil(COLUMNS) * depth, "packing space");
    for (panel, rows) in space.chunks_exact_mut(depth).zip(b.chunks(COLUMNS * depth)) {
        for (index, target) in panel.iter_mut().enumerate() {
            let mut values = [0.0; COLUMNS];
            for (value, row) in values.iter_mut().zip(rows.chunks_exact(depth)) {
                *value = row[index];
            }
            target.write(PanelRow(values));
        }
    }
    // SAFETY: `space` holds `depth` rows for each panel, there are as many panels
    // as groups of COLUMNS rows in `b`, and the loop writes every row of each.
    unsafe { space.assume_init_ref() }
}

/// Write every row of a panel from its columns, which are at least as long.
///
/// # Safety
///
/// The processor has AVX2 and F16C.
#[target_feature(enable = "avx2,f16c")]
unsafe fn widen_columns(columns: &[&[Float16]; COLUMNS], panel: &mut [MaybeUninit<PanelRow>]) {
    let (blocks, rest) = panel.as_chunks_mut::<8>();
    let whole = 8 * blocks.len();
    for (half, columns) in columns.as_chunks::<8>().0.iter().enumerate() {
        for (index, block) in blocks.iter_mut().enumerate() {
            let mut wide = [_mm256_setzero_ps(); 8];
            for (wide, column) in wide.iter_mut().zip(columns) {
                let values = &column[8 * index..8 * index + 8];
                // SAFETY: `values` are eight values of two bytes each.
                *wide = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(values.as_ptr().cast()) });
            }
            for (row, values) in block.iter_mut().zip(transposed(wide)) {
                // SAFETY: a row has 16 values and the alignment of `PanelRow`, and
                // `half` is 0 or 1.
                unsafe { _mm256_store_ps(row.as_mut_ptr().cast::<f32>().add(8 * half), values) };
            }
        }
    }
    for (row, at) in rest.iter_mut().zip(whole..) {
        row.write(PanelRow(columns.map(|column| column[at].to_f32())));
    }
}

/// The transpose of eight rows of eight values.
#[inline]
#[target_feature(enable = "avx2")]
fn transposed(rows: [__m256; 8]) -> [__m256; 8] {
    // Pairs of rows, then groups of four, then all eight. Each step works on the
    // two halves of a register by themselves.
    let mut pairs = rows;
    let rows = rows.as_chunks::<2>().0;
    for (pair, rows) in pairs.as_chunks_mut::<2>().0.iter_mut().zip(rows) {
        pair[0] = _mm256_unpacklo_ps(rows[0], rows[1]);
        pair[1] = _mm256_unpackhi_ps(rows[0], rows[1]);
    }
    let mut fours = pairs;
    let pairs = pairs.as_chunks::<4>().0;
    for (four, pairs) in fours.as_chunks_mut::<4>().0.iter_mut().zip(pairs) {
        four[0] = _mm256_shuffle_ps::<0b01_00_01_00>(pairs[0], pairs[2]);
        four[1] = _mm256_shuffle_ps::<0b11_10_11_10>(pairs[0], pairs[2]);
        four[2] = _mm256_shuffle_ps::<0b01_00_01_00>(pairs[1], pairs[3]);
        four[3] = _mm256_shuffle_ps::<0b11_10_11_10>(pairs[1], pairs[3]);
    }
    let mut all = fours;
    for index in 0..4 {
        all[index] = _mm256_permute2f128_ps::<0x20>(fours[index], fours[index + 4]);
        all[index + 4] = _mm256_permute2f128_ps::<0x31>(fours[index], fours[index + 4]);
    }
    all
}

/// `c = a b`, or `c += a b` if `add`, for [`ROWS`] rows and [`COLUMNS`] columns.
///
/// # Safety
///
/// The processor has AVX2 and FMA. `c` is valid for reads and writes of
/// [`COLUMNS`] values at each of [`ROWS`] rows that lie `stride` values apart.
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel(a: &[&[f32]; ROWS], b: &[PanelRow], c: *mut f32, stride: usize, add: bool) {
    // One check here instead of one for every value.
    let a = a.map(|row| &row[..b.len()]);
    // The rows of `C` lie too far apart for the processor to see the next one
    // coming, and memory would take as long as the sums below. Each may lie
    // across two cache lines.
    for row in 0..ROWS {
        for value in [0, COLUMNS - 1] {
            _mm_prefetch::<_MM_HINT_T0>(c.wrapping_add(row * stride + value).cast());
        }
    }
    let mut sums: [[__m256; 2]; ROWS] = [[_mm256_setzero_ps(); 2]; ROWS];
    for (at, PanelRow(b)) in b.iter().enumerate() {
        // SAFETY: `b` has 16 values and the alignment of `PanelRow`.
        let (left, right) = unsafe {
            (
                _mm256_load_ps(b.as_ptr()),
                _mm256_load_ps(b.as_ptr().add(8)),
            )
        };
        for (sums, row) in sums.iter_mut().zip(&a) {
            let a = _mm256_broadcast_ss(&row[at]);
            sums[0] = _mm256_fmadd_ps(a, left, sums[0]);
            sums[1] = _mm256_fmadd_ps(a, right, sums[1]);
        }
    }
    for (row, sums) in sums.iter().enumerate() {
        for (half, &sum) in sums.iter().enumerate() {
            // SAFETY: the caller vouches for COLUMNS values at each row of `c`.
            unsafe {
                let target = c.add(row * stride + half * 8);
                let value = if add {
                    _mm256_add_ps(_mm256_loadu_ps(target), sum)
                } else {
                    sum
                };
                _mm256_storeu_ps(target, value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BlockedGemm, COLUMNS, DEPTH, HeadShape, MOST_PACKED, MOST_ROWS, PANELS_PER_TASK, QUERIES,
        Right,
    };
    use ft_core::Float16;

    /// Values between -1 and 1 without a pattern.
    fn noise(seed: u64, length: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1_u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn on_threads<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool")
            .install(work)
    }

    fn bits(values: Vec<f32>) -> Vec<u32> {
        values.into_iter().map(f32::to_bits).collect()
    }

    fn product(threads: usize, m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
        product_with(threads, m, k, n, a, Right::Rows(b))
    }

    fn product_with(
        threads: usize,
        m: usize,
        k: usize,
        n: usize,
        a: &[f32],
        b: Right<'_>,
    ) -> Vec<f32> {
        let gemm = BlockedGemm::detect().expect("the caller asked before");
        // What the output held before must not matter.
        let mut c = vec![f32::NAN; m * n];
        on_threads(threads, || gemm.multiply(m, k, n, a, b, &mut c));
        c
    }

    #[test]
    fn blocked_product_is_for_large_products_with_enough_rows_and_columns() {
        // Whisper's encoder: attention and feed-forward layers.
        assert!(BlockedGemm::suits(1500, 1280, 1280));
        assert!(BlockedGemm::suits(1500, 5120, 1280));
        assert!(BlockedGemm::suits(1500, 384, 384));
        // Its decoder's scores for one token: much work, but in one column.
        assert!(!BlockedGemm::suits(51_866, 1280, 1));
        assert!(!BlockedGemm::suits(1, 5120, 51_866));
        assert!(!BlockedGemm::suits(64, 64, 64));
    }

    #[test]
    fn blocked_product_agrees_with_the_plain_sum_at_every_edge() {
        if BlockedGemm::detect().is_none() {
            return;
        }
        for (m, k, n) in [
            (1, 1, 1),
            (6, 1, 16),
            (5, 3, 15),
            (7, DEPTH - 1, 17),
            (24, DEPTH, 16),
            (25, DEPTH + 1, 33),
            (61, 2 * DEPTH + 3, 129),
            (MOST_ROWS + 1, 40, 300),
            // Two blocks are packed together, the rest after them.
            (7, 3 * DEPTH + 3, MOST_PACKED / (2 * DEPTH) * COLUMNS),
        ] {
            let a = noise(1, m * k);
            let b = noise(2, k * n);
            let c = product(3, m, k, n, &a, &b);
            for (index, &value) in c.iter().enumerate() {
                let (row, column) = (index / n, index % n);
                let terms =
                    (0..k).map(|at| f64::from(a[row * k + at]) * f64::from(b[at * n + column]));
                let (sum, size) = terms.fold((0.0, 0.0), |(sum, size), term| {
                    (sum + term, size + term.abs())
                });
                let bound = k as f64 * f64::from(f32::EPSILON) * size;
                assert!(
                    (f64::from(value) - sum).abs() <= bound,
                    "[{m},{k}] x [{k},{n}] at {row},{column}: {value} for {sum}"
                );
            }
        }
    }

    #[test]
    fn blocked_product_has_the_same_bits_at_any_thread_count() {
        if BlockedGemm::detect().is_none() {
            return;
        }
        let (m, k, n) = (2 * MOST_ROWS + 11, DEPTH + 90, 150);
        let a = noise(3, m * k);
        let b = noise(4, k * n);
        let single = bits(product(1, m, k, n, &a, &b));
        assert_eq!(single, bits(product(2, m, k, n, &a, &b)));
        assert_eq!(single, bits(product(7, m, k, n, &a, &b)));
    }

    #[test]
    fn half_columns_give_the_bits_of_the_widened_matrix() {
        if BlockedGemm::detect().is_none() {
            return;
        }
        for (m, k, n) in [
            (1, 1, 1),
            (6, 8, 16),
            (5, 7, 15),
            (24, DEPTH, 32),
            (25, DEPTH + 9, 33),
            // More panels than one task packs.
            (13, 2 * DEPTH + 15, (PANELS_PER_TASK + 1) * COLUMNS + 3),
            // Two blocks are packed together, the rest after them.
            (7, 2 * DEPTH + 12, MOST_PACKED / (2 * DEPTH) * COLUMNS),
        ] {
            let a = noise(8, m * k);
            let mut columns = noise(9, k * n)
                .into_iter()
                .map(Float16::from_f32)
                .collect::<Vec<_>>();
            // A half too small for the usual exponents keeps its value as well.
            columns[0] = Float16::from_bits(1);
            let mut rows = vec![f32::NAN; k * n];
            for (index, half) in columns.iter().enumerate() {
                rows[index % k * n + index / k] = half.to_f32();
            }
            let widened = bits(product(3, m, k, n, &a, &rows));
            for threads in [1, 5] {
                let half = product_with(threads, m, k, n, &a, Right::HalfColumns(&columns));
                assert_eq!(bits(half), widened, "[{m},{k}] x [{k},{n}]");
            }
        }
    }

    /// `softmax` in the plainest form.
    fn softmax(row: &mut [f32]) {
        let most = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        row.iter_mut()
            .for_each(|value| *value = (*value - most).exp());
        let sum = row.iter().sum::<f32>();
        row.iter_mut().for_each(|value| *value /= sum);
    }

    #[test]
    fn blocked_attention_agrees_with_the_plain_sum_at_any_thread_count() {
        let Some(gemm) = BlockedGemm::detect() else {
            return;
        };
        let heads = 2;
        for (queries, keys, key_width, value_width) in [
            (QUERIES, DEPTH, 128, 16),
            (2 * QUERIES + 7, 2 * DEPTH + 5, 40, 40),
            (25, DEPTH - 1, DEPTH, 33),
        ] {
            let head = HeadShape {
                queries,
                keys,
                key_width,
                value_width,
            };
            assert!(BlockedGemm::suits_attention(head));
            let q = noise(5, heads * queries * key_width);
            let k = noise(6, heads * keys * key_width);
            let v = noise(7, heads * keys * value_width);
            let run = |threads| {
                let mut out = vec![f32::NAN; heads * queries * value_width];
                on_threads(threads, || {
                    gemm.attention(head, &q, &k, &v, &softmax, &mut out);
                });
                out
            };
            let out = run(3);
            for (index, row) in out.chunks_exact(value_width).enumerate() {
                let (at, query) = (index / queries, index % queries);
                let q = &q[index * key_width..][..key_width];
                let mut scores = k[at * keys * key_width..][..keys * key_width]
                    .chunks_exact(key_width)
                    .map(|k| q.iter().zip(k).map(|(q, k)| q * k).sum::<f32>())
                    .collect::<Vec<_>>();
                softmax(&mut scores);
                for (column, &value) in row.iter().enumerate() {
                    let expected = scores
                        .iter()
                        .zip(v[at * keys * value_width..].chunks_exact(value_width))
                        .map(|(score, v)| f64::from(*score) * f64::from(v[column]))
                        .sum::<f64>();
                    assert!(
                        (f64::from(value) - expected).abs() <= 1e-5,
                        "head {at}, query {query}, column {column}: {value} for {expected}"
                    );
                }
            }
            let single = bits(run(1));
            assert_eq!(single, bits(out));
            assert_eq!(single, bits(run(7)));
        }
    }
}
