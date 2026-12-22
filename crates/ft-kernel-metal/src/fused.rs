//! GPU-resident fused compute for transformer encoders (macOS / Apple Silicon).
//!
//! The v0.3.0 GEMM-only offload leaves the CPU and GPU ping-ponging: the CPU runs
//! layernorm/attention/gelu, then blocks on the GPU for each matmul, then reads the
//! result back. This module removes that by keeping activations **resident on the
//! GPU** ([`GpuTensor`]) and encoding a whole run of ops into **one command buffer**
//! ([`Batch`]) with a single CPU↔GPU sync at [`Batch::finish`].
//!
//! Ops are encoded as separate compute command encoders; Metal orders encoders
//! within a command buffer and hazard-tracks the (default-tracked) buffers, so each
//! op's writes are visible to the next — the activations flow GPU→GPU with no
//! readback until `finish`.
//!
//! Kernels match franken_whisper's CPU encoder: layernorm `eps = 1e-5`, tanh-GELU,
//! numerically-stable row softmax. All shapes are row-major 2-D `[rows, cols]`.

use super::Error;
use half::slice::HalfFloatSliceExt;
use metal::{
    Buffer, CommandBufferRef, CompileOptions, ComputePipelineDescriptor, ComputePipelineState,
    Device, MTLResourceOptions, MTLSize,
};
use std::sync::OnceLock;

const SHARED: MTLResourceOptions = MTLResourceOptions::StorageModeShared;

const SRC: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// simdgroup_matrix GEMM: C[M,N] = A[M,K] * B[K,N] (+ bias[N] if HAS_BIAS).
// 128 threads = 4 simdgroups per TG; each simdgroup owns an 8-row block and
// accumulates 8x(8x8) tiles across a 64-column strip. A/B stream through
// threadgroup memory; the C tile stages back through threadgroup memory so
// edge rows/cols get bounds-checked scalar writes.
#define SGM 64
#define SGN 64
#define SGK 32
#define SGTHREADS 256
kernel void matmul_bias_sg(
    device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* C [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],   // M,K,N,has_bias
    uint2 gid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    const uint M=dims.x,K=dims.y,N=dims.z; const uint hb=dims.w;
    // Tiles stage as HALF (the ggml checkpoint stores f16 weights, and this is
    // whisper.cpp's Metal GEMM precision) with f32 simdgroup accumulators.
    threadgroup half As[SGM*SGK];
    threadgroup half Bs[SGK*SGN];
    threadgroup float Cs[SGM*SGN];
    const uint rowBase=gid.y*SGM, colBase=gid.x*SGN;
    simdgroup_float8x8 acc[8];
    for (uint i=0;i<8;i++) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k0=0;k0<K;k0+=SGK) {
        // Edge tiles: clamp the source index so the device load is always
        // in-bounds, then select zero. A guarded-ternary OOB address can
        // still be speculated by the compiler.
        for (uint i=lid;i<SGM*SGK;i+=SGTHREADS){uint m=i/SGK,k=i%SGK;uint gr=rowBase+m,gk=k0+k;
            half hv=half(A[min(gr,M-1)*K+min(gk,K-1)]);
            As[m*SGK+k]=(gr<M&&gk<K)?hv:half(0.0f);}
        for (uint i=lid;i<SGK*SGN;i+=SGTHREADS){uint k=i/SGN,n=i%SGN;uint gk=k0+k,gc=colBase+n;
            half hv=half(B[min(gk,K-1)*N+min(gc,N-1)]);
            Bs[k*SGN+n]=(gk<K&&gc<N)?hv:half(0.0f);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb=0;kb<SGK/8;kb++) {
            simdgroup_half8x8 a;
            simdgroup_load(a, As + (sgid*8)*SGK + kb*8, SGK);
            for (uint cb=0;cb<8;cb++) {
                simdgroup_half8x8 b;
                simdgroup_load(b, Bs + (kb*8)*SGN + cb*8, SGN);
                simdgroup_multiply_accumulate(acc[cb], a, b, acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb=0;cb<8;cb++)
        simdgroup_store(acc[cb], Cs + (sgid*8)*SGN + cb*8, SGN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lid;i<SGM*SGN;i+=SGTHREADS){uint r=i/SGN,c=i%SGN;uint gr=rowBase+r,gc=colBase+c;
        if (gr<M&&gc<N){float v=Cs[r*SGN+c]; if(hb) v+=bias[gc]; C[gr*N+gc]=v;}}
}

// Same simdgroup GEMM with the weight operand ALREADY half (uploaded once as
// f16 — identical bits to the per-tile f32->f16 conversion the f32-B kernel
// performs, so results are bit-identical while halving weight bandwidth and
// skipping the per-window conversion).
kernel void matmul_bias_sgh(
    device const float* A [[buffer(0)]], device const half* B [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* C [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],   // M,K,N,has_bias
    uint2 gid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    const uint M=dims.x,K=dims.y,N=dims.z; const uint hb=dims.w;
    threadgroup half As[SGM*SGK];
    threadgroup half Bs[SGK*SGN];
    threadgroup float Cs[SGM*SGN];
    const uint rowBase=gid.y*SGM, colBase=gid.x*SGN;
    simdgroup_float8x8 acc[8];
    for (uint i=0;i<8;i++) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k0=0;k0<K;k0+=SGK) {
        for (uint i=lid;i<SGM*SGK;i+=SGTHREADS){uint m=i/SGK,k=i%SGK;uint gr=rowBase+m,gk=k0+k;
            half hv=half(A[min(gr,M-1)*K+min(gk,K-1)]);
            As[m*SGK+k]=(gr<M&&gk<K)?hv:half(0.0f);}
        for (uint i=lid;i<SGK*SGN;i+=SGTHREADS){uint k=i/SGN,n=i%SGN;uint gk=k0+k,gc=colBase+n;
            half hv=B[min(gk,K-1)*N+min(gc,N-1)];
            Bs[k*SGN+n]=(gk<K&&gc<N)?hv:half(0.0f);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb=0;kb<SGK/8;kb++) {
            simdgroup_half8x8 a;
            simdgroup_load(a, As + (sgid*8)*SGK + kb*8, SGK);
            for (uint cb=0;cb<8;cb++) {
                simdgroup_half8x8 b;
                simdgroup_load(b, Bs + (kb*8)*SGN + cb*8, SGN);
                simdgroup_multiply_accumulate(acc[cb], a, b, acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb=0;cb<8;cb++)
        simdgroup_store(acc[cb], Cs + (sgid*8)*SGN + cb*8, SGN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lid;i<SGM*SGN;i+=SGTHREADS){uint r=i/SGN,c=i%SGN;uint gr=rowBase+r,gc=colBase+c;
        if (gr<M&&gc<N){float v=Cs[r*SGN+c]; if(hb) v+=bias[gc]; C[gr*N+gc]=v;}}
}

#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4

// C[M,N] = A[M,K] * B[K,N] (+ bias[N] if HAS_BIAS). Tiled, shared-mem + register block.
kernel void matmul_bias(
    device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* C [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],   // M,K,N,has_bias
    uint2 gid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    const uint M=dims.x,K=dims.y,N=dims.z; const uint hb=dims.w;
    threadgroup float As[BK][BM]; threadgroup float Bs[BK][BN];
    const uint tRow=lid/(BN/TN), tCol=lid%(BN/TN);
    const uint rowBase=gid.y*BM, colBase=gid.x*BN;
    float acc[TM][TN]; for (uint i=0;i<TM;i++) for (uint j=0;j<TN;j++) acc[i][j]=0.0f;
    for (uint k0=0;k0<K;k0+=BK) {
        for (uint i=lid;i<BM*BK;i+=256){uint m=i/BK,k=i%BK;uint gr=rowBase+m,gk=k0+k;
            As[k][m]=(gr<M&&gk<K)?A[gr*K+gk]:0.0f;}
        for (uint i=lid;i<BK*BN;i+=256){uint k=i/BN,n=i%BN;uint gk=k0+k,gc=colBase+n;
            Bs[k][n]=(gk<K&&gc<N)?B[gk*N+gc]:0.0f;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k=0;k<BK;k++){float aReg[TM],bReg[TN];
            for (uint i=0;i<TM;i++) aReg[i]=As[k][tRow*TM+i];
            for (uint j=0;j<TN;j++) bReg[j]=Bs[k][tCol*TN+j];
            for (uint i=0;i<TM;i++) for (uint j=0;j<TN;j++) acc[i][j]+=aReg[i]*bReg[j];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=0;i<TM;i++){uint gr=rowBase+tRow*TM+i; if(gr>=M) continue;
        for (uint j=0;j<TN;j++){uint gc=colBase+tCol*TN+j; if(gc<N){
            float v=acc[i][j]; if(hb) v+=bias[gc]; C[gr*N+gc]=v;}}}
}

// Wide-tile variant of matmul_bias_sgh: 128x64 output tiles, 256 threads =
// 8 simdgroups x TWO 8-row blocks each, so every B-tile load feeds 128 output
// rows (vs 64). Satisfies the graveyard retry predicate for the two-row-block
// idea (>=256 threads/TG). C stages back through threadgroup memory in two
// 64-row halves to stay inside the 32 KB threadgroup budget.
#define WGM 128
#define WGN 64
#define WGK 32
kernel void matmul_bias_sgh_wide(
    device const float* A [[buffer(0)]], device const half* B [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* C [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    const uint M=dims.x,K=dims.y,N=dims.z; const uint hb=dims.w;
    threadgroup half As[WGM*WGK];      // 8 KB
    threadgroup half Bs[WGK*WGN];      // 4 KB
    threadgroup float Cs[64*WGN];      // 16 KB (one 64-row half at a time)
    const uint rowBase=gid.y*WGM, colBase=gid.x*WGN;
    simdgroup_float8x8 acc[2][8];
    for (uint r=0;r<2;r++) for (uint i=0;i<8;i++) acc[r][i]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k0=0;k0<K;k0+=WGK) {
        for (uint i=lid;i<WGM*WGK;i+=256){uint m=i/WGK,k=i%WGK;uint gr=rowBase+m,gk=k0+k;
            half hv=half(A[min(gr,M-1)*K+min(gk,K-1)]);
            As[m*WGK+k]=(gr<M&&gk<K)?hv:half(0.0f);}
        for (uint i=lid;i<WGK*WGN;i+=256){uint k=i/WGN,n=i%WGN;uint gk=k0+k,gc=colBase+n;
            half hv=B[min(gk,K-1)*N+min(gc,N-1)];
            Bs[k*WGN+n]=(gk<K&&gc<N)?hv:half(0.0f);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb=0;kb<WGK/8;kb++) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, As + (sgid*16)*WGK + kb*8, WGK);
            simdgroup_load(a1, As + (sgid*16+8)*WGK + kb*8, WGK);
            for (uint cb=0;cb<8;cb++) {
                simdgroup_half8x8 b;
                simdgroup_load(b, Bs + (kb*8)*WGN + cb*8, WGN);
                simdgroup_multiply_accumulate(acc[0][cb], a0, b, acc[0][cb]);
                simdgroup_multiply_accumulate(acc[1][cb], a1, b, acc[1][cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Write the two row-block halves through the 64-row staging tile.
    // Half r covers global rows rowBase + sgid*16 + r*8 .. +8, staged at
    // Cs rows sgid*8 .. +8.
    for (uint r=0;r<2;r++) {
        for (uint cb=0;cb<8;cb++)
            simdgroup_store(acc[r][cb], Cs + (sgid*8)*WGN + cb*8, WGN);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=lid;i<64*WGN;i+=256){
            uint cr=i/WGN,c=i%WGN;
            uint sg=cr/8, within=cr%8;
            uint gr=rowBase+sg*16+r*8+within, gc=colBase+c;
            if (gr<M&&gc<N){float v=Cs[cr*WGN+c]; if(hb) v+=bias[gc]; C[gr*N+gc]=v;}}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// v1 hand-tiled kernel with a half weight operand (rollback arm for the f16
// weight path when FT_METAL_SG_GEMM=0): identical to matmul_bias except the
// B tile widens half->float on load.
kernel void matmul_bias_h(
    device const float* A [[buffer(0)]], device const half* B [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* C [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    const uint M=dims.x,K=dims.y,N=dims.z; const uint hb=dims.w;
    threadgroup float As[BK][BM]; threadgroup float Bs[BK][BN];
    const uint tRow=lid/(BN/TN), tCol=lid%(BN/TN);
    const uint rowBase=gid.y*BM, colBase=gid.x*BN;
    float acc[TM][TN]; for (uint i=0;i<TM;i++) for (uint j=0;j<TN;j++) acc[i][j]=0.0f;
    for (uint k0=0;k0<K;k0+=BK) {
        for (uint i=lid;i<BM*BK;i+=256){uint m=i/BK,k=i%BK;uint gr=rowBase+m,gk=k0+k;
            float v=float(A[min(gr,M-1)*K+min(gk,K-1)]);
            As[k][m]=(gr<M&&gk<K)?v:0.0f;}
        for (uint i=lid;i<BK*BN;i+=256){uint k=i/BN,n=i%BN;uint gk=k0+k,gc=colBase+n;
            float v=float(B[min(gk,K-1)*N+min(gc,N-1)]);
            Bs[k][n]=(gk<K&&gc<N)?v:0.0f;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k=0;k<BK;k++){float aReg[TM],bReg[TN];
            for (uint i=0;i<TM;i++) aReg[i]=As[k][tRow*TM+i];
            for (uint j=0;j<TN;j++) bReg[j]=Bs[k][tCol*TN+j];
            for (uint i=0;i<TM;i++) for (uint j=0;j<TN;j++) acc[i][j]+=aReg[i]*bReg[j];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=0;i<TM;i++){uint gr=rowBase+tRow*TM+i; if(gr>=M) continue;
        for (uint j=0;j<TN;j++){uint gc=colBase+tCol*TN+j; if(gc<N){
            float v=acc[i][j]; if(hb) v+=bias[gc]; C[gr*N+gc]=v;}}}
}

// im2col for 1-D convolution over time: X[t_in, cin] -> Y[t_out, cin*k] with
// column index ci*k + kk (matches franken_whisper's nn::conv1d_wt gather).
// dims = (t_in, cin, stride, k); dims2 = (pad, t_out). grid = (cin*k, t_out).
kernel void im2col(
    device const float* X [[buffer(0)]], device float* Y [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], constant uint2& dims2 [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint t_in=dims.x, cin=dims.y, stride=dims.z, k=dims.w;
    const uint pad=dims2.x, t_out=dims2.y;
    const uint col=gid.x, o=gid.y;
    if (col>=cin*k || o>=t_out) return;
    const uint ci=col/k, kk=col%k;
    const uint p=o*stride+kk;               // position in the padded input
    const bool left_ok = p>=pad;
    const uint ti = left_ok ? (p-pad) : 0;  // clamped: load stays in-bounds
    const bool ok = left_ok && ti<t_in;
    float v = X[min(ti, t_in-1)*cin + ci];
    Y[o*(cin*k)+col] = ok ? v : 0.0f;
}

// The row kernels below run one simdgroup per row (the threadgroup is exactly
// one simdgroup), so a row reduces with one simd_sum/simd_max and no barrier.
// Each lane takes every w-th group of four elements, as packed_float4 since a
// row need not start on a 16-byte boundary, and the 0-3 elements after the
// last full group go to the first lanes.
inline float hsum(float4 v) { return v.x+v.y+v.z+v.w; }
inline float hmax(float4 v) { return max(max(v.x,v.y),max(v.z,v.w)); }

// Row layernorm over `cols`, affine: y = (x-mean)/sqrt(var+eps)*gamma + beta.
kernel void layernorm(
    device const float* X [[buffer(0)]], device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]], device float* Y [[buffer(3)]],
    constant uint2& dims [[buffer(4)]], constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint w [[threads_per_simdgroup]])
{
    const uint cols=dims.y, n4=cols/4, t=n4*4+lane;
    device const float* x=X+row*cols; device float* y=Y+row*cols;
    device const packed_float4* x4=(device const packed_float4*)x;
    device const packed_float4* g4=(device const packed_float4*)gamma;
    device const packed_float4* b4=(device const packed_float4*)beta;
    device packed_float4* y4=(device packed_float4*)y;
    float s=0.0f;
    for (uint c=lane;c<n4;c+=w) s+=hsum(float4(x4[c]));
    if (t<cols) s+=x[t];
    const float mean=simd_sum(s)/float(cols);
    float v=0.0f;
    for (uint c=lane;c<n4;c+=w) { float4 d=float4(x4[c])-mean; v+=dot(d,d); }
    if (t<cols) { float d=x[t]-mean; v+=d*d; }
    const float inv=rsqrt(simd_sum(v)/float(cols)+eps);
    for (uint c=lane;c<n4;c+=w) y4[c]=(float4(x4[c])-mean)*inv*float4(g4[c])+float4(b4[c]);
    if (t<cols) y[t]=(x[t]-mean)*inv*gamma[t]+beta[t];
}

// tanh-GELU (matches whisper.cpp GGML_GELU tanh form), for float and float4.
template <typename T> inline T gelu_of(T x)
{
    const float c=0.7978845608028654f; // sqrt(2/pi)
    // Match ggml GGML_GELU_FP16 clamp (x>=10 -> x, x<=-10 -> 0). Clamping the
    // argument is also essential numerically: for x >~ 10.7 it exceeds ~44 and
    // MSL tanh overflows to inf/inf = NaN.
    const T a=clamp(x,T(-10.0f),T(10.0f));
    T y=0.5f*x*(1.0f+tanh(c*(a+0.044715f*a*a*a)));
    y=select(y,x,x>=10.0f);
    return select(y,T(0.0f),x<=-10.0f);
}

// The elementwise kernels below take four columns per thread; grid =
// (ceil(cols/4), rows), and the last thread of a row does the 1-4 columns left.
// `bias` is a row vector of `cols`, read when `has_bias`; dims = (cols, has_bias).

// Y = gelu(X + bias).
kernel void gelu(device const float* X [[buffer(0)]], device const float* bias [[buffer(1)]],
    device float* Y [[buffer(2)]], constant uint2& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint cols=dims.x, c=gid.x*4, o=gid.y*cols+c;
    if (c+4<=cols) {
        float4 x=float4(*(device const packed_float4*)(X+o));
        if (dims.y) x+=float4(*(device const packed_float4*)(bias+c));
        *(device packed_float4*)(Y+o)=gelu_of(x);
    } else {
        for (uint i=0;c+i<cols;i++) Y[o+i]=gelu_of(X[o+i]+(dims.y?bias[c+i]:0.0f));
    }
}

// Residual: Y = A + B + bias.
kernel void addv(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* Y [[buffer(3)]],
    constant uint2& dims [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const uint cols=dims.x, c=gid.x*4, o=gid.y*cols+c;
    if (c+4<=cols) {
        float4 b=float4(*(device const packed_float4*)(B+o));
        if (dims.y) b+=float4(*(device const packed_float4*)(bias+c));
        *(device packed_float4*)(Y+o)=float4(*(device const packed_float4*)(A+o))+b;
    } else {
        for (uint i=0;c+i<cols;i++) Y[o+i]=A[o+i]+(B[o+i]+(dims.y?bias[c+i]:0.0f));
    }
}

// Y += bias, in place.
kernel void add_bias(device float* Y [[buffer(0)]], device const float* bias [[buffer(1)]],
    constant uint2& dims [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    const uint cols=dims.x, c=gid.x*4, o=gid.y*cols+c;
    if (c+4<=cols) {
        device packed_float4* y=(device packed_float4*)(Y+o);
        *y=float4(*y)+float4(*(device const packed_float4*)(bias+c));
    } else {
        for (uint i=0;c+i<cols;i++) Y[o+i]+=bias[c+i];
    }
}

// Row softmax over `cols`, numerically stable. Y may be X.
kernel void softmax(device const float* X [[buffer(0)]], device float* Y [[buffer(1)]],
    constant uint2& dims [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint w [[threads_per_simdgroup]])
{
    const uint cols=dims.y, n4=cols/4, t=n4*4+lane;
    device const float* x=X+row*cols; device float* y=Y+row*cols;
    device const packed_float4* x4=(device const packed_float4*)x;
    device packed_float4* y4=(device packed_float4*)y;
    float m=-INFINITY;
    for (uint c=lane;c<n4;c+=w) m=max(m,hmax(float4(x4[c])));
    if (t<cols) m=max(m,x[t]);
    m=simd_max(m);
    const bool ok=isfinite(m);
    float s=0.0f;
    for (uint c=lane;c<n4;c+=w) {
        float4 e=ok?exp(float4(x4[c])-m):float4(0.0f);
        e=select(float4(0.0f),e,isfinite(e)); y4[c]=e; s+=hsum(e);
    }
    if (t<cols) { float e=ok?exp(x[t]-m):0.0f; e=isfinite(e)?e:0.0f; y[t]=e; s+=e; }
    s=simd_sum(s);
    const float inv=(s>0.0f)?1.0f/s:0.0f;
    for (uint c=lane;c<n4;c+=w) y4[c]=float4(y4[c])*inv;
    if (t<cols) y[t]*=inv;
}

// Attention scores: S[h*seq+i, j] = scale * dot(Q[i, h*hd:h*hd+hd], K[j, h*hd:h*hd+hd]).
// dims = (seq, d_model, n_heads, head_dim). grid = (j, i, h).
kernel void attn_scores(
    device const float* Q [[buffer(0)]], device const float* K [[buffer(1)]],
    device float* S [[buffer(2)]], constant uint4& dims [[buffer(3)]],
    constant float& scale [[buffer(4)]], uint3 gid [[thread_position_in_grid]])
{
    uint seq=dims.x,d=dims.y,nh=dims.z,hd=dims.w; uint j=gid.x,i=gid.y,h=gid.z;
    if (i>=seq||j>=seq||h>=nh) return;
    float acc=0.0f; uint qo=i*d+h*hd, ko=j*d+h*hd;
    for (uint e=0;e<hd;e++) acc+=Q[qo+e]*K[ko+e];
    float s=acc*scale; S[(h*seq+i)*seq+j]=isfinite(s)?s:-1e30f;
}

// Attention context: O[i, h*hd+e] = sum_j S[h*seq+i, j] * V[j, h*hd+e].
// dims = (seq, d_model, n_heads, head_dim). grid = (e, i, h).
kernel void attn_context(
    device const float* S [[buffer(0)]], device const float* V [[buffer(1)]],
    device float* O [[buffer(2)]], constant uint4& dims [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint seq=dims.x,d=dims.y,nh=dims.z,hd=dims.w; uint e=gid.x,i=gid.y,h=gid.z;
    if (e>=hd||i>=seq||h>=nh) return;
    float acc=0.0f; uint so=(h*seq+i)*seq;
    for (uint jj=0;jj<seq;jj++) acc+=S[so+jj]*V[jj*d+h*hd+e];
    O[i*d+h*hd+e]=acc;
}

// FlashAttention (whisper head_dim = 64). One threadgroup per (query-block, head);
// FBQ threads each own one query. Streams K/V in FBK-blocks through threadgroup
// memory with an online (running max/sum) softmax and register accumulation — the
// [n_heads*seq, seq] scores matrix is never materialized. dims=(seq,d,n_heads,64).
#define FBQ 32
#define FBK 32
#define FHD 64
kernel void attn_flash(
    device const float* Q [[buffer(0)]], device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]], device float* O [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], constant float& scale [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    const uint seq=dims.x, d=dims.y; const uint h=tg.y; const uint qi=tg.x*FBQ+lid;
    float q[FHD]; for (uint e=0;e<FHD;e++) q[e]=(qi<seq)?Q[qi*d+h*FHD+e]:0.0f;
    float m=-INFINITY, l=0.0f; float acc[FHD]; for (uint e=0;e<FHD;e++) acc[e]=0.0f;
    threadgroup float Ks[FBK][FHD]; threadgroup float Vs[FBK][FHD];
    for (uint k0=0;k0<seq;k0+=FBK) {
        for (uint idx=lid; idx<FBK*FHD; idx+=FBQ) {
            uint kk=idx/FHD, e=idx%FHD; uint kj=k0+kk;
            Ks[kk][e]=(kj<seq)?K[kj*d+h*FHD+e]:0.0f;
            Vs[kk][e]=(kj<seq)?V[kj*d+h*FHD+e]:0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kmax=min((uint)FBK, seq-k0);
        for (uint kk=0;kk<kmax;kk++) {
            float s=0.0f; for (uint e=0;e<FHD;e++) s+=q[e]*Ks[kk][e]; s*=scale;
            float mn=max(m,s); float p=exp(s-mn); float corr=exp(m-mn);
            l=l*corr+p; for (uint e=0;e<FHD;e++) acc[e]=acc[e]*corr+p*Vs[kk][e];
            m=mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (qi<seq){ float inv=(l>0.0f)?1.0f/l:0.0f; for (uint e=0;e<FHD;e++) O[qi*d+h*FHD+e]=acc[e]*inv; }
}

// FlashAttention v2 (head_dim = 64): float4-vectorized q/K/V with a wider
// threadgroup (64 queries per TG) for occupancy. Same online-softmax math as
// attn_flash; per-thread state is float4[16] q + float4[16] acc.
#define F2Q 64
#define F2K 64
kernel void attn_flash2(
    device const float* Q [[buffer(0)]], device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]], device float* O [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], constant float& scale [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    const uint seq=dims.x, d=dims.y; const uint h=tg.y; const uint qi=tg.x*F2Q+lid;
    device const float4* Q4 = (device const float4*)(Q);
    const uint d4 = d/4;
    // Clamp source rows so edge-threadgroup device loads stay in-bounds
    // (a guarded-ternary OOB address can still be speculated), then zero.
    const uint qr = min(qi, seq-1);
    float4 q[16];
    for (uint e=0;e<16;e++){float4 v=Q4[qr*d4 + (h*FHD)/4 + e]; q[e]=(qi<seq)?v:float4(0.0f);}
    float m=-INFINITY, l=0.0f; float4 acc[16]; for (uint e=0;e<16;e++) acc[e]=float4(0.0f);
    threadgroup half4 Ks[F2K][16]; threadgroup half4 Vs[F2K][16];
    device const float4* K4 = (device const float4*)(K);
    device const float4* V4 = (device const float4*)(V);
    for (uint k0=0;k0<seq;k0+=F2K) {
        for (uint idx=lid; idx<F2K*16; idx+=F2Q) {
            uint kk=idx/16, e=idx%16; uint kj=k0+kk; uint kr=min(kj,seq-1);
            float4 kv=K4[kr*d4 + (h*FHD)/4 + e];
            float4 vv=V4[kr*d4 + (h*FHD)/4 + e];
            Ks[kk][e]=(kj<seq)?half4(kv):half4(0.0h);
            Vs[kk][e]=(kj<seq)?half4(vv):half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kmax=min((uint)F2K, seq-k0);
        // Block-online softmax: score 4 keys, then rescale the accumulator
        // ONCE for the block — the per-key rescale (16 float4 FMAs each) is
        // the serial dependency that starves the ALUs otherwise.
        uint kk=0;
        for (; kk+4<=kmax; kk+=4) {
            float s[4];
            for (uint u=0;u<4;u++) {
                float4 s4=float4(0.0f);
                for (uint e=0;e<16;e++) s4=fma(q[e],float4(Ks[kk+u][e]),s4);
                s[u]=(s4.x+s4.y+s4.z+s4.w)*scale;
            }
            float bm=max(max(s[0],s[1]),max(s[2],s[3]));
            float mn=max(m,bm); float corr=exp(m-mn);
            float p0=exp(s[0]-mn),p1=exp(s[1]-mn),p2=exp(s[2]-mn),p3=exp(s[3]-mn);
            l=l*corr+p0+p1+p2+p3;
            for (uint e=0;e<16;e++) {
                float4 a=acc[e]*corr;
                a=fma(float4(p0),float4(Vs[kk][e]),a);
                a=fma(float4(p1),float4(Vs[kk+1][e]),a);
                a=fma(float4(p2),float4(Vs[kk+2][e]),a);
                a=fma(float4(p3),float4(Vs[kk+3][e]),a);
                acc[e]=a;
            }
            m=mn;
        }
        for (; kk<kmax; kk++) {
            float4 s4=float4(0.0f);
            for (uint e=0;e<16;e++) s4=fma(q[e],float4(Ks[kk][e]),s4);
            float s=(s4.x+s4.y+s4.z+s4.w)*scale;
            float mn=max(m,s); float p=exp(s-mn); float corr=exp(m-mn);
            l=l*corr+p;
            for (uint e=0;e<16;e++) acc[e]=acc[e]*corr+p*float4(Vs[kk][e]);
            m=mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (qi<seq){
        float inv=(l>0.0f)?1.0f/l:0.0f;
        device float4* O4=(device float4*)(O);
        for (uint e=0;e<16;e++) O4[qi*d4 + (h*FHD)/4 + e]=acc[e]*inv;
    }
}
"#;

struct Pipes {
    device: Device,
    queue: metal::CommandQueue,
    matmul_bias: ComputePipelineState,
    matmul_bias_sg: ComputePipelineState,
    matmul_bias_sgh: ComputePipelineState,
    matmul_bias_sgh_wide: ComputePipelineState,
    matmul_bias_h: ComputePipelineState,
    layernorm: ComputePipelineState,
    gelu: ComputePipelineState,
    addv: ComputePipelineState,
    add_bias: ComputePipelineState,
    softmax: ComputePipelineState,
    attn_scores: ComputePipelineState,
    attn_context: ComputePipelineState,
    attn_flash: ComputePipelineState,
    attn_flash2: ComputePipelineState,
    im2col: ComputePipelineState,
    /// Whether [`mps`] can run its products on this device and macOS.
    mps: bool,
}
unsafe impl Send for Pipes {}
unsafe impl Sync for Pipes {}

impl Pipes {
    /// The w16 GEMM kernel this process's switches select.
    fn w16_kernel(&self) -> W16Kernel {
        if env_is("FT_METAL_SG_GEMM", "0") {
            W16Kernel::V1
        } else if env_is("FT_METAL_SG_WIDE", "1") {
            W16Kernel::Wide
        } else if self.mps && !env_is("FT_METAL_MPS", "0") {
            W16Kernel::Mps
        } else {
            W16Kernel::Sgh
        }
    }

    /// The attention kernels this process's switches select.
    fn attn_kernel(&self) -> AttnKernel {
        if env_is("FT_METAL_FLASH_V1", "1") {
            AttnKernel::FlashV1
        } else if self.mps && !env_is("FT_METAL_MPS", "0") {
            AttnKernel::Mps
        } else {
            AttnKernel::Flash
        }
    }
}

/// Where [`EncoderGpu`] rounds to f16 with the kernels this process selects.
/// Its projection weights are f16 always; everything not named here is f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderRounding {
    /// The activations entering each linear and conv-stem product.
    pub activations: bool,
    /// The keys and values entering attention.
    pub keys_values: bool,
}

/// The [`EncoderRounding`] of an encoder with heads of `head_dim`; `None`
/// without a usable GPU. The switches are read on every call, as each op reads
/// them.
#[must_use]
pub fn encoder_rounding(head_dim: usize) -> Option<EncoderRounding> {
    let p = pipes()?;
    Some(EncoderRounding {
        activations: matches!(p.w16_kernel(), W16Kernel::Sgh | W16Kernel::Wide),
        keys_values: head_dim == FLASH_HEAD_DIM && p.attn_kernel() == AttnKernel::Flash,
    })
}

/// The default device. Buffers need no more than this, so weights can be
/// uploaded while another thread compiles the kernels of [`pipes`].
fn device() -> Option<&'static Device> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    DEVICE.get_or_init(Device::system_default).as_ref()
}

static PIPES: OnceLock<Option<Pipes>> = OnceLock::new();

fn pipes() -> Option<&'static Pipes> {
    PIPES
        .get_or_init(|| {
            let device = device()?.clone();
            let lib = device
                .new_library_with_source(SRC, &CompileOptions::new())
                .ok()?;
            let p = |n: &str| -> Option<ComputePipelineState> {
                let f = lib.get_function(n, None).ok()?;
                let d = ComputePipelineDescriptor::new();
                d.set_compute_function(Some(&f));
                device
                    .new_compute_pipeline_state_with_function(d.compute_function()?)
                    .ok()
            };
            Some(Pipes {
                matmul_bias: p("matmul_bias")?,
                matmul_bias_sg: p("matmul_bias_sg")?,
                matmul_bias_sgh: p("matmul_bias_sgh")?,
                matmul_bias_sgh_wide: p("matmul_bias_sgh_wide")?,
                matmul_bias_h: p("matmul_bias_h")?,
                layernorm: p("layernorm")?,
                gelu: p("gelu")?,
                addv: p("addv")?,
                add_bias: p("add_bias")?,
                softmax: p("softmax")?,
                attn_scores: p("attn_scores")?,
                attn_context: p("attn_context")?,
                attn_flash: p("attn_flash")?,
                attn_flash2: p("attn_flash2")?,
                im2col: p("im2col")?,
                mps: mps::supported(&device),
                queue: device.new_command_queue(),
                device,
            })
        })
        .as_ref()
}

/// A `[rows, cols]` row-major f32 tensor resident in GPU (unified) memory.
#[derive(Debug)]
pub struct GpuTensor {
    buf: Buffer,
    pub rows: usize,
    pub cols: usize,
}

impl GpuTensor {
    /// Upload a row-major `[rows, cols]` slice to a resident GPU buffer.
    pub fn upload(data: &[f32], rows: usize, cols: usize) -> Result<GpuTensor, Error> {
        let device = device().ok_or(Error::Unavailable)?;
        if data.len() != rows * cols {
            return Err(Error::Kernel(format!(
                "upload shape: {} != {rows}x{cols}",
                data.len()
            )));
        }
        Ok(GpuTensor {
            buf: device.new_buffer_with_data(
                data.as_ptr() as *const _,
                (data.len() * 4).max(4) as u64,
                SHARED,
            ),
            rows,
            cols,
        })
    }

    /// Read this tensor back into a `Vec<f32>` (row-major).
    pub fn download(&self) -> Vec<f32> {
        let n = self.rows * self.cols;
        let out = unsafe { std::slice::from_raw_parts(self.buf.contents() as *const f32, n) };
        out.to_vec()
    }

    /// The whole tensor, for an [`mps::Product`].
    fn view(&self) -> mps::View<'_> {
        mps::View {
            buffer: &self.buf,
            ty: mps::DataType::Float32,
            start: 0,
            rows: self.rows,
            cols: self.cols,
            stride: self.cols,
        }
    }

    /// Columns `first..first + cols` of every row, for an [`mps::Product`].
    fn columns(&self, first: usize, cols: usize) -> mps::View<'_> {
        mps::View {
            start: first,
            cols,
            ..self.view()
        }
    }
}

/// A `[rows, cols]` row-major **f16** tensor resident in GPU memory, for
/// weights: uploaded once via f32→f16 conversion (bit-identical to the
/// per-tile conversion the f32-operand kernels perform), halving resident
/// weight bytes and per-window weight bandwidth.
#[derive(Debug)]
pub struct GpuWeightF16 {
    buf: Buffer,
    pub rows: usize,
    pub cols: usize,
}

impl GpuWeightF16 {
    /// Convert a row-major f32 slice to f16 and upload it once.
    pub fn upload(data: &[f32], rows: usize, cols: usize) -> Result<GpuWeightF16, Error> {
        if data.len() != rows * cols {
            return Err(Error::Kernel(format!(
                "upload_f16 shape: {} != {rows}x{cols}",
                data.len()
            )));
        }
        Self::filled(rows, cols, |halves| halves.convert_from_f32_slice(data))
    }

    /// Upload the transpose of a row-major `[rows, cols]` matrix of
    /// little-endian f16, the layout checkpoints store, as `[cols, rows]`. The
    /// values are copied bit for bit, with no f32 copy in between.
    pub fn upload_transposed(raw: &[u8], rows: usize, cols: usize) -> Result<GpuWeightF16, Error> {
        if raw.len() != rows * cols * 2 {
            return Err(Error::Kernel(format!(
                "upload_transposed shape: {} bytes != {rows}x{cols} f16",
                raw.len()
            )));
        }
        const TILE: usize = 64;
        let (values, _) = raw.as_chunks::<2>();
        Self::filled(cols, rows, |halves| {
            // Tiles keep both the rows read and the rows written in cache.
            for r0 in (0..rows).step_by(TILE) {
                let tile_rows = r0..(r0 + TILE).min(rows);
                for c0 in (0..cols).step_by(TILE) {
                    for c in c0..(c0 + TILE).min(cols) {
                        let out = &mut halves[c * rows..][tile_rows.clone()];
                        for (o, r) in out.iter_mut().zip(tile_rows.clone()) {
                            *o = half::f16::from_le_bytes(values[r * cols + c]);
                        }
                    }
                }
            }
        })
    }

    /// A new `[rows, cols]` tensor holding what `fill` writes.
    fn filled(
        rows: usize,
        cols: usize,
        fill: impl FnOnce(&mut [half::f16]),
    ) -> Result<GpuWeightF16, Error> {
        let device = device().ok_or(Error::Unavailable)?;
        let n = rows * cols;
        let buf = device.new_buffer((n * 2).max(4) as u64, SHARED);
        let contents = buf.contents().cast::<half::f16>();
        if contents.is_null() {
            return Err(Error::Kernel(format!(
                "no memory for a {rows}x{cols} f16 tensor"
            )));
        }
        // SAFETY: a new shared buffer of at least `n` f16, page aligned and
        // zeroed, that neither the GPU nor anyone else uses yet.
        fill(unsafe { std::slice::from_raw_parts_mut(contents, n) });
        Ok(GpuWeightF16 { buf, rows, cols })
    }

    /// This tensor as row-major f32, which holds every f16 exactly.
    #[must_use]
    pub fn download(&self) -> Vec<f32> {
        // SAFETY: the buffer is this long, holds f16 since [`Self::filled`], and
        // nothing writes to it after that: the GPU only reads weights.
        let halves = unsafe {
            std::slice::from_raw_parts(
                self.buf.contents().cast::<half::f16>(),
                self.buf.length() as usize / 2,
            )
        };
        let mut out = vec![0.0; self.rows * self.cols];
        halves[..out.len()].convert_to_f32_slice(&mut out);
        out
    }

    /// The whole tensor, for an [`mps::Product`].
    fn view(&self) -> mps::View<'_> {
        mps::View {
            buffer: &self.buf,
            ty: mps::DataType::Float16,
            start: 0,
            rows: self.rows,
            cols: self.cols,
            stride: self.cols,
        }
    }
}

/// Apple's own matrix product, `MPSMatrixMultiplication`, encoded into this
/// module's command buffers. On an M4 Pro it runs the encoder's shapes at
/// 6.4-7.0 TFLOPS, about three times the simdgroup kernels above.
// objc's `msg_send!` tests a cfg that this crate does not declare.
#[allow(unexpected_cfgs)]
mod mps {
    use foreign_types::ForeignTypeRef;
    use metal::{BufferRef, CommandBufferRef, DeviceRef, MTLGPUFamily, NSUInteger};
    use objc::{
        Encode, Encoding, class, msg_send,
        rc::autoreleasepool,
        runtime::{BOOL, NO, Object, YES},
        sel, sel_impl,
    };
    use std::ptr::NonNull;

    #[link(name = "MetalPerformanceShaders", kind = "framework")]
    unsafe extern "C" {
        fn MPSSupportsMTLDevice(device: *mut Object) -> BOOL;
    }

    /// `MPSDataType`: the float bit plus the width in bits.
    #[derive(Clone, Copy)]
    #[repr(u32)]
    pub(super) enum DataType {
        Float32 = 0x1000_0000 | 32,
        Float16 = 0x1000_0000 | 16,
    }

    impl DataType {
        fn bytes(self) -> usize {
            match self {
                DataType::Float32 => 4,
                DataType::Float16 => 2,
            }
        }
    }

    /// An Objective-C object this code owns one reference to.
    struct Owned(NonNull<Object>);

    impl Drop for Owned {
        fn drop(&mut self) {
            // SAFETY: `self.0` came from an `alloc`/`init` pair, whose one
            // reference is given up here and nowhere else.
            let () = unsafe { msg_send![self.0.as_ptr(), release] };
        }
    }

    /// `NSOperatingSystemVersion`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct OsVersion {
        major: isize,
        minor: isize,
        patch: isize,
    }

    unsafe impl Encode for OsVersion {
        fn encode() -> Encoding {
            unsafe { Encoding::from_str("{?=qqq}") }
        }
    }

    /// Whether [`Product`]s may run on `device`.
    ///
    /// MPS aborts the process when it is given element types it does not take,
    /// and Apple documents no list of them, so this admits only systems where
    /// f32 x f16 -> f32 is known to work: M1 or newer from macOS 13 on, the
    /// current release when llama.cpp's first Metal backend (2023) shipped
    /// that combination.
    pub(super) fn supported(device: &DeviceRef) -> bool {
        let oldest = OsVersion {
            major: 13,
            minor: 0,
            patch: 0,
        };
        // SAFETY: `NSProcessInfo.processInfo` always exists, and the device
        // pointer is valid for the length of the call.
        let (recent, takes_device): (BOOL, BOOL) = autoreleasepool(|| unsafe {
            let info: *mut Object = msg_send![class!(NSProcessInfo), processInfo];
            (
                msg_send![info, isOperatingSystemAtLeastVersion: oldest],
                MPSSupportsMTLDevice(device.as_ptr().cast()),
            )
        });
        recent != NO && takes_device != NO && device.supports_family(MTLGPUFamily::Apple7)
    }

    /// A row-major `[rows, cols]` part of a buffer.
    #[derive(Clone, Copy)]
    pub(super) struct View<'a> {
        pub(super) buffer: &'a BufferRef,
        pub(super) ty: DataType,
        /// Index of the first element.
        pub(super) start: usize,
        pub(super) rows: usize,
        pub(super) cols: usize,
        /// Elements from the start of one row to the start of the next.
        pub(super) stride: usize,
    }

    impl View<'_> {
        /// The `MPSMatrix` over this view; `None` when the view is empty or
        /// reaches past the end of its buffer, which MPS would abort on.
        fn matrix(&self) -> Option<Owned> {
            let end = self.start + self.rows.checked_sub(1)? * self.stride + self.cols;
            if self.cols == 0
                || self.stride < self.cols
                || (end * self.ty.bytes()) as NSUInteger > self.buffer.length()
            {
                return None;
            }
            // SAFETY: the view lies inside its buffer, and the matrix keeps its
            // own reference to the buffer.
            unsafe {
                let shape: *mut Object = msg_send![
                    class!(MPSMatrixDescriptor),
                    matrixDescriptorWithRows: self.rows as NSUInteger
                    columns: self.cols as NSUInteger
                    rowBytes: (self.stride * self.ty.bytes()) as NSUInteger
                    dataType: self.ty as u32
                ];
                let new: *mut Object = msg_send![class!(MPSMatrix), alloc];
                let new: *mut Object = msg_send![
                    new,
                    initWithBuffer: self.buffer.as_ptr()
                    offset: (self.start * self.ty.bytes()) as NSUInteger
                    descriptor: shape
                ];
                NonNull::new(new).map(Owned)
            }
        }
    }

    /// An `MPSMatrixMultiplication` for `out[m, n] = scale * left[m, k] ·
    /// right[k, n]`.
    ///
    /// Not kept beyond an op: Apple allows one thread at a time to use a kernel
    /// object, and calls them cheap to make.
    pub(super) struct Product {
        kernel: Owned,
        shape: (usize, usize, usize),
        /// `right` is stored as `[n, k]`.
        transposed: bool,
    }

    impl Product {
        pub(super) fn new(
            device: &DeviceRef,
            (m, k, n): (usize, usize, usize),
            transposed: bool,
            scale: f64,
        ) -> Option<Product> {
            if m == 0 || k == 0 || n == 0 {
                return None;
            }
            // SAFETY: a plain `alloc`/`init` pair, with the device valid for
            // the length of the call.
            let kernel = unsafe {
                let new: *mut Object = msg_send![class!(MPSMatrixMultiplication), alloc];
                let new: *mut Object = msg_send![
                    new,
                    initWithDevice: device.as_ptr()
                    transposeLeft: NO
                    transposeRight: if transposed { YES } else { NO }
                    resultRows: m as NSUInteger
                    resultColumns: n as NSUInteger
                    interiorColumns: k as NSUInteger
                    alpha: scale
                    beta: 0.0f64
                ];
                NonNull::new(new).map(Owned)?
            };
            Some(Product {
                kernel,
                shape: (m, k, n),
                transposed,
            })
        }

        /// Encode the product. Returns false, with nothing encoded, when a view
        /// does not have the shape this kernel was made for.
        pub(super) fn encode(
            &self,
            cmd: &CommandBufferRef,
            left: View,
            right: View,
            out: View,
        ) -> bool {
            let (m, k, n) = self.shape;
            let stored = if self.transposed { (n, k) } else { (k, n) };
            if (left.rows, left.cols) != (m, k)
                || (right.rows, right.cols) != stored
                || (out.rows, out.cols) != (m, n)
            {
                return false;
            }
            autoreleasepool(|| {
                let (Some(left), Some(right), Some(out)) =
                    (left.matrix(), right.matrix(), out.matrix())
                else {
                    return false;
                };
                // SAFETY: the matrices have the shapes the kernel was made for,
                // and the command buffer keeps what the kernel needs alive.
                let () = unsafe {
                    msg_send![
                        self.kernel.0.as_ptr(),
                        encodeToCommandBuffer: cmd.as_ptr()
                        leftMatrix: left.0.as_ptr()
                        rightMatrix: right.0.as_ptr()
                        resultMatrix: out.0.as_ptr()
                    ]
                };
                true
            })
        }
    }
}

/// Which w16 GEMM kernel to encode (see [`Batch::matmul_bias_w16`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum W16Kernel {
    /// Apple's `MPSMatrixMultiplication` (default where [`mps`] is supported).
    Mps,
    /// simdgroup 64x64 tiles (`FT_METAL_MPS=0`, or no usable MPS).
    Sgh,
    /// simdgroup 128x64 wide tiles (experiment, `FT_METAL_SG_WIDE=1`).
    Wide,
    /// v1 hand-tiled layout (rollback, `FT_METAL_SG_GEMM=0`).
    V1,
}

/// Which attention kernels to encode (see [`Batch::mha`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum AttnKernel {
    /// Two [`mps`] products and a softmax per head (default where supported).
    Mps,
    /// Online-softmax kernel for head width 64, f16 keys and values
    /// (`FT_METAL_MPS=0`, or no usable MPS). Other widths take three kernels
    /// over all heads at once.
    Flash,
    /// The scalar f32 version of `Flash` (rollback, `FT_METAL_FLASH_V1=1`).
    FlashV1,
}

/// The head width the flash kernels are written for (every whisper model's).
const FLASH_HEAD_DIM: usize = 64;

/// Whether the environment variable `name` is set to `value`.
fn env_is(name: &str, value: &str) -> bool {
    std::env::var(name).ok().as_deref() == Some(value)
}

/// True iff the fused-op pipelines are available (Apple Silicon macOS).
pub fn is_available() -> bool {
    pipes().is_some()
}

/// Buffers of intermediates that no op still to be encoded reads. A new buffer
/// costs the GPU a page fault for every page it first writes, so an encoder
/// that writes its layers into one small set of buffers is faster than one that
/// takes new ones for each op, and holds about 0.1 GB instead of 1 GB.
#[derive(Clone, Default)]
struct Spare(std::rc::Rc<std::cell::RefCell<Vec<Buffer>>>);

impl Spare {
    fn put(&self, tensor: GpuTensor) {
        self.0.borrow_mut().push(tensor.buf);
    }

    fn take(&self, bytes: u64) -> Option<Buffer> {
        let mut free = self.0.borrow_mut();
        let i = free.iter().position(|b| b.length() == bytes)?;
        Some(free.swap_remove(i))
    }
}

/// A sequence of GPU ops encoded into one command buffer; committed once at
/// [`finish`](Batch::finish). Each op appends a compute encoder whose output is
/// a resident [`GpuTensor`] that later ops read — no CPU readback between ops.
pub struct Batch<'a> {
    p: &'a Pipes,
    cmd: &'a CommandBufferRef,
    spare: Spare,
}

impl<'a> Batch<'a> {
    /// Begin a batch. Ops encode until [`finish`](Batch::finish).
    pub fn new() -> Result<Batch<'static>, Error> {
        Self::reusing(&Spare::default())
    }

    /// Begin a batch that writes into the buffers in `spare` first. Every
    /// command buffer that used them must have ended.
    fn reusing(spare: &Spare) -> Result<Batch<'static>, Error> {
        let p = pipes().ok_or(Error::Unavailable)?;
        let cmd = p.queue.new_command_buffer();
        Ok(Batch {
            p,
            cmd,
            spare: spare.clone(),
        })
    }

    /// The tensor an op writes, with undefined contents.
    fn output(&self, rows: usize, cols: usize) -> GpuTensor {
        let bytes = (rows * cols * 4).max(4) as u64;
        let buf = self
            .spare
            .take(bytes)
            .unwrap_or_else(|| self.p.device.new_buffer(bytes, SHARED));
        GpuTensor { buf, rows, cols }
    }

    /// Give up `tensors`, whose buffers later ops may then write into: call it
    /// once every op that reads them is encoded. Metal tracks which encoders use
    /// a buffer, so the ops already encoded still read what they were given.
    pub fn recycle<const N: usize>(&self, tensors: [GpuTensor; N]) {
        for tensor in tensors {
            self.spare.put(tensor);
        }
    }

    fn u32buf(&self, v: &[u32]) -> Buffer {
        self.p
            .device
            .new_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, SHARED)
    }

    /// Encode a row kernel: one threadgroup per row, exactly one simdgroup wide
    /// (what `layernorm` and `softmax` reduce over).
    fn dispatch_rows(&self, pso: &ComputePipelineState, bufs: &[&Buffer], rows: usize) {
        let enc = self.cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pso);
        for (i, buf) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(buf), 0);
        }
        enc.dispatch_thread_groups(
            MTLSize::new(rows as u64, 1, 1),
            MTLSize::new(pso.thread_execution_width(), 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode an elementwise kernel over `rows x cols`, four columns a thread.
    fn dispatch_quads(
        &self,
        pso: &ComputePipelineState,
        bufs: &[&Buffer],
        (rows, cols): (usize, usize),
    ) {
        let enc = self.cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pso);
        for (i, buf) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(buf), 0);
        }
        enc.dispatch_threads(
            MTLSize::new(cols.div_ceil(4) as u64, rows as u64, 1),
            MTLSize::new(32, 8, 1),
        );
        enc.end_encoding();
    }

    /// `out[rows_a, cols_b] = a[rows_a, cols_a] · w[cols_a, cols_b] (+ bias)`.
    ///
    /// Dispatches the `simdgroup_matrix` kernel by default; the hand-tiled v1
    /// kernel stays behind `FT_METAL_SG_GEMM=0` for A/B and rollback.
    pub fn matmul_bias(&self, a: &GpuTensor, w: &GpuTensor, bias: Option<&GpuTensor>) -> GpuTensor {
        let (m, k, n) = (a.rows, a.cols, w.cols);
        let out = self.output(m, n);
        let dims = self.u32buf(&[m as u32, k as u32, n as u32, bias.is_some() as u32]);
        let zero = self.p.device.new_buffer(4, SHARED);
        let bb = bias.map_or(&zero, |b| &b.buf);
        let v1 = matches!(std::env::var("FT_METAL_SG_GEMM").ok().as_deref(), Some("0"));
        let enc = self.cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(if v1 {
            &self.p.matmul_bias
        } else {
            &self.p.matmul_bias_sg
        });
        enc.set_buffer(0, Some(&a.buf), 0);
        enc.set_buffer(1, Some(&w.buf), 0);
        enc.set_buffer(2, Some(bb), 0);
        enc.set_buffer(3, Some(&out.buf), 0);
        enc.set_buffer(4, Some(&dims), 0);
        // Both kernels use 64x64 output tiles with 256-thread threadgroups.
        let tg = MTLSize::new(n.div_ceil(64) as u64, m.div_ceil(64) as u64, 1);
        enc.dispatch_thread_groups(tg, MTLSize::new(256, 1, 1));
        enc.end_encoding();
        out
    }

    /// `matmul_bias` with a resident **f16** weight operand, at half the weight
    /// bandwidth.
    ///
    /// Apple's `MPSMatrixMultiplication` computes the product, on f32
    /// activations, from macOS 13 on. Before that, or with `FT_METAL_MPS=0`,
    /// this module's simdgroup kernel does; it rounds the activations to f16
    /// and is bit-identical to the f32-weight kernels (they convert B to f16
    /// per tile anyway). `FT_METAL_SG_WIDE=1` selects its 128x64 variant and
    /// `FT_METAL_SG_GEMM=0` the v1-layout arm.
    pub fn matmul_bias_w16(
        &self,
        a: &GpuTensor,
        w: &GpuWeightF16,
        bias: Option<&GpuTensor>,
    ) -> GpuTensor {
        self.matmul_bias_w16_with(a, w, bias, self.p.w16_kernel())
    }

    /// Encode one w16 GEMM with an explicit kernel choice (testable without
    /// process-global env mutation).
    fn matmul_bias_w16_with(
        &self,
        a: &GpuTensor,
        w: &GpuWeightF16,
        bias: Option<&GpuTensor>,
        kernel: W16Kernel,
    ) -> GpuTensor {
        let (m, k, n) = (a.rows, a.cols, w.cols);
        let out = self.output(m, n);
        if kernel == W16Kernel::Mps
            && let Some(product) = mps::Product::new(&self.p.device, (m, k, n), false, 1.0)
            && product.encode(self.cmd, a.view(), w.view(), out.view())
        {
            if let Some(bias) = bias {
                self.add_bias(&out, bias);
            }
            return out;
        }
        let dims = self.u32buf(&[m as u32, k as u32, n as u32, bias.is_some() as u32]);
        let zero = self.p.device.new_buffer(4, SHARED);
        let bb = bias.map_or(&zero, |b| &b.buf);
        let enc = self.cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(match kernel {
            W16Kernel::V1 => &self.p.matmul_bias_h,
            W16Kernel::Wide => &self.p.matmul_bias_sgh_wide,
            W16Kernel::Mps | W16Kernel::Sgh => &self.p.matmul_bias_sgh,
        });
        enc.set_buffer(0, Some(&a.buf), 0);
        enc.set_buffer(1, Some(&w.buf), 0);
        enc.set_buffer(2, Some(bb), 0);
        enc.set_buffer(3, Some(&out.buf), 0);
        enc.set_buffer(4, Some(&dims), 0);
        let rows_per_tg = if matches!(kernel, W16Kernel::Wide) {
            128
        } else {
            64
        };
        let tg = MTLSize::new(n.div_ceil(64) as u64, m.div_ceil(rows_per_tg) as u64, 1);
        enc.dispatch_thread_groups(tg, MTLSize::new(256, 1, 1));
        enc.end_encoding();
        out
    }

    /// Add the row vector `bias` to every row of `y`, in place.
    fn add_bias(&self, y: &GpuTensor, bias: &GpuTensor) {
        let dims = self.u32buf(&[y.cols as u32, 1]);
        self.dispatch_quads(
            &self.p.add_bias,
            &[&y.buf, &bias.buf, &dims],
            (y.rows, y.cols),
        );
    }

    /// im2col for a 1-D convolution over time: `x[t_in, cin]` →
    /// `[t_out, cin*k]` with column index `ci*k + kk` (the layout
    /// `matmul_bias*` consume as A), zero-padded by `pad` on both sides.
    pub fn im2col(&self, x: &GpuTensor, k: usize, stride: usize, pad: usize) -> GpuTensor {
        let (t_in, cin) = (x.rows, x.cols);
        let t_out = (t_in + 2 * pad - k) / stride + 1;
        let out = self.output(t_out, cin * k);
        let dims = self.u32buf(&[t_in as u32, cin as u32, stride as u32, k as u32]);
        let dims2 = self.u32buf(&[pad as u32, t_out as u32]);
        let enc = self.cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.p.im2col);
        enc.set_buffer(0, Some(&x.buf), 0);
        enc.set_buffer(1, Some(&out.buf), 0);
        enc.set_buffer(2, Some(&dims), 0);
        enc.set_buffer(3, Some(&dims2), 0);
        enc.dispatch_threads(
            MTLSize::new((cin * k) as u64, t_out as u64, 1),
            MTLSize::new(32, 8, 1),
        );
        enc.end_encoding();
        out
    }

    /// Row layernorm with affine `gamma`/`beta` (length `cols`), `eps`.
    pub fn layernorm(
        &self,
        x: &GpuTensor,
        gamma: &GpuTensor,
        beta: &GpuTensor,
        eps: f32,
    ) -> GpuTensor {
        let out = self.output(x.rows, x.cols);
        let dims = self.u32buf(&[x.rows as u32, x.cols as u32]);
        let epsb = self
            .p
            .device
            .new_buffer_with_data((&eps as *const f32) as *const _, 4, SHARED);
        self.dispatch_rows(
            &self.p.layernorm,
            &[&x.buf, &gamma.buf, &beta.buf, &out.buf, &dims, &epsb],
            x.rows,
        );
        out
    }

    /// tanh-GELU of `x (+ bias)`, elementwise; `bias` is a row vector. Taking a
    /// linear's bias here saves a pass over its output.
    pub fn gelu(&self, x: &GpuTensor, bias: Option<&GpuTensor>) -> GpuTensor {
        let out = self.output(x.rows, x.cols);
        let dims = self.u32buf(&[x.cols as u32, bias.is_some() as u32]);
        let bias = bias.map_or(&dims, |b| &b.buf);
        self.dispatch_quads(
            &self.p.gelu,
            &[&x.buf, bias, &out.buf, &dims],
            (x.rows, x.cols),
        );
        out
    }

    /// Elementwise residual add `a + b (+ bias)`; `bias` is a row vector, added
    /// to `b` first.
    pub fn add(&self, a: &GpuTensor, b: &GpuTensor, bias: Option<&GpuTensor>) -> GpuTensor {
        let out = self.output(a.rows, a.cols);
        let dims = self.u32buf(&[a.cols as u32, bias.is_some() as u32]);
        let bias = bias.map_or(&dims, |b| &b.buf);
        self.dispatch_quads(
            &self.p.addv,
            &[&a.buf, &b.buf, bias, &out.buf, &dims],
            (a.rows, a.cols),
        );
        out
    }

    /// Numerically-stable row softmax over `cols`.
    pub fn softmax(&self, x: &GpuTensor) -> GpuTensor {
        let out = self.output(x.rows, x.cols);
        self.softmax_into(x, &out);
        out
    }

    /// [`softmax`](Batch::softmax) into `out`, which may be `x` itself: the
    /// kernel reads each element before it writes that element.
    fn softmax_into(&self, x: &GpuTensor, out: &GpuTensor) {
        let dims = self.u32buf(&[x.rows as u32, x.cols as u32]);
        self.dispatch_rows(&self.p.softmax, &[&x.buf, &out.buf, &dims], x.rows);
    }

    /// Multi-head self-attention: per-token `q`/`k`/`v` `[seq, d_model]` →
    /// `concat_h( softmax(q_h·k_hᵀ / √head_dim) · v_h )` → `[seq, d_model]`.
    ///
    /// Two `MPSMatrixMultiplication`s and a softmax per head, all in f32, from
    /// macOS 13 on. Before that, or with `FT_METAL_MPS=0`, head width 64 takes
    /// the online-softmax kernel with f16 keys and values (`FT_METAL_FLASH_V1=1`
    /// selects its scalar f32 version).
    pub fn mha(&self, q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, n_heads: usize) -> GpuTensor {
        self.mha_with(q, k, v, n_heads, self.p.attn_kernel())
    }

    /// Attention from [`mps`] products, one head after the other. `None` when
    /// MPS makes no kernel for the shape; `out` is then not to be read.
    ///
    /// Every head uses the same scores buffer, so at whisper's 1,500 positions
    /// it is 9 MB and stays in the system cache. Encoding all heads side by
    /// side takes 180 MB for turbo and is a third slower on an M4 Pro (5.0
    /// against 3.8 ms per layer), since the products then wait on memory.
    fn mha_mps(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        n_heads: usize,
    ) -> Option<GpuTensor> {
        let (seq, d) = (q.rows, q.cols);
        let hd = d / n_heads;
        let device = &self.p.device;
        let score = mps::Product::new(
            device,
            (seq, hd, seq),
            true,
            1.0 / f64::from(hd as u32).sqrt(),
        )?;
        let context = mps::Product::new(device, (seq, seq, hd), false, 1.0)?;
        let scores = self.output(seq, seq);
        let out = self.output(seq, d);
        for first in (0..n_heads).map(|h| h * hd) {
            let (q, k, v) = (
                q.columns(first, hd),
                k.columns(first, hd),
                v.columns(first, hd),
            );
            if !score.encode(self.cmd, q, k, scores.view()) {
                return None;
            }
            self.softmax_into(&scores, &scores);
            if !context.encode(self.cmd, scores.view(), v, out.columns(first, hd)) {
                return None;
            }
        }
        self.recycle([scores]);
        Some(out)
    }

    /// [`mha`](Batch::mha) with an explicit kernel choice.
    fn mha_with(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        n_heads: usize,
        kernel: AttnKernel,
    ) -> GpuTensor {
        if kernel == AttnKernel::Mps
            && let Some(out) = self.mha_mps(q, k, v, n_heads)
        {
            return out;
        }
        let (seq, d) = (q.rows, q.cols);
        let hd = d / n_heads;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let dims = self.u32buf(&[seq as u32, d as u32, n_heads as u32, hd as u32]);
        let scaleb =
            self.p
                .device
                .new_buffer_with_data((&scale as *const f32) as *const _, 4, SHARED);
        // FlashAttention (whisper head_dim = 64): one fused dispatch that streams
        // K/V with an online softmax — the scores matrix is never materialized.
        // v2 is float4-vectorized with 64-query threadgroups.
        if hd == FLASH_HEAD_DIM {
            let v1 = kernel == AttnKernel::FlashV1;
            let out = self.output(seq, d);
            let enc = self.cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(if v1 {
                &self.p.attn_flash
            } else {
                &self.p.attn_flash2
            });
            enc.set_buffer(0, Some(&q.buf), 0);
            enc.set_buffer(1, Some(&k.buf), 0);
            enc.set_buffer(2, Some(&v.buf), 0);
            enc.set_buffer(3, Some(&out.buf), 0);
            enc.set_buffer(4, Some(&dims), 0);
            enc.set_buffer(5, Some(&scaleb), 0);
            let (block, tgw) = if v1 { (32u64, 32u64) } else { (64, 64) };
            let tg = MTLSize::new((seq as u64).div_ceil(block), n_heads as u64, 1);
            enc.dispatch_thread_groups(tg, MTLSize::new(tgw, 1, 1));
            enc.end_encoding();
            return out;
        }
        let scores = self.output(n_heads * seq, seq);
        {
            let enc = self.cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.p.attn_scores);
            enc.set_buffer(0, Some(&q.buf), 0);
            enc.set_buffer(1, Some(&k.buf), 0);
            enc.set_buffer(2, Some(&scores.buf), 0);
            enc.set_buffer(3, Some(&dims), 0);
            enc.set_buffer(4, Some(&scaleb), 0);
            enc.dispatch_threads(
                MTLSize::new(seq as u64, seq as u64, n_heads as u64),
                MTLSize::new(8, 8, 1),
            );
            enc.end_encoding();
        }
        let sm = self.softmax(&scores); // per (h,i) row over j
        let out = self.output(seq, d);
        {
            let enc = self.cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.p.attn_context);
            enc.set_buffer(0, Some(&sm.buf), 0);
            enc.set_buffer(1, Some(&v.buf), 0);
            enc.set_buffer(2, Some(&out.buf), 0);
            enc.set_buffer(3, Some(&dims), 0);
            enc.dispatch_threads(
                MTLSize::new(hd as u64, seq as u64, n_heads as u64),
                MTLSize::new(8, 8, 1),
            );
            enc.end_encoding();
        }
        self.recycle([scores, sm]);
        out
    }

    /// Commit the command buffer and block until the GPU finishes — the single
    /// CPU↔GPU sync for every op encoded since [`new`](Batch::new).
    ///
    /// # Errors
    /// [`Error::CommandBuffer`] when the command buffer ended in any state but
    /// `Completed` (e.g. aborted by a GPU restart). The output tensors of this
    /// batch then hold whatever the GPU wrote before it stopped and must not be
    /// read; re-encode the batch from its inputs instead.
    pub fn finish(self) -> Result<(), Error> {
        crate::submit_and_wait(self.cmd)
    }
}

/// Layer-norm epsilon (matches franken_whisper / whisper.cpp `hparams.eps`).
pub const LN_EPS: f32 = 1e-5;

/// One encoder layer's weights, resident on the GPU. Attention weights `wq/wk/wv/wo`
/// and MLP `w1/w2` are `[in, out]` row-major (pre-transposed, ready for `x @ w`),
/// norms and biases `[1, n]`. The memory is shared with the CPU, which can read
/// everything back with `download`.
#[derive(Debug)]
pub struct LayerWeightsGpu {
    pub ln1_g: GpuTensor,
    pub ln1_b: GpuTensor,
    // The six large projection weights are resident as f16 (bit-identical to
    // the per-tile f32->f16 conversion the GEMM kernels perform, at half the
    // resident bytes and per-window bandwidth). Norm params and biases stay
    // f32 — they participate in f32 arithmetic.
    pub wq: GpuWeightF16,
    pub bq: GpuTensor,
    pub wk: GpuWeightF16,
    pub wv: GpuWeightF16,
    pub bv: GpuTensor,
    pub wo: GpuWeightF16,
    pub bo: GpuTensor,
    pub ln2_g: GpuTensor,
    pub ln2_b: GpuTensor,
    pub w1: GpuWeightF16,
    pub b1: GpuTensor,
    pub w2: GpuWeightF16,
    pub b2: GpuTensor,
}

impl LayerWeightsGpu {
    /// The f16 weights and the f32 norms and biases.
    fn tensors(&self) -> ([&GpuWeightF16; 6], [&GpuTensor; 9]) {
        (
            [&self.wq, &self.wk, &self.wv, &self.wo, &self.w1, &self.w2],
            [
                &self.ln1_g,
                &self.ln1_b,
                &self.bq,
                &self.bv,
                &self.bo,
                &self.ln2_g,
                &self.ln2_b,
                &self.b1,
                &self.b2,
            ],
        )
    }

    /// Whether the tensors have the shapes a layer of width `d` with an MLP of
    /// width `d_ff` has.
    fn fits(&self, d: usize, d_ff: usize) -> bool {
        let (weights, vectors) = self.tensors();
        weights.map(|w| (w.rows, w.cols)) == [(d, d), (d, d), (d, d), (d, d), (d, d_ff), (d_ff, d)]
            && vectors.map(|v| (v.rows, v.cols)) == [d, d, d, d, d, d, d, d_ff, d].map(|n| (1, n))
    }
}

/// Borrowed weights for one encoder layer (row-major; `wk` has no key bias, per
/// whisper). Weights are `[in, out]` (pre-transposed); biases are length `out`.
pub struct LayerWeightsRef<'a> {
    pub ln1_g: &'a [f32],
    pub ln1_b: &'a [f32],
    pub wq: &'a [f32],
    pub bq: &'a [f32],
    pub wk: &'a [f32],
    pub wv: &'a [f32],
    pub bv: &'a [f32],
    pub wo: &'a [f32],
    pub bo: &'a [f32],
    pub ln2_g: &'a [f32],
    pub ln2_b: &'a [f32],
    pub w1: &'a [f32],
    pub b1: &'a [f32],
    pub w2: &'a [f32],
    pub b2: &'a [f32],
}

/// A GPU-resident transformer encoder: layer weights are uploaded **once**, and
/// [`forward`](EncoderGpu::forward) runs every layer on the GPU with the
/// activations resident between layers — one command buffer (one sync) per layer,
/// replacing the CPU↔GPU ping-pong of the GEMM-only path.
#[derive(Debug)]
pub struct EncoderGpu {
    layers: Vec<LayerWeightsGpu>,
    d_model: usize,
    n_heads: usize,
    stem: Option<StemGpu>,
}

/// Borrowed conv-stem + positional-embedding weights (whisper encoder front).
/// Conv weights are PRE-TRANSPOSED `[cin*3, cout]` (the `nn::conv1d_wt`
/// layout); `pos_emb` is `[n_ctx_cap, d_model]`.
pub struct StemWeightsRef<'a> {
    pub conv1_wt: &'a [f32],
    pub conv1_b: &'a [f32],
    pub conv2_wt: &'a [f32],
    pub conv2_b: &'a [f32],
    pub pos_emb: &'a [f32],
}

/// GPU-resident conv stem: conv weights as f16, biases + pos embedding f32.
#[derive(Debug)]
struct StemGpu {
    n_mels: usize,
    n_ctx_cap: usize,
    conv1_wt: GpuWeightF16,
    conv1_b: GpuTensor,
    conv2_wt: GpuWeightF16,
    conv2_b: GpuTensor,
    pos_emb: GpuTensor,
}

// The resident weight buffers are immutable after upload (GPU read-only), the
// command queue is thread-safe, and `forward` allocates only per-call local
// activation buffers — so an EncoderGpu can be shared/cached across threads.
unsafe impl Send for EncoderGpu {}
unsafe impl Sync for EncoderGpu {}

impl EncoderGpu {
    /// Upload all layer weights to the GPU. `d_ff` is the MLP hidden width
    /// (`4*d_model` for whisper). Returns [`Error::Unavailable`] with no GPU.
    pub fn new(
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        layers: &[LayerWeightsRef],
    ) -> Result<EncoderGpu, Error> {
        if !is_available() {
            return Err(Error::Unavailable);
        }
        let upload = |l: &LayerWeightsRef| -> Result<LayerWeightsGpu, Error> {
            Ok(LayerWeightsGpu {
                ln1_g: GpuTensor::upload(l.ln1_g, 1, d_model)?,
                ln1_b: GpuTensor::upload(l.ln1_b, 1, d_model)?,
                wq: GpuWeightF16::upload(l.wq, d_model, d_model)?,
                bq: GpuTensor::upload(l.bq, 1, d_model)?,
                wk: GpuWeightF16::upload(l.wk, d_model, d_model)?,
                wv: GpuWeightF16::upload(l.wv, d_model, d_model)?,
                bv: GpuTensor::upload(l.bv, 1, d_model)?,
                wo: GpuWeightF16::upload(l.wo, d_model, d_model)?,
                bo: GpuTensor::upload(l.bo, 1, d_model)?,
                ln2_g: GpuTensor::upload(l.ln2_g, 1, d_model)?,
                ln2_b: GpuTensor::upload(l.ln2_b, 1, d_model)?,
                w1: GpuWeightF16::upload(l.w1, d_model, d_ff)?,
                b1: GpuTensor::upload(l.b1, 1, d_ff)?,
                w2: GpuWeightF16::upload(l.w2, d_ff, d_model)?,
                b2: GpuTensor::upload(l.b2, 1, d_model)?,
            })
        };
        // Converting turbo's 630 M weights to f16 is most of the upload, so a
        // few threads share the layers; past that memory is the limit.
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let per_thread = layers.len().div_ceil(threads).max(1);
        let upload = &upload;
        let parts: Vec<Result<Vec<LayerWeightsGpu>, Error>> = std::thread::scope(|scope| {
            let workers: Vec<_> = layers
                .chunks(per_thread)
                .map(|part| scope.spawn(move || part.iter().map(upload).collect()))
                .collect();
            workers
                .into_iter()
                .map(|w| w.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut uploaded = Vec::with_capacity(layers.len());
        for part in parts {
            uploaded.extend(part?);
        }
        Self::from_layers(d_model, n_heads, d_ff, uploaded)
    }

    /// An encoder of layers that are on the GPU already. A loader that fills
    /// them one by one from a checkpoint never holds the weights twice.
    pub fn from_layers(
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        layers: Vec<LayerWeightsGpu>,
    ) -> Result<EncoderGpu, Error> {
        if let Some(i) = layers.iter().position(|l| !l.fits(d_model, d_ff)) {
            return Err(Error::Kernel(format!(
                "encoder layer {i} does not have the shapes of d_model {d_model}, d_ff {d_ff}"
            )));
        }
        Ok(EncoderGpu {
            layers,
            d_model,
            n_heads,
            stem: None,
        })
    }

    /// The layers' weights, for a caller that has to compute without the GPU.
    #[must_use]
    pub fn layers(&self) -> &[LayerWeightsGpu] {
        &self.layers
    }

    /// Bytes of shared memory the weights take, the stem's included.
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        let of_layers = self.layers.iter().flat_map(|l| {
            let (weights, vectors) = l.tensors();
            weights
                .map(|w| w.buf.length())
                .into_iter()
                .chain(vectors.map(|v| v.buf.length()))
        });
        let of_stem = self.stem.iter().flat_map(|s| {
            [
                s.conv1_wt.buf.length(),
                s.conv1_b.buf.length(),
                s.conv2_wt.buf.length(),
                s.conv2_b.buf.length(),
                s.pos_emb.buf.length(),
            ]
        });
        usize::try_from(of_layers.chain(of_stem).sum::<u64>()).unwrap_or(usize::MAX)
    }

    /// Upload the conv stem + positional embedding so
    /// [`forward_from_mel`](EncoderGpu::forward_from_mel) can run the whole
    /// encoder front on the GPU. `n_ctx_cap` is the positional-embedding row
    /// capacity (`hparams.n_audio_ctx`).
    pub fn attach_stem(
        &mut self,
        stem: &StemWeightsRef,
        n_mels: usize,
        n_ctx_cap: usize,
    ) -> Result<(), Error> {
        let d = self.d_model;
        self.stem = Some(StemGpu {
            n_mels,
            n_ctx_cap,
            conv1_wt: GpuWeightF16::upload(stem.conv1_wt, n_mels * 3, d)?,
            conv1_b: GpuTensor::upload(stem.conv1_b, 1, d)?,
            conv2_wt: GpuWeightF16::upload(stem.conv2_wt, d * 3, d)?,
            conv2_b: GpuTensor::upload(stem.conv2_b, 1, d)?,
            pos_emb: GpuTensor::upload(stem.pos_emb, n_ctx_cap, d)?,
        });
        Ok(())
    }

    /// Whether a conv stem is attached (forward_from_mel usable).
    #[must_use]
    pub fn has_stem(&self) -> bool {
        self.stem.is_some()
    }

    /// Run the WHOLE encoder front on the GPU from the mel spectrogram:
    /// conv1(k3,s1,p1)+gelu → conv2(k3,s2,p1)+gelu → +pos_emb → transformer
    /// stack. `mel` is `[t_in, n_mels]` row-major. Returns the pre-`ln_post`
    /// activations and their row count. Errors if no stem is attached or the
    /// conv output exceeds the positional capacity.
    pub fn forward_from_mel(&self, mel: &[f32], t_in: usize) -> Result<(Vec<f32>, usize), Error> {
        let stem = self.stem.as_ref().ok_or(Error::Unavailable)?;
        if t_in == 0 || mel.len() != t_in * stem.n_mels {
            return Err(Error::Kernel(format!(
                "forward_from_mel input {} != {t_in}x{}",
                mel.len(),
                stem.n_mels
            )));
        }
        // k=3, pad=1: conv1 (stride 1) preserves rows; conv2 (stride 2) halves.
        let t1 = (t_in + 2 - 3) + 1;
        let t2 = (t1 + 2 - 3) / 2 + 1;
        if t2 > stem.n_ctx_cap {
            return Err(Error::Kernel(format!(
                "forward_from_mel: conv output {t2} rows > positional capacity {}",
                stem.n_ctx_cap
            )));
        }
        let mel_gpu = GpuTensor::upload(mel, t_in, stem.n_mels)?;
        let spare = Spare::default();
        // The batch writes neither `mel_gpu` nor the weights, so a failed
        // command buffer is re-encoded from them.
        let x = crate::with_command_buffer_attempts(|| {
            let b = Batch::reusing(&spare)?;
            let c1 = b.im2col(&mel_gpu, 3, 1, 1);
            let h1 = b.matmul_bias_w16(&c1, &stem.conv1_wt, None);
            let g1 = b.gelu(&h1, Some(&stem.conv1_b));
            let c2 = b.im2col(&g1, 3, 2, 1);
            let h2 = b.matmul_bias_w16(&c2, &stem.conv2_wt, None);
            let g2 = b.gelu(&h2, Some(&stem.conv2_b));
            // pos_emb rows are a contiguous prefix, so the elementwise add over
            // g2's length reads exactly rows 0..t2 of the embedding.
            let x = b.add(&g2, &stem.pos_emb, None);
            b.recycle([c1, h1, g1, c2, h2, g2]);
            b.finish()?;
            Ok(x)
        })?;
        let seq = x.rows;
        debug_assert_eq!(seq, t2);
        let out = self.forward_stack(x, &spare)?;
        Ok((out, seq))
    }

    /// Run every layer on the GPU. `input` is `[seq, d_model]` row-major; returns
    /// the encoder-stack output `[seq, d_model]` (pre-`ln_post`).
    pub fn forward(&self, input: &[f32], seq: usize) -> Result<Vec<f32>, Error> {
        if input.len() != seq * self.d_model {
            return Err(Error::Kernel(format!(
                "forward input {} != {seq}x{}",
                input.len(),
                self.d_model
            )));
        }
        let x = GpuTensor::upload(input, seq, self.d_model)?;
        self.forward_stack(x, &Spare::default())
    }

    /// The chunked transformer stack over an already-resident activation.
    fn forward_stack(&self, mut x: GpuTensor, spare: &Spare) -> Result<Vec<f32>, Error> {
        // Layers are encoded in chunks (default 8 layers per command buffer,
        // `FT_METAL_ENC_CHUNK` overrides), which bounds how much one failed
        // command buffer costs, at one CPU<->GPU sync per chunk.
        let chunk = std::env::var("FT_METAL_ENC_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|c| *c >= 1)
            .unwrap_or(8);
        for layers in self.layers.chunks(chunk) {
            // The chunk never writes `x` (it is not among the spare buffers
            // until the chunk is done), so a failed command buffer is
            // re-encoded from it.
            let next = crate::with_command_buffer_attempts(|| {
                let b = Batch::reusing(spare)?;
                let mut out: Option<GpuTensor> = None;
                for l in layers {
                    let xin = out.as_ref().unwrap_or(&x);
                    let n1 = b.layernorm(xin, &l.ln1_g, &l.ln1_b, LN_EPS);
                    let q = b.matmul_bias_w16(&n1, &l.wq, Some(&l.bq));
                    let k = b.matmul_bias_w16(&n1, &l.wk, None);
                    let v = b.matmul_bias_w16(&n1, &l.wv, Some(&l.bv));
                    b.recycle([n1]);
                    let attn = b.mha(&q, &k, &v, self.n_heads);
                    b.recycle([q, k, v]);
                    // A linear whose output is read once leaves its bias to
                    // the reader.
                    let ao = b.matmul_bias_w16(&attn, &l.wo, None);
                    let x1 = b.add(xin, &ao, Some(&l.bo));
                    b.recycle([attn, ao]);
                    if let Some(previous) = out.take() {
                        b.recycle([previous]);
                    }
                    let n2 = b.layernorm(&x1, &l.ln2_g, &l.ln2_b, LN_EPS);
                    let fc = b.matmul_bias_w16(&n2, &l.w1, None);
                    let g = b.gelu(&fc, Some(&l.b1));
                    b.recycle([n2, fc]);
                    let proj = b.matmul_bias_w16(&g, &l.w2, None);
                    out = Some(b.add(&x1, &proj, Some(&l.b2)));
                    b.recycle([g, proj, x1]);
                }
                b.finish()?;
                out.ok_or_else(|| Error::Kernel("empty encoder layer chunk".into()))
            })?;
            spare.put(std::mem::replace(&mut x, next));
        }
        Ok(x.download())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: &[f32], b: &[f32], tol: f32, what: &str) {
        assert_eq!(a.len(), b.len(), "{what} len");
        for (i, (g, w)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "{what} idx {i}: {g} vs {w}"
            );
        }
    }

    #[test]
    fn fused_ops_match_cpu_or_unavailable() {
        if !is_available() {
            return;
        }
        let (m, k, n) = (40usize, 33usize, 48usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.3 - 1.0).collect();
        let w: Vec<f32> = (0..k * n).map(|i| ((i % 5) as f32) * 0.2 - 0.4).collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
        let ga = GpuTensor::upload(&a, m, k).unwrap();
        let gw = GpuTensor::upload(&w, k, n).unwrap();
        let gb = GpuTensor::upload(&bias, 1, n).unwrap();
        let b = Batch::new().unwrap();
        let mm = b.matmul_bias(&ga, &gw, Some(&gb));
        let ln = b.layernorm(
            &mm,
            &GpuTensor::upload(&vec![1.0; n], 1, n).unwrap(),
            &GpuTensor::upload(&vec![0.0; n], 1, n).unwrap(),
            1e-5,
        );
        let ge = b.gelu(&mm, None);
        let sm = b.softmax(&mm);
        b.finish().unwrap(); // commit + wait, THEN read results back
        let (mm_o, ln_o, ge_o, sm_o) = (mm.download(), ln.download(), ge.download(), sm.download());

        // CPU refs.
        let mut cmm = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = bias[j];
                for e in 0..k {
                    acc += a[i * k + e] * w[e * n + j];
                }
                cmm[i * n + j] = acc;
            }
        }
        approx(&mm_o, &cmm, 1e-3, "matmul_bias");
        // layernorm(gamma=1,beta=0)
        let mut cln = vec![0.0f32; m * n];
        for i in 0..m {
            let row = &cmm[i * n..(i + 1) * n];
            let mean: f32 = row.iter().sum::<f32>() / n as f32;
            let var: f32 = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for j in 0..n {
                cln[i * n + j] = (row[j] - mean) * inv;
            }
        }
        approx(&ln_o, &cln, 1e-2, "layernorm");
        let c = 0.797_884_6_f32;
        let cge: Vec<f32> = cmm
            .iter()
            .map(|&x| 0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh()))
            .collect();
        approx(&ge_o, &cge, 1e-3, "gelu");
        let mut csm = vec![0.0f32; m * n];
        for i in 0..m {
            let row = &cmm[i * n..(i + 1) * n];
            let mx = row.iter().cloned().fold(f32::MIN, f32::max);
            let s: f32 = row.iter().map(|v| (v - mx).exp()).sum();
            for j in 0..n {
                csm[i * n + j] = (row[j] - mx).exp() / s;
            }
        }
        approx(&sm_o, &csm, 1e-3, "softmax");
    }

    /// The row and elementwise kernels step four columns at a time and split a
    /// row over the lanes of one simdgroup: widths below, at and between those
    /// steps, with values past both GELU clamps, against an f64 reference.
    #[test]
    fn row_and_elementwise_ops_match_cpu_at_every_width_or_unavailable() {
        if !is_available() {
            return;
        }
        let rows = 3usize;
        for cols in [1usize, 2, 3, 4, 5, 31, 34, 127, 128, 131, 257, 1500] {
            // -14..14, so some rows cross +-10 and tanh's overflow range.
            let (x, y) = (noise(rows * cols, 7, 28.0), noise(rows * cols, 11, 2.0));
            let (gamma, beta) = (noise(cols, 13, 2.0), noise(cols, 17, 2.0));
            let up = |v: &[f32], r: usize| GpuTensor::upload(v, r, cols).unwrap();
            let (gx, gy, gg, gb) = (up(&x, rows), up(&y, rows), up(&gamma, 1), up(&beta, 1));
            let in_place = up(&x, rows);
            let b = Batch::new().unwrap();
            let ln = b.layernorm(&gx, &gg, &gb, 1e-5);
            let sm = b.softmax(&gx);
            b.softmax_into(&in_place, &in_place);
            let (ge, ge_bias) = (b.gelu(&gx, None), b.gelu(&gx, Some(&gb)));
            let (add, add_bias) = (b.add(&gx, &gy, None), b.add(&gx, &gy, Some(&gb)));
            b.add_bias(&gy, &gb);
            b.finish().unwrap();

            let gelu = |v: f64| match v {
                v if v >= 10.0 => v,
                v if v <= -10.0 => 0.0,
                v => {
                    let c = (2.0 / std::f64::consts::PI).sqrt();
                    0.5 * v * (1.0 + (c * (v + 0.044715 * v * v * v)).tanh())
                }
            };
            let biased = |i: usize| y[i] + beta[i % cols];
            let mut want: [Vec<f32>; 7] = Default::default();
            for (r, row) in x.chunks(cols).enumerate() {
                let n = cols as f64;
                let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
                let var = row
                    .iter()
                    .map(|v| (f64::from(*v) - mean).powi(2))
                    .sum::<f64>()
                    / n;
                let max = f64::from(row.iter().copied().fold(f32::MIN, f32::max));
                let sum: f64 = row.iter().map(|v| (f64::from(*v) - max).exp()).sum();
                for (c, &v) in row.iter().enumerate() {
                    let (i, v64) = (r * cols + c, f64::from(v));
                    let normed = (v64 - mean) / (var + 1e-5).sqrt();
                    want[0].push((normed * f64::from(gamma[c]) + f64::from(beta[c])) as f32);
                    want[1].push(((v64 - max).exp() / sum) as f32);
                    want[2].push(gelu(v64) as f32);
                    want[3].push(gelu(f64::from(v + beta[c])) as f32);
                    want[4].push(v + y[i]);
                    want[5].push(v + biased(i));
                    want[6].push(biased(i));
                }
            }
            approx(&ln.download(), &want[0], 1e-4, "layernorm");
            approx(&sm.download(), &want[1], 1e-5, "softmax");
            approx(&ge.download(), &want[2], 1e-5, "gelu");
            approx(&ge_bias.download(), &want[3], 1e-5, "gelu + bias");
            assert_eq!(
                in_place.download(),
                sm.download(),
                "softmax in place, {cols}"
            );
            // Metal's fast math may reorder `a + (b + bias)`.
            approx(&add.download(), &want[4], 1e-6, "add");
            approx(&add_bias.download(), &want[5], 1e-6, "add + bias");
            approx(&gy.download(), &want[6], 1e-6, "add_bias");
        }
    }

    fn cpu_mha(q: &[f32], k: &[f32], v: &[f32], seq: usize, d: usize, nh: usize) -> Vec<f32> {
        let hd = d / nh;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; seq * d];
        for h in 0..nh {
            for i in 0..seq {
                let mut sc = vec![0.0f32; seq];
                for j in 0..seq {
                    let mut acc = 0.0f32;
                    for e in 0..hd {
                        acc += q[i * d + h * hd + e] * k[j * d + h * hd + e];
                    }
                    sc[j] = acc * scale;
                }
                let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
                let s: f32 = sc.iter().map(|x| (x - mx).exp()).sum();
                for score in sc.iter_mut().take(seq) {
                    *score = (*score - mx).exp() / s;
                }
                for e in 0..hd {
                    let mut acc = 0.0f32;
                    for j in 0..seq {
                        acc += sc[j] * v[j * d + h * hd + e];
                    }
                    out[i * d + h * hd + e] = acc;
                }
            }
        }
        out
    }

    #[test]
    fn wide_w16_kernel_matches_sgh_bitwise_or_unavailable() {
        if !is_available() {
            return;
        }
        // Edge-heavy shape: M not a multiple of 128, N not a multiple of 64.
        let (m, k, n) = (150usize, 96usize, 100usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32) * 0.07 - 0.3).collect();
        let w: Vec<f32> = (0..k * n).map(|i| ((i % 9) as f32) * 0.05 - 0.2).collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
        let ga = GpuTensor::upload(&a, m, k).unwrap();
        let gw = GpuWeightF16::upload(&w, k, n).unwrap();
        let gb = GpuTensor::upload(&bias, 1, n).unwrap();
        let run = |kernel: W16Kernel| -> Vec<f32> {
            let b = Batch::new().unwrap();
            let out = b.matmul_bias_w16_with(&ga, &gw, Some(&gb), kernel);
            b.finish().unwrap();
            out.download()
        };
        let sgh = run(W16Kernel::Sgh);
        let wide = run(W16Kernel::Wide);
        // Same f16 operands, same f32 simdgroup accumulate order within each
        // 8x8 K-step chain -> identical results expected.
        for (i, (s, wv)) in sgh.iter().zip(&wide).enumerate() {
            assert!(
                s.to_bits() == wv.to_bits(),
                "wide vs sgh mismatch at {i}: {s} vs {wv}"
            );
        }
    }

    /// `n` values in `[-scale/2, scale/2)` from a fixed linear congruential
    /// generator.
    fn noise(n: usize, mut state: u64, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * scale
            })
            .collect()
    }

    /// The MPS product against an f64 reference, at shapes that are not
    /// multiples of any tile. It must be the more exact of the two kernels (it
    /// does not round the activations to f16) and give the same bits each time,
    /// which re-running a failed command buffer relies on.
    #[test]
    fn mps_w16_kernel_is_exact_and_repeatable_or_unavailable() {
        if !pipes().is_some_and(|p| p.mps) {
            return;
        }
        for (m, k, n) in [(150usize, 96usize, 100usize), (37, 130, 65), (1, 1, 1)] {
            let a = noise(m * k, 1, 4.0);
            let w = noise(k * n, 2, 0.2);
            let bias = noise(n, 3, 1.0);
            let ga = GpuTensor::upload(&a, m, k).unwrap();
            let gw = GpuWeightF16::upload(&w, k, n).unwrap();
            let gb = GpuTensor::upload(&bias, 1, n).unwrap();
            let run = |kernel: W16Kernel, bias: Option<&GpuTensor>| -> Vec<f32> {
                let b = Batch::new().unwrap();
                let out = b.matmul_bias_w16_with(&ga, &gw, bias, kernel);
                b.finish().unwrap();
                out.download()
            };
            let mut plain = vec![0.0f64; m * n];
            for i in 0..m {
                for (e, row) in w.chunks(n).enumerate() {
                    for (j, &v) in row.iter().enumerate() {
                        plain[i * n + j] +=
                            f64::from(a[i * k + e]) * f64::from(half::f16::from_f32(v).to_f32());
                    }
                }
            }
            let with_bias: Vec<f64> = plain
                .iter()
                .enumerate()
                .map(|(i, v)| v + f64::from(bias[i % n]))
                .collect();
            let worst = |got: &[f32], want: &[f64]| -> f64 {
                assert_eq!(got.len(), want.len());
                got.iter()
                    .zip(want)
                    .map(|(g, w)| (f64::from(*g) - w).abs())
                    .fold(0.0, f64::max)
            };
            let mps = run(W16Kernel::Mps, Some(&gb));
            let ours = run(W16Kernel::Sgh, Some(&gb));
            let (e_mps, e_ours) = (worst(&mps, &with_bias), worst(&ours, &with_bias));
            assert!(e_mps < 1e-5, "{m}x{k}x{n}: MPS is off by {e_mps:e}");
            assert!(e_ours < 1e-2, "{m}x{k}x{n}: ours is off by {e_ours:e}");
            assert!(
                e_mps <= e_ours + 1e-6,
                "{m}x{k}x{n}: MPS is off by {e_mps:e}, the simdgroup kernel by {e_ours:e}"
            );
            assert!(worst(&run(W16Kernel::Mps, None), &plain) < 1e-5);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&mps), bits(&run(W16Kernel::Mps, Some(&gb))));
        }
    }

    #[test]
    fn mha_matches_cpu_or_unavailable() {
        if !is_available() {
            return;
        }
        let (seq, d, nh) = (12usize, 16usize, 4usize);
        let q: Vec<f32> = (0..seq * d).map(|i| ((i % 7) as f32) * 0.2 - 0.6).collect();
        let k: Vec<f32> = (0..seq * d)
            .map(|i| ((i % 5) as f32) * 0.15 - 0.3)
            .collect();
        let v: Vec<f32> = (0..seq * d).map(|i| ((i % 9) as f32) * 0.1 - 0.4).collect();
        let gq = GpuTensor::upload(&q, seq, d).unwrap();
        let gk = GpuTensor::upload(&k, seq, d).unwrap();
        let gv = GpuTensor::upload(&v, seq, d).unwrap();
        let b = Batch::new().unwrap();
        let o = b.mha_with(&gq, &gk, &gv, nh, AttnKernel::Flash);
        b.finish().unwrap();
        approx(&o.download(), &cpu_mha(&q, &k, &v, seq, d, nh), 1e-3, "mha");
    }

    #[test]
    fn mha_flash_matches_cpu_or_unavailable() {
        if !is_available() {
            return;
        }
        let (seq, d, nh) = (40usize, 128usize, 2usize); // head_dim = 64 -> flash path
        let q: Vec<f32> = (0..seq * d).map(|i| ((i % 7) as f32) * 0.2 - 0.6).collect();
        let k: Vec<f32> = (0..seq * d)
            .map(|i| ((i % 5) as f32) * 0.15 - 0.3)
            .collect();
        let v: Vec<f32> = (0..seq * d).map(|i| ((i % 9) as f32) * 0.1 - 0.4).collect();
        let gq = GpuTensor::upload(&q, seq, d).unwrap();
        let gk = GpuTensor::upload(&k, seq, d).unwrap();
        let gv = GpuTensor::upload(&v, seq, d).unwrap();
        let want = cpu_mha(&q, &k, &v, seq, d, nh);
        for kernel in [AttnKernel::Flash, AttnKernel::FlashV1] {
            let b = Batch::new().unwrap();
            let o = b.mha_with(&gq, &gk, &gv, nh, kernel);
            b.finish().unwrap();
            approx(&o.download(), &want, 1e-3, &format!("mha {kernel:?}"));
        }
    }

    /// Attention from MPS products against the CPU reference, for a head width
    /// the flash kernel takes and one it does not; twice in one batch, since
    /// every head of a batch shares one scores buffer.
    #[test]
    fn mha_mps_matches_cpu_and_repeats_or_unavailable() {
        if !pipes().is_some_and(|p| p.mps) {
            return;
        }
        for (seq, d, nh) in [(75usize, 192usize, 3usize), (33, 160, 2)] {
            let q = noise(seq * d, 4, 3.0);
            let k = noise(seq * d, 5, 3.0);
            let v = noise(seq * d, 6, 2.0);
            let gq = GpuTensor::upload(&q, seq, d).unwrap();
            let gk = GpuTensor::upload(&k, seq, d).unwrap();
            let gv = GpuTensor::upload(&v, seq, d).unwrap();
            let b = Batch::new().unwrap();
            let one = b.mha_mps(&gq, &gk, &gv, nh).expect("an MPS kernel");
            let swapped = b.mha_mps(&gk, &gq, &gv, nh).expect("an MPS kernel");
            let two = b.mha_mps(&gq, &gk, &gv, nh).expect("an MPS kernel");
            b.finish().unwrap();
            let one = one.download();
            approx(&one, &cpu_mha(&q, &k, &v, seq, d, nh), 1e-5, "mha_mps");
            approx(
                &swapped.download(),
                &cpu_mha(&k, &q, &v, seq, d, nh),
                1e-5,
                "mha_mps swapped",
            );
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&one), bits(&two.download()));
        }
    }

    /// An op that writes into a recycled buffer gives the bits it gives in a
    /// new one, also when the buffer was full of NaN.
    #[test]
    fn a_recycled_buffer_leaves_no_trace_or_unavailable() {
        type Op<'t> = (&'t str, Box<dyn Fn(&Batch) -> GpuTensor + 't>);
        if !is_available() {
            return;
        }
        let (seq, d, nh) = (70usize, 128usize, 2usize);
        let up = |seed: u64| GpuTensor::upload(&noise(seq * d, seed, 3.0), seq, d).unwrap();
        let (x, y, z) = (up(21), up(22), up(23));
        let w = GpuWeightF16::upload(&noise(d * d, 24, 1.0), d, d).unwrap();
        let row = GpuTensor::upload(&noise(d, 25, 1.0), 1, d).unwrap();
        let mut ops: Vec<Op> = vec![
            ("layernorm", Box::new(|b| b.layernorm(&x, &row, &row, 1e-5))),
            ("gelu", Box::new(|b| b.gelu(&x, Some(&row)))),
            ("add", Box::new(|b| b.add(&x, &y, Some(&row)))),
            ("softmax", Box::new(|b| b.softmax(&x))),
            ("im2col", Box::new(|b| b.im2col(&x, 3, 2, 1))),
        ];
        for kernel in [
            W16Kernel::Mps,
            W16Kernel::Sgh,
            W16Kernel::Wide,
            W16Kernel::V1,
        ] {
            let (x, w, row) = (&x, &w, &row);
            ops.push((
                "matmul_bias_w16",
                Box::new(move |b| b.matmul_bias_w16_with(x, w, Some(row), kernel)),
            ));
        }
        for kernel in [AttnKernel::Mps, AttnKernel::Flash, AttnKernel::FlashV1] {
            let (x, y, z) = (&x, &y, &z);
            ops.push(("mha", Box::new(move |b| b.mha_with(x, y, z, nh, kernel))));
        }
        for (name, op) in &ops {
            let run = |spare: &Spare| {
                let b = Batch::reusing(spare).unwrap();
                let out = op(&b);
                b.finish().unwrap();
                out
            };
            let fresh = run(&Spare::default());
            // One buffer of the output's size and one of a head's scores.
            let spare = Spare::default();
            for (rows, cols) in [(fresh.rows, fresh.cols), (seq, seq)] {
                let nan = vec![f32::NAN; rows * cols];
                spare.put(GpuTensor::upload(&nan, rows, cols).unwrap());
            }
            let reused = run(&spare);
            // The output kept one; a head's scores went back.
            assert_eq!(spare.0.borrow().len(), 1, "{name}");
            let bits = |t: &GpuTensor| t.download().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert!(fresh.download().iter().all(|v| v.is_finite()), "{name}");
            assert_eq!(bits(&fresh), bits(&reused), "{name}");
        }
    }

    fn cpu_ln(x: &[f32], g: &[f32], be: &[f32], seq: usize, d: usize) -> Vec<f32> {
        let mut o = vec![0.0f32; seq * d];
        for i in 0..seq {
            let row = &x[i * d..(i + 1) * d];
            let mean: f32 = row.iter().sum::<f32>() / d as f32;
            let var: f32 = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + LN_EPS).sqrt();
            for j in 0..d {
                o[i * d + j] = (row[j] - mean) * inv * g[j] + be[j];
            }
        }
        o
    }
    fn cpu_mmb(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let mut o = vec![0.0f32; m * n];
        for i in 0..m {
            for jn in 0..n {
                let mut acc = bias.map_or(0.0, |b| b[jn]);
                for e in 0..k {
                    acc += x[i * k + e] * w[e * n + jn];
                }
                o[i * n + jn] = acc;
            }
        }
        o
    }
    fn cpu_gelu(x: &[f32]) -> Vec<f32> {
        let c = 0.797_884_6_f32;
        x.iter()
            .map(|&v| 0.5 * v * (1.0 + (c * (v + 0.044715 * v * v * v)).tanh()))
            .collect()
    }
    fn cpu_add(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }

    #[test]
    fn encoder_layer_matches_cpu_or_unavailable() {
        if !is_available() {
            return;
        }
        let (seq, d, nh, dff) = (10usize, 16usize, 4usize, 32usize);
        let mk = |n: usize, s: f32, o: f32| -> Vec<f32> {
            (0..n).map(|i| ((i % 13) as f32) * s - o).collect()
        };
        let (ln1_g, ln1_b) = (vec![1.0f32; d], vec![0.0f32; d]);
        let (ln2_g, ln2_b) = (vec![1.0f32; d], vec![0.0f32; d]);
        let wq = mk(d * d, 0.03, 0.2);
        let bq = mk(d, 0.01, 0.05);
        let wk = mk(d * d, 0.02, 0.15);
        let wv = mk(d * d, 0.025, 0.18);
        let bv = mk(d, 0.01, 0.04);
        let wo = mk(d * d, 0.02, 0.16);
        let bo = mk(d, 0.01, 0.03);
        let w1 = mk(d * dff, 0.02, 0.15);
        let b1 = mk(dff, 0.005, 0.02);
        let w2 = mk(dff * d, 0.02, 0.15);
        let b2 = mk(d, 0.01, 0.03);
        let layer = || LayerWeightsRef {
            ln1_g: &ln1_g,
            ln1_b: &ln1_b,
            wq: &wq,
            bq: &bq,
            wk: &wk,
            wv: &wv,
            bv: &bv,
            wo: &wo,
            bo: &bo,
            ln2_g: &ln2_g,
            ln2_b: &ln2_b,
            w1: &w1,
            b1: &b1,
            w2: &w2,
            b2: &b2,
        };
        let x = mk(seq * d, 0.04, 0.6);

        // One layer, then three, whose ops write into each other's buffers.
        for n_layers in [1usize, 3] {
            let layers: Vec<LayerWeightsRef> = (0..n_layers).map(|_| layer()).collect();
            let enc = EncoderGpu::new(d, nh, dff, &layers).unwrap();
            let got = enc.forward(&x, seq).unwrap();

            // CPU reference layers (same op order as EncoderGpu::forward).
            let mut want = x.clone();
            for _ in 0..n_layers {
                let n1 = cpu_ln(&want, &ln1_g, &ln1_b, seq, d);
                let q = cpu_mmb(&n1, &wq, Some(&bq), seq, d, d);
                let k = cpu_mmb(&n1, &wk, None, seq, d, d);
                let v = cpu_mmb(&n1, &wv, Some(&bv), seq, d, d);
                let attn = cpu_mha(&q, &k, &v, seq, d, nh);
                let ao = cpu_mmb(&attn, &wo, Some(&bo), seq, d, d);
                let x1 = cpu_add(&want, &ao);
                let n2 = cpu_ln(&x1, &ln2_g, &ln2_b, seq, d);
                let fc = cpu_mmb(&n2, &w1, Some(&b1), seq, d, dff);
                let g = cpu_gelu(&fc);
                let proj = cpu_mmb(&g, &w2, Some(&b2), seq, dff, d);
                want = cpu_add(&x1, &proj);
            }
            approx(&got, &want, 2e-2, "encoder layers");
        }
    }

    /// Layers filled from a checkpoint's own f16 `[out, in]` bytes: the same
    /// encoder as from f32 `[in, out]` slices, and the CPU reads back exactly
    /// what the checkpoint holds.
    #[test]
    fn layers_from_checkpoint_f16_match_an_f32_upload_or_unavailable() {
        if !is_available() {
            return;
        }
        // Wider than one tile of the transpose, and no multiple of it.
        let (seq, d, dff) = (10usize, 80usize, 150usize);
        let halves = |n: usize, seed: u64| -> Vec<f32> {
            noise(n, seed, 0.2)
                .iter()
                .map(|&v| half::f16::from_f32(v).to_f32())
                .collect()
        };
        let stored = |w: &[f32], inp: usize, out: usize| -> Vec<u8> {
            (0..out)
                .flat_map(|o| (0..inp).map(move |i| i * out + o))
                .flat_map(|at| half::f16::from_f32(w[at]).to_le_bytes())
                .collect()
        };
        let square: Vec<Vec<f32>> = (1..5).map(|seed| halves(d * d, seed)).collect();
        let (w1, w2) = (halves(d * dff, 5), halves(dff * d, 6));
        let (gain, shift, bias) = (vec![1.0f32; d], vec![0.0f32; d], noise(d, 7, 0.1));
        let b1 = noise(dff, 8, 0.1);

        let vector = |v: &[f32]| GpuTensor::upload(v, 1, v.len()).unwrap();
        let matrix = |w: &[f32], inp: usize, out: usize| {
            let w = GpuWeightF16::upload_transposed(&stored(w, inp, out), out, inp).unwrap();
            assert_eq!((w.rows, w.cols), (inp, out));
            w
        };
        let layer = || LayerWeightsGpu {
            ln1_g: vector(&gain),
            ln1_b: vector(&shift),
            wq: matrix(&square[0], d, d),
            bq: vector(&bias),
            wk: matrix(&square[1], d, d),
            wv: matrix(&square[2], d, d),
            bv: vector(&bias),
            wo: matrix(&square[3], d, d),
            bo: vector(&bias),
            ln2_g: vector(&gain),
            ln2_b: vector(&shift),
            w1: matrix(&w1, d, dff),
            b1: vector(&b1),
            w2: matrix(&w2, dff, d),
            b2: vector(&bias),
        };
        let filled = EncoderGpu::from_layers(d, 4, dff, vec![layer(), layer()]).unwrap();
        for l in filled.layers() {
            assert_eq!(l.wq.download(), square[0]);
            assert_eq!(l.w1.download(), w1);
            assert_eq!(l.w2.download(), w2);
            assert_eq!(l.b1.download(), b1);
        }
        let halves_per_layer = 4 * d * d + 2 * d * dff;
        let floats_per_layer = 8 * d + dff;
        assert_eq!(
            filled.weight_bytes(),
            2 * (2 * halves_per_layer + 4 * floats_per_layer)
        );

        let borrowed = || LayerWeightsRef {
            ln1_g: &gain,
            ln1_b: &shift,
            wq: &square[0],
            bq: &bias,
            wk: &square[1],
            wv: &square[2],
            bv: &bias,
            wo: &square[3],
            bo: &bias,
            ln2_g: &gain,
            ln2_b: &shift,
            w1: &w1,
            b1: &b1,
            w2: &w2,
            b2: &bias,
        };
        let uploaded = EncoderGpu::new(d, 4, dff, &[borrowed(), borrowed()]).unwrap();
        let x = noise(seq * d, 9, 2.0);
        assert_eq!(
            filled.forward(&x, seq).unwrap(),
            uploaded.forward(&x, seq).unwrap()
        );

        // Layers of another width are refused before the GPU sees them.
        assert!(EncoderGpu::from_layers(d, 4, dff + 1, vec![layer()]).is_err());
        assert!(GpuWeightF16::upload_transposed(&[0; 6], 2, 2).is_err());
    }

    /// A two-layer encoder with a conv stem (`n_mels = 8`, `d = 16`, 4 heads):
    /// `forward_from_mel` submits one stem command buffer, then one for the
    /// layer chunk.
    fn small_encoder_with_stem() -> EncoderGpu {
        let (d, nh, dff, n_mels, n_ctx_cap) = (16usize, 4usize, 32usize, 8usize, 16usize);
        let mk = |n: usize, s: f32, o: f32| -> Vec<f32> {
            (0..n).map(|i| ((i % 13) as f32) * s - o).collect()
        };
        let ones = vec![1.0f32; d];
        let zeros = vec![0.0f32; d];
        let w = [
            mk(d * d, 0.03, 0.2),
            mk(d * d, 0.02, 0.15),
            mk(d * d, 0.025, 0.18),
            mk(d * d, 0.02, 0.16),
            mk(d * dff, 0.02, 0.15),
            mk(dff * d, 0.02, 0.15),
        ];
        let (bq, bv, bo, b2) = (
            mk(d, 0.01, 0.05),
            mk(d, 0.01, 0.04),
            mk(d, 0.01, 0.03),
            mk(d, 0.01, 0.03),
        );
        let b1 = mk(dff, 0.005, 0.02);
        let layer = || LayerWeightsRef {
            ln1_g: &ones,
            ln1_b: &zeros,
            wq: &w[0],
            bq: &bq,
            wk: &w[1],
            wv: &w[2],
            bv: &bv,
            wo: &w[3],
            bo: &bo,
            ln2_g: &ones,
            ln2_b: &zeros,
            w1: &w[4],
            b1: &b1,
            w2: &w[5],
            b2: &b2,
        };
        let mut enc = EncoderGpu::new(d, nh, dff, &[layer(), layer()]).unwrap();
        let (conv1_wt, conv2_wt) = (mk(n_mels * 3 * d, 0.02, 0.1), mk(d * 3 * d, 0.01, 0.06));
        let (conv1_b, conv2_b) = (mk(d, 0.01, 0.02), mk(d, 0.01, 0.03));
        let pos_emb = mk(n_ctx_cap * d, 0.005, 0.03);
        enc.attach_stem(
            &StemWeightsRef {
                conv1_wt: &conv1_wt,
                conv1_b: &conv1_b,
                conv2_wt: &conv2_wt,
                conv2_b: &conv2_b,
                pos_emb: &pos_emb,
            },
            n_mels,
            n_ctx_cap,
        )
        .unwrap();
        enc
    }

    fn small_mel() -> (Vec<f32>, usize) {
        let t_in = 20usize;
        let mel = (0..t_in * 8)
            .map(|i| ((i % 17) as f32) * 0.07 - 0.5)
            .collect();
        (mel, t_in)
    }

    /// Fail the first `faults` submissions of `run` (each failed buffer leaves
    /// its outputs unwritten, as an aborted one does) and require the result
    /// to be bit-identical to `clean` and every failure to be counted.
    fn assert_rerun_is_identical(clean: &[f32], what: &str, run: impl Fn() -> Vec<f32>) {
        for faults in 1..crate::COMMAND_BUFFER_ATTEMPTS {
            let before = crate::command_buffer_failures();
            crate::fault::arm(faults);
            let got = run();
            crate::fault::arm(0);
            assert_eq!(got.len(), clean.len(), "{what}: output length");
            let differing = got
                .iter()
                .zip(clean)
                .filter(|(g, c)| g.to_bits() != c.to_bits())
                .count();
            assert_eq!(
                differing, 0,
                "{what}: {faults} failed command buffer(s) changed the output"
            );
            assert!(
                crate::command_buffer_failures() >= before + u64::from(faults),
                "{what}: the {faults} injected failure(s) were not counted"
            );
        }
    }

    #[test]
    fn failed_command_buffers_are_rerun_to_bit_identical_output_or_unavailable() {
        if !is_available() {
            return;
        }
        let enc = small_encoder_with_stem();
        let (mel, t_in) = small_mel();
        // The stem batch is the first submission of `forward_from_mel`.
        let (clean, rows) = enc.forward_from_mel(&mel, t_in).unwrap();
        assert!(
            clean.iter().any(|v| *v != 0.0),
            "reference output is all zero"
        );
        assert_rerun_is_identical(&clean, "stem", || {
            let (out, got_rows) = enc.forward_from_mel(&mel, t_in).unwrap();
            assert_eq!(got_rows, rows);
            out
        });
        // `forward` has no stem: its first submission is the layer chunk.
        let x: Vec<f32> = (0..10 * 16)
            .map(|i| ((i % 11) as f32) * 0.05 - 0.3)
            .collect();
        let clean = enc.forward(&x, 10).unwrap();
        assert_rerun_is_identical(&clean, "stack", || enc.forward(&x, 10).unwrap());
    }

    #[test]
    fn command_buffer_failing_every_attempt_is_an_error_or_unavailable() {
        if !is_available() {
            return;
        }
        let enc = small_encoder_with_stem();
        let (mel, t_in) = small_mel();
        let down = Err(Error::CommandBuffer(crate::CommandBufferState::NotEnqueued));
        crate::fault::arm(crate::COMMAND_BUFFER_ATTEMPTS);
        let result = enc.forward_from_mel(&mel, t_in);
        crate::fault::arm(0);
        assert_eq!(result.map(|(out, _)| out.len()), down);

        // The GPU stayed down: the next forward's stem batch tries once (of
        // two armed faults it consumes one), and so does the stack's.
        crate::fault::arm(2);
        let result = enc.forward_from_mel(&mel, t_in);
        assert_eq!(crate::fault::pending(), 1, "the stem batch was re-run");
        crate::fault::arm(0);
        assert_eq!(result.map(|(out, _)| out.len()), down);
        let x: Vec<f32> = (0..10 * 16)
            .map(|i| ((i % 11) as f32) * 0.05 - 0.3)
            .collect();
        crate::fault::arm(2);
        let result = enc.forward(&x, 10);
        assert_eq!(crate::fault::pending(), 1, "the layer chunk was re-run");
        crate::fault::arm(0);
        assert_eq!(result.map(|out| out.len()), down);

        // Once a command buffer completes, a failed one is re-run again.
        let clean = enc.forward(&x, 10).unwrap();
        crate::fault::arm(1);
        let rerun = enc.forward(&x, 10);
        crate::fault::arm(0);
        assert_eq!(rerun.as_ref().map(Vec::len), Ok(clean.len()));
        assert_eq!(
            rerun
                .unwrap()
                .iter()
                .zip(&clean)
                .filter(|(g, c)| g.to_bits() != c.to_bits())
                .count(),
            0,
            "the re-run after recovery differs from the clean forward"
        );
    }
}
