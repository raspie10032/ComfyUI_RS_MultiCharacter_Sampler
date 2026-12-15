// SPDX-License-Identifier: GPL-3.0-only
// Parallel A+delta decode. A dictionary entry never points at another reference,
// so no inter-block ordering, scratch storage, or prefix sums are needed.
#include <cuda_runtime.h>
#include <cstdint>

using B = uint8_t;
using U = uint32_t;
constexpr U N=256, RAW=16, RAMP=17, REF=18, ROW=19, ROT=32, OFFSET=(1u<<26)-1;
__device__ __forceinline__ U bytes(U bits) { return (bits+7)>>3; }
__device__ __forceinline__ U load4(const B* p) {
    return p[0] | U(p[1])<<8 | U(p[2])<<16 | U(p[3])<<24;
}
template<U W> __device__ __forceinline__ U base(const B* p) {
    return W<=8 ? p[0] : p[0] | U(p[1])<<8;
}
__device__ __forceinline__ U field(const B* p, U i, U w) {
    U bit=i*w, shift=bit&7, end=w+shift;
    p+=bit>>3;
    U x=p[0];
    if (end>8) x|=U(p[1])<<8;
    if (end>16) x|=U(p[2])<<16;
    return (x>>shift)&((1u<<w)-1);
}
__device__ __forceinline__ void error(U* err) {
    if (!threadIdx.x) atomicOr(err,4u);
}

// Each warp owns 32 symbols = exactly 4*w output bytes. Select adjacent
// symbols using shuffles so byte writes are coalesced and never overlap.
template<U W> __device__ __forceinline__ void scatter(U x, B* dst, U n) {
    constexpr U unit=(W+7)/8, bits=unit*8;
    U tid=threadIdx.x, lane=tid&31, pos=(tid>>5)*4*W+lane*unit;
    if constexpr (W!=bits) {
        U i=lane*bits/W, skip=lane*bits%W;
        U value=__shfl_sync(~0u,x,i);
        value|=__shfl_sync(~0u,x,i+1)<<W;
        if constexpr (2*W < bits+W-1) value|=__shfl_sync(~0u,x,i+2)<<(2*W);
        if constexpr (3*W < bits+W-1) value|=__shfl_sync(~0u,x,i+3)<<(3*W);
        x=value>>skip;
    }
    if (lane*unit<4*W && pos<n) {
        dst[pos]=B(x);
        if constexpr (unit==2) if (pos+1<n) dst[pos+1]=B(x>>8);
    }
}

template<U W> __device__ __forceinline__ void decode(const B* __restrict__ src, U size, B* dst, U n, U* err) {
    constexpr U stride=32*W, mask=(1u<<W)-1, unit=(W+7)/8;
    U tile=blockIdx.x, nt=gridDim.x, i=threadIdx.x;
    U raw=min(n-tile*stride,stride), count=raw==stride ? N : (raw*8+W-1)/W;
    dst+=tile*stride;
    U desc=load4(src+4*tile), kind=desc>>26, start=desc&OFFSET;
    U end=tile+1<nt ? load4(src+4*(tile+1))&OFFSET : size;
    if (start<4*nt || end<=start || end>size || (tile==0 && start!=4*nt)) {
        error(err); return;
    }
    U delta=0;
    if (kind==REF) {
        if (raw!=stride || end-start!=4+unit) { error(err); return; }
        U idx=load4(src+start);
        if (idx>=tile) { error(err); return; }
        delta=base<W>(src+start+4);
        desc=load4(src+4*idx); kind=desc>>26; start=desc&OFFSET;
        end=load4(src+4*(idx+1))&OFFSET;
        if (start<4*nt || end<=start || end>size || kind==REF || delta>mask) {
            error(err); return;
        }
    }
    const B* p=src+start;
    U len=end-start, x=0;
    if (kind==RAW) {
        if (len!=raw) { error(err); return; }
        if (!delta) {
            if (i<raw) dst[i]=p[i];
            if (i+N<raw) dst[i+N]=p[i+N];
            return;
        }
        x=field(p,i,W);
    } else if (kind==RAMP) {
        if (len!=2*unit) { error(err); return; }
        x=base<W>(p)+i*base<W>(p+unit);
    } else if (kind>=ROW && kind<=ROW+6) {
        U k=2u<<(kind-ROW), rows=(count+k-1)/k, col=i&(k-1);
        if (2*k>count || len!=bytes((k-1+rows)*W)) { error(err); return; }
        if (i<count) {
            x=field(p,k-1+i/k,W);
            if (col) x+=field(p,col-1,W);
        }
    } else {
        U b=kind&15;
        if ((kind>=16 && (kind<=ROT || kind>=ROT+16)) ||
                b>=W || len!=unit+bytes(count*b)) { error(err); return; }
        x=base<W>(p);
        if (i<count && b) x+=field(p+unit,i,b);
        if (kind&ROT) x=((x&mask)>>1)|(x<<(W-1));
    }
    scatter<W>((x+delta)&mask,dst,raw);
}
#define EXPOSE(W) extern "C" __global__ void pattern##W(const B* s,U z,B* d,U n,U* err){decode<W>(s,z,d,n,err);}
EXPOSE(3) EXPOSE(4) EXPOSE(5) EXPOSE(6) EXPOSE(7) EXPOSE(8) EXPOSE(9)
EXPOSE(10) EXPOSE(11) EXPOSE(12) EXPOSE(13) EXPOSE(14) EXPOSE(15) EXPOSE(16)
