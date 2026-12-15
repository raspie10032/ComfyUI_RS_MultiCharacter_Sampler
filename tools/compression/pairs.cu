// SPDX-License-Identifier: GPL-3.0-only
// Each lane restores two consecutive original words, using integer operations only.
// Decode only trusted, locally generated packets. All lengths in the rANS stream
// and its offsets are in 16-bit units. One extra zero word follows the stream.
#include <cuda_runtime.h>
using U = unsigned;
using W = unsigned short;
constexpr U T = 16384, PAD = 2*T + 64, ALL = ~0u;
__device__ __forceinline__ U rank_of(U mask,U lane) {
    return __popc(mask & ((1u<<lane)-1));
}
__device__ __forceinline__ U coarse(U v) {
    // 252 normal offsets. Four escape classes cover all remaining 10-bit values.
    return v < 252 ? v : 252 + ((v-252)>>8);
}
__device__ __forceinline__ U expand(U v, U aux) {
    return v < 252 ? v : 252 + ((v-252)<<8) + (aux&255);
}
__device__ __forceinline__ U base(const short* axes, U cols, U i) {
    return U(axes[i%cols]+axes[cols+i/cols]);
}
__device__ __forceinline__ U literal(U x) {
    return (x&31) | ((x>>10)&32);
}
extern "C" __global__ void analyze(const W* src, const short* axes, U cols, U n,
                        U* hist, U* pairs, W* lows) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    U a=src[2*i], b=src[2*i+1];
    U u=((a>>5)-base(axes,cols,2*i))&1023;
    U v=((b>>5)-base(axes,cols,2*i+1))&1023;
    U x=coarse(u), y=coarse(v);
    // Store a reference and its relative pattern [0, d], modulo 256.
    U key=x | (((y-x)&255)<<8);
    pairs[i]=key | (((u-252)&255)<<16) | ((v-252)<<24);
    atomicAdd(hist+key,1u);
    // Four independent groups of eight pairs per warp. Six halfwords per group.
    U z=literal(a) | (literal(b)<<6);
    U lane=threadIdx.x&3, next=__shfl_down_sync(ALL,z,1);
    if(lane<3) lows[(i>>2)*3+lane]=W((z|(next<<12))>>(lane*4));
}
extern "C" __global__ void encode(const U* pairs,const U* table,W* tmp,int* sizes,U nt) {
    U t=(blockIdx.x*blockDim.x+threadIdx.x)>>5, lane=threadIdx.x&31;
    if(t>=nt) return;
    U state=65536,end=(t+1)*PAD;
    #pragma unroll 2
    for(int j=T-32;j>=0;j-=32) {
        U p=pairs[t*T+j+lane], x=p&255, y=(x+(p>>8))&255;
        U e=table[p&65535], f=(e>>16)+1;
        bool esc=max(x,y)>=252;
        U extras=__ballot_sync(ALL,esc);
        end-=__popc(extras);
        if(esc) tmp[end+rank_of(extras,lane)]=W(p>>16);
        bool renorm=(state>>16)>=f;
        U mask=__ballot_sync(ALL,renorm);
        end-=__popc(mask);
        if(renorm){tmp[end+rank_of(mask,lane)]=W(state);state>>=16;}
        U q=state/f;
        state=(q<<16)+(state-q*f)+(e&65535);
    }
    tmp[end-64+lane]=W(state);
    tmp[end-32+lane]=W(state>>16);
    if(!lane) sizes[t]=int((t+1)*PAD-end+64);
}
extern "C" __global__ void collect(const W* tmp,const int* ptr,W* data) {
    U t=blockIdx.x,n=ptr[t+1]-ptr[t];
    for(U i=threadIdx.x;i<n;i+=blockDim.x)data[ptr[t]+i]=tmp[(t+1)*PAD-n+i];
}
extern "C" __global__ void spread(const uint2* entries,uint2* lut,U count) {
    U k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count)return;
    uint2 e=entries[k];
    U f=(e.y>>16)+1, start=e.y&65535;
    // Precompute x+d for every pattern in the shared dictionary.
    U v=e.x&255;
    v|=((v+(e.x>>8))&255)<<8;
    for(U j=0;j<f;j++) lut[start+j]=make_uint2(v|(j<<16),f);
}
__device__ __forceinline__ U restore(U a,U v,U lo) {
    return (((a+v)&1023)<<5) | (lo&31) | ((lo&32)<<10);
}
extern "C" __global__ void decode0(const uint2* __restrict__ lut,const short* axes,U cols,
        const W* low,const int* ptr,const W* data,U* dst,U tiles,U* err) {
    constexpr bool Wide=0;
    U t=(blockIdx.x*blockDim.x+threadIdx.x)>>5, lane=threadIdx.x&31;
    if(t>=tiles)return;
    U pos=ptr[t], stop=ptr[t+1], s=data[pos+lane]|(U(data[pos+lane+32])<<16);
    pos+=64;
    #pragma unroll 4
    for(U j=0;j<T;j+=32) {
        U i=t*T+j+lane, col=(2*i)%cols;
        U row=axes[cols+2*i/cols];
        U ax=row+axes[col], ay=row+axes[col+1];
        // The final halfword lookahead touches ptr[0], inside the same allocation.
        U l=3*i/4;
        U bits=(U(low[l])|(U(low[l+1])<<16))>>((i*12)&15);
        uint2 e=lut[s&65535];
        s=(s>>16)*e.y+(e.x>>16);
        U x=e.x&255, y=(e.x>>8)&255;
        U renorm=__ballot_sync(ALL,s<65536);
        U extra=__ballot_sync(ALL,max(x,y)>=252);
        U q=data[min(stop,pos+rank_of(renorm,lane))];
        pos+=__popc(renorm);
        s=s<65536 ? (s<<16)|q : s;
        if(extra) {
            U a=data[min(stop,pos+rank_of(extra,lane))];
            x=expand(x,a);
            y=expand(y,a>>8);
            pos+=__popc(extra);
        }
        U a=restore(ax,x,bits), b=restore(ay,y,bits>>6);
        if constexpr(Wide){dst[2*i]=a<<16;dst[2*i+1]=b<<16;}
        else dst[i]=a|(b<<16);
    }
    if(s!=65536||pos!=stop) atomicOr(err,8u);
}
extern "C" __global__ void decode1(const uint2* __restrict__ lut,const short* axes,U cols,
        const W* low,const int* ptr,const W* data,U* dst,U tiles,U* err) {
    constexpr bool Wide=1;
    U t=(blockIdx.x*blockDim.x+threadIdx.x)>>5, lane=threadIdx.x&31;
    if(t>=tiles)return;
    U pos=ptr[t], stop=ptr[t+1], s=data[pos+lane]|(U(data[pos+lane+32])<<16);
    pos+=64;
    #pragma unroll 4
    for(U j=0;j<T;j+=32) {
        U i=t*T+j+lane, col=(2*i)%cols;
        U row=axes[cols+2*i/cols];
        U ax=row+axes[col], ay=row+axes[col+1];
        // The final halfword lookahead touches ptr[0], inside the same allocation.
        U l=3*i/4;
        U bits=(U(low[l])|(U(low[l+1])<<16))>>((i*12)&15);
        uint2 e=lut[s&65535];
        s=(s>>16)*e.y+(e.x>>16);
        U x=e.x&255, y=(e.x>>8)&255;
        U renorm=__ballot_sync(ALL,s<65536);
        U extra=__ballot_sync(ALL,max(x,y)>=252);
        U q=data[min(stop,pos+rank_of(renorm,lane))];
        pos+=__popc(renorm);
        s=s<65536 ? (s<<16)|q : s;
        if(extra) {
            U a=data[min(stop,pos+rank_of(extra,lane))];
            x=expand(x,a);
            y=expand(y,a>>8);
            pos+=__popc(extra);
        }
        U a=restore(ax,x,bits), b=restore(ay,y,bits>>6);
        if constexpr(Wide){dst[2*i]=a<<16;dst[2*i+1]=b<<16;}
        else dst[i]=a|(b<<16);
    }
    if(s!=65536||pos!=stop) atomicOr(err,8u);
}
