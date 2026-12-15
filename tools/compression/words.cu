// SPDX-License-Identifier: GPL-3.0-only
// RSWARP02. For trusted, locally generated and hash checked packets.
#include <cuda_runtime.h>
#include <cstdint>
using U=unsigned; using W=unsigned short; using B=unsigned char;
constexpr U L=65536, T=16384, PAD=T+64, ALL=0xffffffffu;
__device__ __forceinline__ U before(U mask,U i){return __popc(mask&((1u<<i)-1));}
__device__ __forceinline__ int offset(const short* axes,U ncol,U idx){
    return axes[idx%ncol]+axes[ncol+idx/ncol];
}
extern "C" __global__ void shift(W* x,const short* axes,U ncol,U n,U* hist){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    W v=x[i];
    if(ncol){
        // Rotation inside each sign, so zeros, subnormals and all bit patterns survive.
        v=(v&32768)|((U(v)-offset(axes,ncol,i))&32767);
        x[i]=v;
    }
    atomicAdd(hist+v,1u);
}
extern "C" __global__ void code(const W* x,const U* enc,W* tmp,int* counts,U tiles){
    U t=(blockIdx.x*blockDim.x+threadIdx.x)/32, i=threadIdx.x&31;
    if(t>=tiles) return;
    U s=L,end=(t+1)*PAD;
    #pragma unroll 4
    for(int j=T-32;j>=0;j-=32){
        U e=enc[x[t*T+j+i]], f=(e>>16)+1;
        bool write=(s>>16)>=f;
        U mask=__ballot_sync(ALL,write);
        end-=__popc(mask);
        if(write){tmp[end+before(mask,i)]=W(s);s>>=16;}
        U q=s/f;
        s=(q<<16)+(s-q*f)+(e&65535);
    }
    tmp[end-64+i]=W(s); tmp[end-32+i]=W(s>>16);
    if(!i) counts[t]=int((t+1)*PAD-end+64);
}
extern "C" __global__ void collect(const W* tmp,const int* ptr,W* data){
    U t=blockIdx.x,n=ptr[t+1]-ptr[t];
    for(U i=threadIdx.x;i<n;i+=blockDim.x)data[ptr[t]+i]=tmp[(t+1)*PAD-n+i];
}
extern "C" __global__ void expand(const uint2* entries,uint2* lut,U nsym){
    U k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nsym)return;
    uint2 e=entries[k];
    U f=(e.y>>16)+1,start=e.y&65535;
    for(U j=0;j<f;j++) lut[start+j]=make_uint2(e.x|(j<<16),f);
}
// Read the next halfword for all lanes, then select only in lanes needing renorm.
// The sentinel at data[stop] is allocated even for the final warp.
extern "C" __global__ void unpack0(const uint2* __restrict__ lut,const int* offsets,
        const W* __restrict__ data,W* dst,U tiles,U* err,U cols,const short* axes){
    constexpr bool Ax=0, F32=0;
    U t=(blockIdx.x*blockDim.x+threadIdx.x)/32, i=threadIdx.x&31;
    if(t>=tiles)return;
    U pos=offsets[t], stop=offsets[t+1], s=data[pos+i]|(U(data[pos+i+32])<<16);
    pos+=64;
    #pragma unroll 4
    for(U j=0;j<T;j+=32){
        U idx=t*T+j+i;
        int d=Ax?offset(axes,cols,idx):0;
        uint2 a=lut[s&65535];
        s=(s>>16)*a.y+(a.x>>16);
        U mask=__ballot_sync(ALL,s<L);
        U r=data[min(stop,pos+before(mask,i))];
        pos+=__popc(mask);
        s=s<L?((s<<16)|r):s;
        W w=Ax?((a.x&32768)|((a.x+d)&32767)):W(a.x);
        if(F32)reinterpret_cast<U*>(dst)[idx]=U(w)<<16;
        else dst[idx]=w;
    }
    if(s!=L||pos!=stop)atomicOr(err,2u);
}
extern "C" __global__ void unpack2(const uint2* __restrict__ lut,const int* offsets,
        const W* __restrict__ data,W* dst,U tiles,U* err,U cols,const short* axes){
    constexpr bool Ax=0, F32=1;
    U t=(blockIdx.x*blockDim.x+threadIdx.x)/32, i=threadIdx.x&31;
    if(t>=tiles)return;
    U pos=offsets[t], stop=offsets[t+1], s=data[pos+i]|(U(data[pos+i+32])<<16);
    pos+=64;
    #pragma unroll 4
    for(U j=0;j<T;j+=32){
        U idx=t*T+j+i;
        int d=Ax?offset(axes,cols,idx):0;
        uint2 a=lut[s&65535];
        s=(s>>16)*a.y+(a.x>>16);
        U mask=__ballot_sync(ALL,s<L);
        U r=data[min(stop,pos+before(mask,i))];
        pos+=__popc(mask);
        s=s<L?((s<<16)|r):s;
        W w=Ax?((a.x&32768)|((a.x+d)&32767)):W(a.x);
        if(F32)reinterpret_cast<U*>(dst)[idx]=U(w)<<16;
        else dst[idx]=w;
    }
    if(s!=L||pos!=stop)atomicOr(err,2u);
}
extern "C" __global__ void unpack1(const uint2* __restrict__ lut,const int* offsets,
        const W* __restrict__ data,W* dst,U tiles,U* err,U cols,const short* axes){
    constexpr bool Ax=1, F32=0;
    U t=(blockIdx.x*blockDim.x+threadIdx.x)/32, i=threadIdx.x&31;
    if(t>=tiles)return;
    U pos=offsets[t], stop=offsets[t+1], s=data[pos+i]|(U(data[pos+i+32])<<16);
    pos+=64;
    #pragma unroll 4
    for(U j=0;j<T;j+=32){
        U idx=t*T+j+i;
        int d=Ax?offset(axes,cols,idx):0;
        uint2 a=lut[s&65535];
        s=(s>>16)*a.y+(a.x>>16);
        U mask=__ballot_sync(ALL,s<L);
        U r=data[min(stop,pos+before(mask,i))];
        pos+=__popc(mask);
        s=s<L?((s<<16)|r):s;
        W w=Ax?((a.x&32768)|((a.x+d)&32767)):W(a.x);
        if(F32)reinterpret_cast<U*>(dst)[idx]=U(w)<<16;
        else dst[idx]=w;
    }
    if(s!=L||pos!=stop)atomicOr(err,2u);
}
extern "C" __global__ void unpack3(const uint2* __restrict__ lut,const int* offsets,
        const W* __restrict__ data,W* dst,U tiles,U* err,U cols,const short* axes){
    constexpr bool Ax=1, F32=1;
    U t=(blockIdx.x*blockDim.x+threadIdx.x)/32, i=threadIdx.x&31;
    if(t>=tiles)return;
    U pos=offsets[t], stop=offsets[t+1], s=data[pos+i]|(U(data[pos+i+32])<<16);
    pos+=64;
    #pragma unroll 4
    for(U j=0;j<T;j+=32){
        U idx=t*T+j+i;
        int d=Ax?offset(axes,cols,idx):0;
        uint2 a=lut[s&65535];
        s=(s>>16)*a.y+(a.x>>16);
        U mask=__ballot_sync(ALL,s<L);
        U r=data[min(stop,pos+before(mask,i))];
        pos+=__popc(mask);
        s=s<L?((s<<16)|r):s;
        W w=Ax?((a.x&32768)|((a.x+d)&32767)):W(a.x);
        if(F32)reinterpret_cast<U*>(dst)[idx]=U(w)<<16;
        else dst[idx]=w;
    }
    if(s!=L||pos!=stop)atomicOr(err,2u);
}
