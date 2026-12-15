// SPDX-License-Identifier: GPL-3.0-only
// Warp-parallel rANS for the RSDELTA1 byte stream (one dictionary).
#include <cuda_runtime.h>
using U=unsigned;using W=unsigned short;using B=unsigned char;
constexpr U M=4096,L=65536,ALL=~0u,T=16384,PAD=T+64;
__device__ __forceinline__ U prefix(U m,U lane){return __popc(m&((1u<<lane)-1));}
extern "C" __global__ void histogram(const B* bytes,U* hist,U n){
    U k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    atomicAdd(hist+bytes[k],1u);
}
extern "C" __global__ void compress(const B* bytes,const W* cdf,W* tmp,int* counts,U n){
    U t=(blockIdx.x*blockDim.x+threadIdx.x)/32, i=threadIdx.x&31;
    if(t*T>=n)return;
    U s=L,end=(t+1)*PAD;
    #pragma unroll 4
    for(int j=T-32;j>=0;j-=32){
        U k=t*T+j+i;
        bool valid=k<n;
        U q=valid?bytes[k]:0;
        U a=valid?cdf[q]:0,f=valid?cdf[q+1]-a:M;
        bool write=(s>>20)>=f;
        U mask=__ballot_sync(ALL,write);
        end-=__popc(mask);
        if(write){tmp[end+prefix(mask,i)]=W(s);s>>=16;}
        U u=s/f;
        s=u*M+(s-u*f)+a;
    }
    tmp[end-64+i]=W(s);tmp[end-32+i]=W(s>>16);
    if(!i)counts[t]=int((t+1)*PAD-end+64);
}
extern "C" __global__ void expand(const W* cdf,U* lut){
    U i=threadIdx.x;
    U a=cdf[blockIdx.x*257+i],f=cdf[blockIdx.x*257+i+1]-a;
    for(U j=0;j<f;++j)lut[blockIdx.x*M+a+j]=i|((f-1)<<8)|(j<<20);
}
extern "C" __global__ void decompress(const U* __restrict__ lut,const int* offs,const W* __restrict__ data,
    B* bytes,U* err,U n){
    U t=(blockIdx.x*blockDim.x+threadIdx.x)/32,i=threadIdx.x&31;
    if(t*T>=n)return;
    U pos=offs[t],stop=offs[t+1],s=data[pos+i]|(U(data[pos+i+32])<<16);
    pos+=64;
    #pragma unroll 4
    for(U j=0;j<T && t*T+j<n;j+=32){
        U k=t*T+j+i;
        bool valid=k<n;
        U a=lut[(s&(M-1))];
        U f=((a>>8)&4095)+1;
        s=valid?(s>>12)*f+(a>>20):s;
        U mask=__ballot_sync(ALL,s<L);
        U r=data[min(stop,pos+prefix(mask,i))];
        pos+=__popc(mask);
        s=s<L?(s<<16)|r:s;
        if(valid)bytes[k]=B(a);
    }
    if(s!=L||pos!=stop)atomicOr(err,4u);
}
