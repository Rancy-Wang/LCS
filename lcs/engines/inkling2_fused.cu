// SM80 decode specializations. All tensor pointers belong to the caller's stream.
// Shape-specific reductions match contiguous single-row eager arithmetic.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <stdint.h>
using bf=__nv_bfloat16;

__device__ float warp_sum(float v) {
    #pragma unroll
    for (int i=1;i<32;i*=2) v+=__shfl_down_sync(0xffffffff,v,i);
    return v;
}

template<int N, int V>
__global__ void normalize(const float* x,const bf* weight,float* out,bf* dst,int stride) {
    constexpr int H=2304;
    const int t=threadIdx.x,r=blockIdx.x;
    float part[V]={};
    x+=r*stride;
    #pragma unroll
    for(int c=0;c<H;c+=N*V) {
        #pragma unroll
        for (int j=0;j<V;j++) {
            int k=c+t*V+j;
            if(k<H) part[j]+=x[k]*x[k];
        }
    }
    float a=part[0];
    #pragma unroll
    for(int j=1;j<V;j++) a+=part[j];
    __shared__ float tmp[N];
    tmp[t]=a;
    #pragma unroll
    for(int step=N/2;step>=32;step>>=1) {
        __syncthreads();
        if(t<step) {
            a+=tmp[t+step];
            tmp[t]=a;
        }
    }
    if(t<32) {
        a=warp_sum(a);
        if(!t) tmp[0]=rsqrtf(a*(1.f/H)+1.e-6f);
    }
    __syncthreads();
    float factor=tmp[0];
    for(int k=t;k<H;k+=N) {
        float value=x[k]*factor;
        if(weight) value*=__bfloat162float(weight[k]);
        if(out) out[r*H+k]=value;
        else dst[r*H+k]=__float2bfloat16_rn(value);
    }
}

extern "C" void rms(cudaStream_t s,const float* x,const bf* weight,float* out,bf* dst,int stride,int rows,int width,int vec) {
    #define TRY_RMS(n,v) if(width==n && vec==v) { normalize<n,v><<<rows,n,0,s>>>(x,weight,out,dst,stride); return; }
    TRY_RMS(512,4)
    TRY_RMS(256,4)
    TRY_RMS(128,4)
    TRY_RMS(512,2)
    TRY_RMS(256,2)
    TRY_RMS(128,2)
    #undef TRY_RMS
}

__global__ void gate_kernel(const float* a,const float* b,const float* f,const float* g,float* out,int nv,int stride) {
    const int r=blockIdx.y, k=blockIdx.x*256+threadIdx.x, i=r*2304+k;
    float u=a[r*stride+k];
    if(r<nv) {
        float v=b[r*stride+k];
        u=__fmul_rn(1.f-tanhf(f[i]),u)+__fmul_rn(tanhf(g[i]),v);
    }
    out[i]=u;
}
extern "C" void gate(cudaStream_t s,const float* a,const float* b,const float* f,const float* g,float* out,int nv,int rows) {
    gate_kernel<<<dim3(9,rows),256,0,s>>>(a,b,f,g,out,nv,2304);
}

__global__ void combine_kernel(const bf* a,const bf* gate,bf* out) {
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=__float2bfloat16_rn(__bfloat162float(a[i])*(1.f/(1.f+expf(-__bfloat162float(gate[i])))));
}
extern "C" void combine(cudaStream_t s,const bf* a,const bf* gate,bf* out,int rows) {
    combine_kernel<<<12*rows,256,0,s>>>(a,gate,out);
}

// Softcapped output fragments and L2 norm inputs have fixed feature strides.
template<int D,int W, bool Value>
__global__ void qkv_kernel(const bf* inp, const float* scale,bf* output,int heads) {
    int vec=blockIdx.x, lane=threadIdx.x;
    inp+=vec*D;
    output+=vec*D;
    constexpr int CNT=D/W;
    float x[CNT];
    float total=0;
    #pragma unroll
    for(int j=0;j<CNT;j++) {
        int k=j*W+lane;
        float v=__bfloat162float(inp[k]);
        if(scale) v*=scale[(vec%heads)*D+k];
        x[j]=v;
        total+=v*v;
    }
    __shared__ float temp[128];
    temp[lane]=total;
    if constexpr(W>32) {
        __syncthreads();
        if(lane<32) total+=temp[lane+32];
    }
    if(lane<32) {
        #pragma unroll
        for(int delta=1;delta<(W<32?W:32);delta*=2)
            total+=__shfl_down_sync(W==16?0xffff:0xffffffff,total,delta);
        if(lane==0) {
            if constexpr(Value) temp[0]=rsqrtf(total*(1.f/D)+1.e-6f);
            else temp[0]=fminf(1.f,(D==16?8.f:22.627416997969522f)*__frcp_rn(sqrtf(total)+1.e-6f));
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<CNT;j++) output[j*W+lane]=__float2bfloat16_rn(x[j]*temp[0]);
}

extern "C" void norm_proj(cudaStream_t s,const bf* inp,const float* scale,bf* out,int rows,int kind) {
    if(kind==0) qkv_kernel<128,32,false><<<rows*24,32,0,s>>>(inp,scale,out,24);
    if(kind==1) qkv_kernel<16,16,false><<<rows*24,16,0,s>>>(inp,scale,out,24);
    if(kind==2) qkv_kernel<128,64,false><<<rows*8,64,0,s>>>(inp,nullptr,out,8);
    if(kind==3) qkv_kernel<128,64,true><<<rows*8,64,0,s>>>(inp,nullptr,out,8);
}

__global__ void gather_kernel(const bf* cache,const bf* tail,bf* out,int cap,int width,int count,int prefix,int first,int start) {
    // Each block copies the K or V of a position into its three GQA heads.
    int p=blockIdx.x, side=blockIdx.y,j=threadIdx.x;
    int vec=j>>4, sub=j&15;
    int absolute=first+p;
    const bf *src=absolute<prefix ? cache+(side*cap+(absolute%cap))*1024
                                 : tail+(side*width+absolute-prefix)*1024;
    uint4 v=reinterpret_cast<const uint4*>(src)[j];
    for(int h=3*vec;h<3*vec+3;h++) {
        int idx=(((side*24+h)*count+p)*16)+sub;
        reinterpret_cast<uint4*>(out)[idx]=v;
    }
}
extern "C" void gather(cudaStream_t s,const bf* cache,const bf* tail,bf* out,int cap,int width,int count,int prefix,int first) {
    gather_kernel<<<dim3(count,2),128,0,s>>>(cache,tail,out,cap,width,count,prefix,first,0);
}

__global__ void bias_kernel(const bf* qk,const bf* rel,const bf* sink,float* out,int count) {
    int c=blockIdx.x*256+threadIdx.x,h=blockIdx.y;
    if(c>count) return;
    if(c==count) {
        out[h*(count+1)+c]=__bfloat162float(sink[h]);
        return;
    }
    bf a=__float2bfloat16_rn(__bfloat162float(qk[h*count+c])*0.08838834764831845f);
    int d=count-1-c;
    if(d<1024) a=__hadd(a,rel[h*1024+d]);
    out[h*(count+1)+c]=__bfloat162float(a);
}
extern "C" void bias(cudaStream_t s,const bf* qk,const bf* rel,const bf* sink,float* out,int count) {
    bias_kernel<<<dim3((count+256)/256,24),256,0,s>>>(qk,rel,sink,out,count);
}

__global__ void sort_kernel(const float* probs,const int64_t* top,const bool* valid,int* ids,float* weights) {
    int row=blockIdx.x, i=threadIdx.x;
    int e=top[row*8+i];
    float p=probs[row*128+e], den=p;
    for(int stride=1;stride<=4;stride*=2)
        den+=__shfl_down_sync(255,den,stride);
    den=__shfl_sync(255,den,0);
    int rank=0;
    for(int j=0;j<8;j++) rank+=top[8*row+j]<e;
    ids[row*8+rank]=valid[row]?e:128;
    weights[row*8+rank]=p/(den+1.e-20f)*8.f;
}
extern "C" void route(cudaStream_t s,const float* probs,const int64_t* top,const bool* valid,int* ids,float* weights,int rows) {
    sort_kernel<<<rows,8,0,s>>>(probs,top,valid,ids,weights);
}
