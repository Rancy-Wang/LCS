// SM80. All pointers and temporary buffers are owned by the captured stream.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
using bf = __nv_bfloat16;
constexpr int H = 2304;

__device__ __forceinline__ float reduce(float x) {
    #pragma unroll
    for (int d=16;d;d/=2) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}

// One CTA per (query,token). The same state pointers also serve the 48
// message queries, with no per-row stack/transpose or per-layer BMM calls.
template<int N>
__global__ void mix(const float* b0,const float* b1,const float* b2,const float* b3,
                     const float* b4,const float* q,float* out,int rows) {
    const float* ptr[5]={b0,b1,b2,b3,b4};
    int t=threadIdx.x, r=blockIdx.x, j=blockIdx.y;
    q+=j*H;
    float dot[N]={}, ss[N]={};
    #pragma unroll
    for (int i=t;i<H;i+=256) {
        float a=q[i];
        #pragma unroll
        for(int b=0;b<N;b++){
            float x=ptr[b][r*H+i];
            dot[b]+=a*x;
            ss[b]+=x*x;
        }
    }
    __shared__ float values[N][2][8], coeff[N];
    #pragma unroll
    for(int b=0;b<N;b++){
        float d=reduce(dot[b]), s=reduce(ss[b]);
        if(!(t&31)){values[b][0][t/32]=d; values[b][1][t/32]=s;}
    }
    __syncthreads();
    if(t<32){
        float scale[N], score[N], mx=-INFINITY, den=0;
        #pragma unroll
        for(int b=0;b<N;b++){
            float d=reduce(t<8?values[b][0][t]:0);
            float s=reduce(t<8?values[b][1][t]:0);
            scale[b]=rsqrtf(s*(1.f/H)+1.e-6f);
            score[b]=d*scale[b]*(1.f/48.f);
            mx=fmaxf(mx,score[b]);
        }
        #pragma unroll
        for(int b=0;b<N;b++){score[b]=expf(score[b]-mx);den+=score[b];}
        if(!t) for(int b=0;b<N;b++) coeff[b]=score[b]/den*scale[b];
    }
    __syncthreads();
    #pragma unroll
    for(int i=t;i<H;i+=256){
        float sum=0;
        #pragma unroll
        for(int b=0;b<N;b++)sum+=coeff[b]*ptr[b][r*H+i];
        out[(j*rows+r)*H+i]=sum;
    }
}

extern "C" void mix_rows(cudaStream_t s,const float* a,const float* b,const float* c,
                         const float* d,const float* e,const float* q,float* out,
                         int n,int rows,int queries){
    dim3 grid(rows,queries);
    #define MIX(k) if(n==k) mix<k><<<grid,256,0,s>>>(a,b,c,d,e,q,out,rows)
    MIX(1); MIX(2); MIX(3); MIX(4); MIX(5);
}

// Normalize both message inputs into adjacent columns. Final mixing and
// post-gate RMS use the same CTA; speculative rows bypass the message loads.
template<bool Input>
__global__ void norm_gate(const float* x,const float* m,const float* fg,const bf* w,bf* y,int nv){
    int t=threadIdx.x, r=blockIdx.x, j=blockIdx.y;
    float v[9],sum=0;
    #pragma unroll
    for(int k=0;k<9;k++){
        int i=t+k*256;
        float z=x[r*H+i];
        if(Input) {
            if(j) z=m[r*H+i];
        }else if(r<nv){
            z=(1.f-tanhf(fg[r*2*H+i]))*z+tanhf(fg[r*2*H+H+i])*m[r*H+i];
        }
        v[k]=z;sum+=z*z;
    }
    __shared__ float tmp[8];
    sum=reduce(sum);
    if(!(t&31))tmp[t/32]=sum;
    __syncthreads();
    if(t<32){
        sum=reduce(t<8?tmp[t]:0.f);
        if(!t)tmp[0]=rsqrtf(sum*(1.f/H)+1.e-6f);
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<9;k++){
        int i=t+k*256;
        float z=v[k]*tmp[0];
        if(!Input)z*=__bfloat162float(w[i]);
        y[(Input?(2*r+j):r)*H+i]=__float2bfloat16_rn(z);
    }
}

extern "C" void gate_norm(cudaStream_t s,const float* x,const float* m,const float* fg,
                          const bf* w,bf* y,int nv,int rows){
    if(!w) norm_gate<true><<<dim3(nv,2),256,0,s>>>(x,m,fg,w,y,nv);
    else norm_gate<false><<<rows,256,0,s>>>(x,m,fg,w,y,nv);
}

// One compact job per distinct expert. Assignment indices are t*8 + rank
// in expert-ID order. No padded token matrices or host histogram.
struct Job { int expert, n, ids[8]; };
static_assert(sizeof(Job)==10*sizeof(int), "update the Python job allocator");
__global__ void schedule(const int* ids,Job* jobs,int n){
    int i=threadIdx.x;
    __shared__ int shared[72];
    if(i<n){ shared[i]=ids[i]; jobs[i].n=0; }
    __syncthreads();
    if(i>=n)return;
    int e=shared[i];
    if(e>=128)return;
    // The ninth use starts a separate job. This keeps the hot path a
    // single MMA tile, even when all nine rows route to the same expert.
    int previous=0;
    for(int j=0;j<i;j++) previous+=shared[j]==e;
    if(previous && previous!=8)return;
    Job &job=jobs[i];
    int count=0;
    for(int j=i;j<n && count<8;j++)if(shared[j]==e)job.ids[count++]=j;
    job.expert=e;
    job.n=count;
}

struct alignas(16) Eight { bf v[8]; };
template<int M,int K,bool Up>
__device__ __forceinline__ void tile(const bf* w,const bf* x,float* out,const int* which,int pairs){
    // W layout [E,36,K/16,64,16]. Two lanes cooperate on a single
    // output feature. All M rows consume the same vector load.
    int lane=threadIdx.x&1, row=threadIdx.x/2;
    int col=blockIdx.x*64+row;
    float sum[M]={};
    int index[M];
    #pragma unroll
    for(int j=0;j<M;j++)index[j]=which[j];
    w+=blockIdx.x*64*K+threadIdx.x*8;
    #pragma unroll 2
    for(int k=blockIdx.z;k<K/16;k+=gridDim.z){
        Eight a=*reinterpret_cast<const Eight*>(w+k*1024);
        #pragma unroll
        for(int j=0;j<M;j++){
            int p=Up?index[j]/8:index[j];
            Eight b=*reinterpret_cast<const Eight*>(x+p*K+k*16+lane*8);
            #pragma unroll
            for(int i=0;i<8;i++) sum[j]+=__bfloat162float(a.v[i])*__bfloat162float(b.v[i]);
        }
    }
    #pragma unroll
    for(int j=0;j<M;j++){
        float z=sum[j]+__shfl_xor_sync(0xffffffff,sum[j],1);
        if(!lane) out[(blockIdx.z*pairs+index[j])*H+col]=z;
    }
}

template<int K,bool Up>
__global__ void project(const bf* A,const bf* x,const int* ids,const Job* jobs,float* out,int pairs){
    int i=blockIdx.y;
    int e=ids[i];
    if(e>=128)return;
    if(pairs==8){
        tile<1,K,Up>(A+e*H*K,x,out,&i,pairs);
        return;
    }
    const Job& j=jobs[i];
    // Only the owner of this expert has a nonzero count.
    const bf* w=A+e*H*K;
    #define ROWS(m) case m: tile<m,K,Up>(w,x,out,j.ids,pairs);break
    switch(j.n){ROWS(1); ROWS(2); ROWS(3); ROWS(4); ROWS(5); ROWS(6); ROWS(7); ROWS(8);}
}


// One warp owns 16 output coordinates. Every warp reads each 16x16
// weight tile once. An 8-column tensor instruction uses the compact job
// indices as its B addresses, without staging a padded activation matrix.
template<int K,bool Up,bool Single>
__device__ __forceinline__ void mma_tile(const bf* w,const bf* x,float* out,
                                         const int* which,int count,int pairs){
    const int lane=threadIdx.x%32, r=lane/4, c=lane%4;
    const int row=16*(threadIdx.x/32)+r;
    const int j=Single?int(blockIdx.y):which[r<count?r:0];
    const int p=Up?j/8:j;
    const unsigned* a=reinterpret_cast<const unsigned*>(w+blockIdx.x*64*K+row*16)+c;
    const unsigned* b=reinterpret_cast<const unsigned*>(x+p*K)+c;
    float f0=0,f1=0,f2=0,f3=0;
    #pragma unroll 4
    for(int k=blockIdx.z;k<K/16;k+=gridDim.z){
        const unsigned* v=a+k*512;
        const unsigned* u=b+k*8;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(f0),"+f"(f1),"+f"(f2),"+f"(f3)
            : "r"(v[0]),"r"(v[64]),"r"(v[4]),"r"(v[68]),"r"(u[0]),"r"(u[4]));
    }
    for(int l=0;l<2;l++){
        int t=c*2+l;
        if(t<count){
            int ix=Single?int(blockIdx.y):which[t];
            float* y=out+(blockIdx.z*pairs+ix)*H+blockIdx.x*64+row;
            y[0]=l?f1:f0;
            y[8]=l?f3:f2;
        }
    }
}

template<int K,bool Up,bool Single>
__global__ void tensor_project(const bf* A,const bf* x,const int* ids,const Job* jobs,float* out,int pairs){
    int i=blockIdx.y;
    int e=ids[i];
    if(e>=128)return;
    if constexpr(Single){
        mma_tile<K,Up,true>(A+e*H*K,x,out,nullptr,1,pairs);
    }else{
        int n=jobs[i].n;
        if(n)mma_tile<K,Up,false>(A+e*H*K,x,out,jobs[i].ids,n,pairs);
    }
}

// A warp consumes contiguous K vectors. Each warp reuses the same weight
// load for every active row. The last warp handles the untied head's odd size.
template<int M,int K>
__global__ void dense_warp(const bf* x,const bf* w,bf* y,int n){
    int row=blockIdx.x*4+threadIdx.x/32;
    if(row>=n)return;
    int lane=threadIdx.x%32;
    float z[M]={};
    #pragma unroll 3
    for(int k=lane*8;k<K;k+=256){
        Eight a=*reinterpret_cast<const Eight*>(w+row*K+k);
        #pragma unroll
        for(int j=0;j<M;j++){
            Eight b=*reinterpret_cast<const Eight*>(x+j*K+k);
            #pragma unroll
            for(int i=0;i<8;i++) z[j]+=__bfloat162float(a.v[i])*__bfloat162float(b.v[i]);
        }
    }
    #pragma unroll
    for(int j=0;j<M;j++){
        float sum=reduce(z[j]);
        if(!lane)y[j*n+row]=__float2bfloat16_rn(sum);
    }
}

extern "C" void dense_batch(cudaStream_t s,const bf* x,const bf* w,bf* y,int m,int n,int k){
    #define DENSE(t) if(m==t){if(k==2304) dense_warp<t,2304><<<(n+3)/4,128,0,s>>>(x,w,y,n); \
                  else dense_warp<t,3072><<<(n+3)/4,128,0,s>>>(x,w,y,n);}
    DENSE(1); DENSE(2); DENSE(3); DENSE(4); DENSE(5); DENSE(6); DENSE(7); DENSE(8); DENSE(9);
}

__device__ __forceinline__ float merge(const float* p,int i,int stride,int splits){
    float x=p[i];
    for(int j=1;j<splits;j++)x+=p[i+j*stride];
    return __bfloat162float(__float2bfloat16_rn(x));
}

__global__ void activate(const float* src,bf* dst,const int* ids,int pairs,int splits){
    int j=blockIdx.y, i=blockIdx.x*128+threadIdx.x;
    if(ids[j]>=128)return;
    float g=merge(src,j*H+i,pairs*H,splits);
    float u=merge(src,j*H+i+1152,pairs*H,splits);
    float z=tanhf(g*.25f)*4.f/(1.f+expf(-g))*(tanhf(u/25.f)*25.f);
    dst[j*1152+i]=__float2bfloat16_rn(z);
}

__global__ void weighted(const float* src,const int* ids,const float* p,bf* y,int pairs,int splits){
    int row=blockIdx.y, i=blockIdx.x*128+threadIdx.x;
    float x=0;
    if(ids[row*8]<128){
        #pragma unroll
        for(int k=0;k<8;k++){
            int j=row*8+k;
            x+=p[j]*merge(src,j*H+i,pairs*H,splits);
        }
    }
    y[row*H+i]=__float2bfloat16_rn(x);
}

extern "C" void experts(cudaStream_t s,const bf* x,const bf* gu,const bf* down,
                        const int* ids,const float* p,Job* jobs,float* temp,bf* act,
                        bf* y,int rows,int splits,int tensor){
    int pairs=8*rows;
    if(rows>1){
        schedule<<<1,96,0,s>>>(ids,jobs,pairs);
    }
    dim3 grid(36,pairs,splits);
    if(!tensor) project<2304,true><<<grid,128,0,s>>>(gu,x,ids,jobs,temp,pairs);
    else if(rows==1) tensor_project<2304,true,true><<<grid,128,0,s>>>(gu,x,ids,jobs,temp,pairs);
    else tensor_project<2304,true,false><<<grid,128,0,s>>>(gu,x,ids,jobs,temp,pairs);
    activate<<<dim3(9,pairs),128,0,s>>>(temp,act,ids,pairs,splits);
    if(!tensor) project<1152,false><<<grid,128,0,s>>>(down,act,ids,jobs,temp,pairs);
    else if(rows==1) tensor_project<1152,false,true><<<grid,128,0,s>>>(down,act,ids,jobs,temp,pairs);
    else tensor_project<1152,false,false><<<grid,128,0,s>>>(down,act,ids,jobs,temp,pairs);
    weighted<<<dim3(18,rows),128,0,s>>>(temp,ids,p,y,pairs,splits);
}

// A fixed tree for the FP32 gate and router products. The batch dimension
// is independent of the reduction dimension and never changes the tree.
template<int K>
__global__ void fp_rows(const float* x,const float* w,float* y,int n){
    int row=blockIdx.x*4+threadIdx.x/32, j=blockIdx.y, lane=threadIdx.x%32;
    float acc=0;
    #pragma unroll 2
    for(int i=lane;i<K;i+=32)acc+=w[row*K+i]*x[j*K+i];
    acc=reduce(acc);
    if(!lane)y[j*n+row]=acc;
}
extern "C" void fp_batch(cudaStream_t s,const float* x,const float* w,float* y,int m,int n,int k){
    if(k==64)fp_rows<64><<<dim3(n/4,m),128,0,s>>>(x,w,y,n);
    else fp_rows<2304><<<dim3(n/4,m),128,0,s>>>(x,w,y,n);
}

// FP32 router logits, 128 real experts, eight winners. A warp handles
// one token. Ordered integer keys allow SM80's single warp max instruction
// to compare signed FP32 scores (including negative bias).
__device__ __forceinline__ unsigned ordered(float x){
    unsigned v=__float_as_uint(x==0.f?0.f:x);
    return (v>>31)?~v:(v^0x80000000U);
}
__global__ void route_rows(const float* logits,const float* bias,
                           const bool* valid,int* ids,float* weights){
    int j=blockIdx.x, t=threadIdx.x;
    if(!valid[j]){
        if(t<8){ids[8*j+t]=128;weights[8*j+t]=0;}
        return;
    }
    float prob[4];
    unsigned scores[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        int e=t+32*i;
        prob[i]=1.f/(1.f+expf(-logits[128*j+e]));
        scores[i]=ordered(prob[i]+bias[e]);
    }
    int winner=0;
    float weight=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        unsigned hi=max(max(scores[0],scores[1]),max(scores[2],scores[3]));
        hi=__reduce_max_sync(0xffffffff,hi);
        int e=128;
        #pragma unroll
        for(int i=0;i<4;i++)if(scores[i]==hi)e=min(e,t+32*i);
        int which=__reduce_min_sync(0xffffffff,e);
        float local=0;
        #pragma unroll
        for(int i=0;i<4;i++){
            if(which==t+32*i){scores[i]=0;local=prob[i];}
        }
        float p=__shfl_sync(0xffffffff,local,which%32);
        if(t==k){winner=which;weight=p;}
    }
    if(t<8){
        float den=weight;
        #pragma unroll
        for(int i=1;i<=4;i*=2)den+=__shfl_down_sync(255,den,i);
        den=__shfl_sync(255,den,0);
        int rank=0;
        #pragma unroll
        for(int i=0;i<8;i++)rank+=__shfl_sync(255,winner,i)<winner;
        ids[8*j+rank]=winner;
        weights[8*j+rank]=weight/(den+1.e-20f)*8.f;
    }
}
extern "C" void route_batch(cudaStream_t s,const float* logits,const float* bias,
                             const bool* valid,int* ids,float* weights,int m){
    route_rows<<<m,32,0,s>>>(logits,bias,valid,ids,weights);
}
