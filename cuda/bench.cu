// One warp per contiguous group. Normal finite block maxima with a legal
// fine scale only. Outputs are packed E2M1 bytes and one E8M0 byte.
__device__ int code(int j) {
 return (j>256)+(j>=768)+(j>1280)+(j>=1792)+(j>2560)+(j>=3584)+(j>5120);
}
__device__ int recon(int c) {
 return c<=4 ? c*512 : (c==5 ? 3072 : (c==6 ? 4096 : 6144));
}
template<int mode>
__device__ void encode(const unsigned short *input, unsigned char *out, unsigned char *scales) {
 int i=blockIdx.x*blockDim.x+threadIdx.x, lane=i&31;
 int w=input[i], a=w&32767, peak=a;
 #pragma unroll
 for(int k=16;k;k>>=1) peak=max(peak,__shfl_xor_sync(0xffffffff,peak,k));
 int s=(peak>>7)-2+((peak&127)>=96);
 int j=((a&127)+128)<<3;
 j=(j<<3)>>min(31,s-(a>>7)+3);
 int coarse=code(j), fine=0, diff=0;
 // When the peak has mantissa 15..95, normalised M >= 143/32.
 bool need=(peak&127)<15 || (peak&127)>=96;
 if(mode==0 || need) {
    if(mode==2) {
        diff=max(0,4*j-14336)-max(0,128-abs(j-256))-max(0,128-abs(j-768));
    } else {
        fine=code(j*2);
        int a1=j-recon(coarse), a2=j-recon(fine)/2;
        diff=a2*a2-a1*a1;
    }
    #pragma unroll
    for(int k=16;k;k>>=1) diff+=__shfl_xor_sync(0xffffffff,diff,k);
 }
 bool smaller=diff<0;
 int c=(mode==2 ? code(j<<smaller) : (smaller?fine:coarse)) | ((w>>12)&8);
 int hi=__shfl_down_sync(0xffffffff,c,1);
 if(!(lane&1)) out[i/2]=c|(hi<<4);
 if(!lane) scales[i/32]=s-smaller;
}
#define WRAP(name,m) extern "C" __global__ void name(const unsigned short *x,unsigned char *y,unsigned char *s){encode<m>(x,y,s);}
WRAP(dual,0)
WRAP(pruned,1)
WRAP(score,2)
