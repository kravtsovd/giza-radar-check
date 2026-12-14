// Re-evaluation of the Piramidi backprojection equations, source in independent_plan.json.
// keep the stable difference and float32 order even far from the reference point.
#include <cmath>
#include <complex>
#include <algorithm>
using Pixel=std::complex<float>;
static inline float delta(const float* coef,float x,float y,float norm2) {
    float along=y*coef[3]+x*coef[2];
    float diff=norm2-(2.0f*coef[0])*along;
    return diff/(std::sqrt(diff+coef[1])+coef[0]);
}
extern "C" int accumulate(int n,int h,int w,int M,const float* x,const float* y,
                          const float* lines,const Pixel* signal,const float* amp,
                          float per_m,float cycles,Pixel* image,Pixel* once,int both) {
    if(n<=0 || h<=0 || w<=0 || M<=0 || per_m<=0.f || cycles<=0.f) return 1;
    for(int row=0;row<h;row+=8) {
        for(int j=0;j<n;++j) {
            const float* a=lines+8*j;
            const Pixel* q=signal+j*M;
            for(int i=row;i<std::min(row+8,h);++i) {
                const float v=y[i];
                const int off=i*w;
                for(int k=0;k<w;++k) {
                    const float u=x[k];
                    const float r2=u*u+v*v;
                    float metres=delta(a,u,v,r2)+delta(a+4,u,v,r2);
                    float pos=metres*per_m;
                    if(pos<0.f) pos+=M;
                    if(!(pos>=0.f && pos<=M))return 2;
                    int idx=int(pos);
                    float f=pos-idx;
                    if(idx==M)idx=0;
                    Pixel raw=q[idx]*(1.f-f)+q[idx+1==M?0:idx+1]*f;
                    float phase=metres*cycles;
                    float theta=(phase-std::floor(phase))*6.283185307179586477f;
                    Pixel z=raw*Pixel(std::cos(theta),std::sin(theta));
                    image[off+k]+=z;
                    if(both)once[off+k]+=z/amp[j];
                }
            }
        }
    }
    return 0;
}

