// use a specified accumulation order for the roundoff analysis.
// The inputs are row-major pairs of real and imaginary binary64 numbers.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <cfloat>
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double)==8);
extern "C" int precision_check(){
    volatile double tiny=std::numeric_limits<double>::min();
    return FLT_EVAL_METHOD==0 && std::fegetround()==FE_TONEAREST && tiny*0.25>0;
}

template<int block>
static inline void part(int inner, int n, const double* __restrict a, const double* __restrict b, double* __restrict dst){
    // A real and imaginary dot per output. No three-product trick or reduction across k.
    double re[block]={}, im[block]={};
    for(int k=0;k<inner;k++){
        double x=a[2*k], y=a[2*k+1];
        const double* row=b+2*static_cast<std::size_t>(k)*n;
        for(int j=0;j<block;j++){
            re[j]+=x*row[2*j]-y*row[2*j+1];
            im[j]+=y*row[2*j]+x*row[2*j+1];
        }
    }
    for(int j=0;j<block;j++){dst[2*j]=re[j];dst[2*j+1]=im[j];}
}
extern "C" void multiply(int m,int inner,int n,const double *a,const double *b,double *out){
    for(int i=0;i<m;i++){
        int j=0;
        for(;j+8<=n;j+=8)part<8>(inner,n,a,b+2*j,out+2*j);
        for(;j<n;j++)part<1>(inner,n,a,b+2*j,out+2*j);
        a+=2*inner;out+=2*n;
    }
}
extern "C" void waves(int n,int count,int K,const double *t,const double *freq,double *out){
    // Reduce in cycles. No angle greater than pi/4 enters the polynomial.
    constexpr double tau=0x1.921fb54442d18p+2;
    for(int i=0;i<n;i++)for(int j=0;j<count;j++)for(int k=-K;k<=K;k++){
        double u=(t[i]*freq[j])*k;
        int quarter=static_cast<int>(std::nearbyint(4*u));
        double x=tau*(u-quarter*.25);
        double co=1.,sn=x, term=x;
        for(int a=2;a<=18;a+=2){
            term=-(term*x)/a;
            co+=term;
            term=(term*x)/(a+1);
            sn+=term;
        }
        switch((quarter%4+4)%4){
            case 0:*out++=co;*out++=sn;break;
            case 1:*out++=-sn;*out++=co;break;
            case 2:*out++=-co;*out++=-sn;break;
            case 3:*out++=sn;*out++=-co;break;
        }
    }
}

