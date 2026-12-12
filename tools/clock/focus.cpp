// Focus on the phase center of the old pick without changing pulse membership.
// Carries two simultaneous accumulators to compare weighting choices without changing range compression.
#include <cmath>
#include <complex>
#include <cstddef>
#include <algorithm>
using Z = std::complex<double>;
static inline double length(const double *a, const double *b){
    double x=a[0]-b[0],y=a[1]-b[1],z=a[2]-b[2];
    return std::sqrt(x*x+y*y+z*z);
}
extern "C" int line(const double* p, int n, const double* tx, const double* rx, const double* sr,
    const Z *range,int nfft,double df,double fc,double uniform_weight,double look_weight,Z *uniform,Z *look,
    int center,Z *checks,int nprobe,const int *probe){
    double a=length(tx,sr),b=length(rx,sr);
    double scale=nfft*df, turn=-6.283185307179586476925286766559*fc;
    for(int i=0;i<n;i++,p+=3){
        double d=((length(tx,p)-a)+(length(rx,p)-b))/299792458.;
        double k=d*scale;
        int j=(int)std::floor(k);
        if(j<=-nfft/2 || j>=nfft/2)return 1;
        double f=k-j;
        if(j<0)j+=nfft;
        Z z=range[j]*(1.-f)+range[j+1==nfft?0:j+1]*f;
        double theta=turn*d;
        Z y=z*Z(std::cos(theta),std::sin(theta));
        uniform[i]+=uniform_weight*y;
        look[i]+=look_weight*y;
        if(i==center)checks[0]=y;
        if(nprobe>0)for(int m=0;m<nprobe;m++)if(i==probe[m])checks[m+1]=y;
    }
    return 0;
}

