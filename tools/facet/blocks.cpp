// The two echoes must use identical coordinates, interpolation and complex phase.
#include <cstddef>
#include <cmath>
#include <algorithm>
#include <complex>
#include <limits>
using F = std::complex<float>;
using D = std::complex<double>;
static inline double chord(const double *p, const double *b){
    const double x=b[0]-p[0], y=b[1]-p[1], z=b[2]-p[2];
    return std::sqrt(x*x+y*y+z*z);
}
static inline double travel(const double *p, const double *orb){
    return (chord(p,orb)+chord(p,orb+3)-orb[6])/299792458.;
}
extern "C" void edges(int np,int nt,const double* points,const double* orbit,double *limit){
    double least=std::numeric_limits<double>::infinity(), most=-least;
    for(int t=0;t<nt;t++){
        const bool exact = t==0 || t==nt/2 || t+1==nt;
        const int stride=exact ? 1:std::max(1,np/400);
        for(int i=0;i<np;i+=stride){
            const double r=travel(points+3*i,orbit+10*t);
            least=std::min(least,r);most=std::max(most,r);
        }
    }
    limit[0]=least;limit[1]=most;
}

extern "C" int sum_pair(int np,int nt,int width,int start,double rate,double carrier,
    const double* points, const double* orbit, const F* observed, const F* model, F* out){
    const double twopi = 2*std::acos(-1.);
    for(int t=0;t<nt;t++){
        const auto *u=orbit+10*t;
        const long line=static_cast<long>(t)*width;
        const double q=u[9];
        for(int i=0;i<np;i++){
            const double delay=travel(points+3*i,u)+u[7];
            const double bin=8.*((delay+u[8])*rate-start);
            const auto ix=static_cast<long>(std::floor(bin));
            if(ix<0||ix+1>=width)return 1;
            const float h=static_cast<float>(bin-ix);
            const double cycles=carrier*delay;
            const D wave=std::polar(1.,q-twopi*(cycles-std::nearbyint(cycles)));
            const long a=line+ix;
            const auto k=2*(np*(t/16)+i);
            const F z0=observed[a]*(1.f-h)+observed[a+1]*h;
            const F z1=model[a]*(1.f-h)+model[a+1]*h;
            out[k]=F(D(out[k])+D(z0)*wave);
            out[k+1]=F(D(out[k+1])+D(z1)*wave);
        }
    }
    return 0;
}

