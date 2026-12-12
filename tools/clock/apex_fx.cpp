// use the archived two-bin convention so +20 dB is referenced to the original pulse, not the final look.
// Exact two-bin evaluation of the historical Hann-windowed zero-padded DFT.
// Frequency-domain point echoes mix with each original complex sample before
// range matching. Tiling keeps the unchanged raw spectrum in CPU cache.
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

using cd = std::complex<double>;
constexpr double two_pi = 6.283185307179586476925286766559;
constexpr int tile = 128;

static void ramp(double* r, double* i, double a, double b, int n) {
    const cd turn(std::cos(b),std::sin(b));
    cd z(std::cos(a),std::sin(a));
    for (int k=0; k<n; ++k) {
        r[k]=z.real(); i[k]=z.imag(); z*=turn;
    }
}

extern "C" void project(const cd* raw, const double* hann, int lo, int hi,
        double f0, double df, int nfft, int sgn, double amp,
        double physical_delay, double focus_delay, double cos_motion,
        const int* state, const double* gain_in_adc, int count, cd* result) {
    const double motions[] = {0, .002, .001, .0005, .0002, .0001};
    const int mid=(hi+lo)/2;
    const double pos=focus_delay*nfft*df;
    const int k0=static_cast<int>(std::floor(pos));
    const double mix=pos-k0;
    const double fc=f0+mid*df;
    const double rot=-sgn*two_pi*fc*focus_delay;
    const cd correction=cd(std::cos(rot),std::sin(rot))*amp;
    const double step0=-sgn*two_pi*k0/nfft;
    const double step1=-sgn*two_pi*(k0+1)/nfft;
    std::fill(result,result+count,cd(0,0));
    const int states=1+*std::max_element(state,state+count);
    for (int start=lo; start<hi; start+=tile) {
        const int n=std::min(tile,hi-start);
        double ar[tile],ai[tile],w0r[tile],w0i[tile],w1r[tile],w1i[tile];
        double sr[6][tile],si[6][tile];
        ramp(w0r,w0i,(start-mid)*step0,step0,n);
        ramp(w1r,w1i,(start-mid)*step1,step1,n);
        for (int j=0;j<states;++j) {
            const double delay=physical_delay+2*motions[j]*cos_motion/299792458.;
            const double phase=sgn*two_pi*delay;
            ramp(sr[j],si[j],phase*(f0+start*df),phase*df,n);
        }
        for(int i=0;i<n;++i) {
            const auto z=raw[start+i]; ar[i]=z.real(); ai[i]=z.imag();
            const double h=hann[start-lo+i];
            w0r[i]=h*((1-mix)*w0r[i]+mix*w1r[i]);
            w0i[i]=h*((1-mix)*w0i[i]+mix*w1i[i]);
        }
        for(int j=0;j<count;++j) {
            const double gain=gain_in_adc[j];
            const double *pr=sr[state[j]], *pi=si[state[j]];
            double re=0,im=0;
            for(int i=0;i<n;++i) {
                const double yr=ar[i]+gain*pr[i],yi=ai[i]+gain*pi[i];
                re+=yr*w0r[i]-yi*w0i[i];
                im+=yr*w0i[i]+yi*w0r[i];
            }
            result[j]+=cd(re,im);
        }
    }
    for(int j=0;j<count;++j) result[j]*=correction;
}

