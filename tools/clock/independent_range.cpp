// Compact range matched filters. The phase sign and pulse order are fixed by independent_image.py.
// https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688825735
#include <cmath>
#include <complex>
#include <cstdint>

// reset the oscillator every 256 bins to bound roundoff. Inputs are already native-endian integers.
extern "C" void three(const int16_t *data, int n, int K, const double *lengths,
                      double start, double step, double *result) {
    using Z=std::complex<double>;
    for (int i=0; i<n; ++i) {
        const auto *pulse = data + size_t(i)*K*2;
        const double *a=lengths+3*i;
        Z s[3]={}, w[3];
        for(int k=0;k<3;++k) w[k]=std::polar(1.,step*a[k]);
        for(int lo=0;lo<K;lo+=256) {
            int end=lo+256<K ? lo+256:K;
            double phase=start+lo*step;
            Z e[3];
            for(int k=0;k<3;++k) e[k]=std::polar(1.,phase*a[k]);
            for(int j=lo;j<end;++j) {
                Z x(pulse[2*j],pulse[2*j+1]);
                for(int k=0;k<3;++k) {
                    s[k]+=x*e[k]; e[k]*=w[k];
                }
            }
        }
        for(int k=0;k<3;++k) {
            result[6*i+2*k]=s[k].real()/K;
            result[6*i+2*k+1]=s[k].imag()/K;
        }
    }
}

