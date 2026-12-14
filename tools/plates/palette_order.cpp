// Test whether standard library order alone predicts nearest-color ties.
// Algorithm reference https://github.com/scipy/scipy/blob/v1.18.1/scipy/spatial/ckdtree/src/build.cxx
// Compile the same file with two C++17 standard libraries. Input 905 integer RGB rows, output permutation only.
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <numeric>
using RGB = std::array<int,3>;
using Key = long long;
constexpr int nrow = 905;
RGB table[nrow];

void arrange(Key *lo, Key *hi) {
    if (hi-lo <= 16) return;
    int dim = -1, width = 0;
    for (int k=0; k<3; ++k) {
        int a=256, b=-1;
        for (Key *j=lo; j<hi; ++j) {
            a=std::min(a,table[*j][k]);
            b=std::max(b,table[*j][k]);
        }
        if (b-a>width) { dim=k; width=b-a; }
    }
    if (dim<0) return;
    auto less = [dim](Key a, Key b){ return table[a][dim]<table[b][dim]; };
    auto pivot = lo+(hi-lo)/2;
    std::nth_element(lo,pivot,hi,less);
    const int m = table[*pivot][dim];
    auto cut = std::partition(lo,pivot,[=](Key r){ return table[r][dim]<m; });
    if (cut==lo) cut=std::partition(lo,hi,[=](Key r){ return table[r][dim]==m; });
    assert(lo<cut && cut<hi);
    arrange(lo,cut);
    arrange(cut,hi);
}
int main(){
    for (auto &rgb:table) for (int &v:rgb) if (!(std::cin>>v) || v<0 || v>255) return 1;
    Key order[nrow];
    std::iota(order,order+nrow,0);
    arrange(order,order+nrow);
    for (Key r:order) std::cout<<r<<'\n';
}

