// Exact weighted union count for joint_counts.py. See postcheck_plan.json.
// preserve ties at all four integer thresholds without enumerating trillions of labels.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

using Count = std::int64_t;
using Point = std::array<int,4>;
struct Cell { Point cost; Count weight; };
using Cloud = std::vector<Cell>;
const Count EXPECTED = 16855282483200LL;

Cell sum(const Cell &a, const Cell &b) {
    Cell c;
    c.weight = a.weight*b.weight;
    for(int j=0;j<4;++j) c.cost[j] = a.cost[j]+b.cost[j];
    return c;
}
Cloud multiply(const Cloud &a, const Cloud &b) {
    Cloud c;
    c.reserve(a.size()*b.size());
    for(const auto &x:a) for(const auto &y:b) c.push_back(sum(x,y));
    return c;
}
struct Node {
    Point lo, hi;
    Count mass;
    int start, end, left, right;
};
struct Tree {
    Cloud pts;
    std::vector<Node> tree;
    int build(int l,int r) {
        int k = int(tree.size());
        tree.push_back({});
        Node node{pts[l].cost,pts[l].cost,0,l,r,-1,-1};
        for(int i=l;i<r;++i) {
            for(int j=0;j<4;++j) {
                node.lo[j]=std::min(node.lo[j],pts[i].cost[j]);
                node.hi[j]=std::max(node.hi[j],pts[i].cost[j]);
            }
            node.mass+=pts[i].weight;
        }
        if(r-l>12) {
            int j=0;
            for(int d=1;d<4;++d) if(node.hi[d]-node.lo[d]>node.hi[j]-node.lo[j]) j=d;
            int m=(l+r)/2;
            std::nth_element(pts.begin()+l,pts.begin()+m,pts.begin()+r,
                             [j](const Cell& a,const Cell& b){return a.cost[j]<b.cost[j];});
            node.left=build(l,m);
            node.right=build(m,r);
        }
        tree[k]=node;
        return k;
    }
    // Query the union of four lower tails. All scores use the same reshuffle.
    Count count(const Point &t, int k=0) const {
        const Node &n=tree[k];
        bool none=true;
        for(int j=0;j<4;++j) {
            if(n.hi[j]<=t[j]) return n.mass;
            none &= (n.lo[j]>t[j]);
        }
        if(none) return 0;
        if(n.left!=-1) return count(t,n.left)+count(t,n.right);
        Count s=0;
        for(int i=n.start;i<n.end;++i) {
            auto &x=pts[i].cost;
            if(x[0]<=t[0]||x[1]<=t[1]||x[2]<=t[2]||x[3]<=t[3]) s+=pts[i].weight;
        }
        return s;
    }
};

int main(int argc,char**argv){
    int n,d;
    if(!(std::cin>>n>>d) || n!=5 || d!=4) return 1;
    Point t;
    for(auto &a:t) std::cin>>a;
    std::array<Cloud,5> u;
    for(auto &v:u){
        int m;
        if(!(std::cin>>m) || m<1 || m>500000) return 2;
        v.resize(m);
        for(auto &item:v){
            for(auto &c:item.cost) if(!(std::cin>>c)||c<0||c>500000) return 3;
            if(!(std::cin>>item.weight)||item.weight<=0||item.weight>500000) return 4;
        }
    }
    if(argc>1) std::swap(u[1],u[4]);
    Tree pool;
    pool.pts=multiply(multiply(u[0],u[3]),u[4]);
    pool.build(0,int(pool.pts.size()));
    Count total=0,hit=0,samples=0,verified=0;
    for(const auto &a:u[2]){
        for(const auto &b:u[1]){
            auto q=sum(a,b);
            Point bound;
            for(int j=0;j<4;++j) bound[j]=t[j]-q.cost[j];
            auto count=pool.count(bound);
            if((samples++%43051)==0){
                Count direct=0;
                for(const auto &x:pool.pts){
                    bool pass=false;
                    for(int j=0;j<4;++j) if(x.cost[j]+q.cost[j]<=t[j]) pass=true;
                    if(pass) direct+=x.weight;
                }
                if(direct!=count) return 5;
                ++verified;
            }
            hit+=q.weight*count;
            total+=q.weight*pool.tree[0].mass;
        }
    }
    if(total!=EXPECTED||hit<=0||hit>=total) return 6;
    std::cout<<"{\"total\":"<<total<<",\"union\":"<<hit<<",\"checked_queries\":"<<verified
             <<",\"queries\":"<<samples<<",\"left_size\":"<<pool.pts.size()<<"}\n";
}
