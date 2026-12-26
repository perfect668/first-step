// Triangle surface audit for rigid CAD, support proxies and the deforming shell.
// Double precision, independent of EnJade. Mesh-local AABB trees. No physics feedback.
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
using Tr = Eigen::Transform<double,3,Eigen::Isometry>;
struct Tri {
    V p[3];
    Tri operator()(const Tr& t) const {return {t*p[0],t*p[1],t*p[2]};}
};
static bool separate(const V& n,const Tri& a,const Tri& b) {
    double norm2=n.squaredNorm();
    if(norm2<1e-30) return false;
    double u=n.dot(a.p[0]),v=n.dot(a.p[1]),w=n.dot(a.p[2]);
    double x=n.dot(b.p[0]),y=n.dot(b.p[1]),z=n.dot(b.p[2]);
    double gap=std::max(std::min({u,v,w})-std::max({x,y,z}),
                        std::min({x,y,z})-std::max({u,v,w}));
    return gap>0 && gap*gap>1e-22*norm2;
}
static bool hit(const Tri& a,const Tri& b) {
    V e[3],f[3];
    for(int i=0;i<3;i++){
        e[i]=a.p[(i+1)%3]-a.p[i];
        f[i]=b.p[(i+1)%3]-b.p[i];
    }
    V n=e[0].cross(e[1]),m=f[0].cross(f[1]);
    if(separate(n,a,b)||separate(m,a,b))return false;
    for(auto& i:e)for(auto& j:f)if(separate(i.cross(j),a,b))return false;
    // Also test in-plane separating directions for coplanar triangles.
    for(auto& i:e)if(separate(n.cross(i),a,b))return false;
    for(auto& j:f)if(separate(m.cross(j),a,b))return false;
    return true;
}
struct Node{
    V center,radius;
    int left=-1,right=-1,id=-1;
};
struct Tree{
    std::vector<Tri> t;
    std::vector<Node> b;
    int build(int* start,int* end){
        int idx=b.size();
        b.emplace_back();
        if(end-start==1)b[idx].id=*start;
        else {
            V low=t[*start].p[0],high=low;
            for(int* i=start;i!=end;++i)for(auto& p:t[*i].p){
                low=low.cwiseMin(p);high=high.cwiseMax(p);
            }
            Eigen::Index k;
            (high-low).maxCoeff(&k);
            auto axis=[&](int i){return t[i].p[0][k]+t[i].p[1][k]+t[i].p[2][k];};
            int* mid=start+(end-start)/2;
            std::nth_element(start,mid,end,[&](int i,int j){return axis(i)<axis(j);});
            int l=build(start,mid),r=build(mid,end);
            b[idx].left=l;b[idx].right=r;
        }
        return idx;
    }
    void refit(){
        for(int i=int(b.size())-1;i>=0;--i){
            Node& a=b[i];
            V lo,hi;
            if(a.id>=0){
                auto& p=t[a.id].p;
                lo=p[0].cwiseMin(p[1]).cwiseMin(p[2]);hi=p[0].cwiseMax(p[1]).cwiseMax(p[2]);
            } else {
                auto& l=b[a.left];auto& r=b[a.right];
                lo=(l.center-l.radius).cwiseMin(r.center-r.radius);
                hi=(l.center+l.radius).cwiseMax(r.center+r.radius);
            }
            a.center=(lo+hi)*.5;
            a.radius=(hi-lo)*.5;
        }
    }
    void init(){
        std::vector<int> ids(t.size());
        std::iota(ids.begin(),ids.end(),0);
        b.reserve(t.size()*2);build(ids.data(),ids.data()+ids.size());refit();
    }
};
struct Pair{
    const Tree& a;
    const Tree& b;
    Tr T;
    M absR;
    int face=-1;
    bool visit(int i,int j){
        const Node& x=a.b[i];const Node& y=b.b[j];
        V d=T*y.center-x.center;
        if((d.cwiseAbs()-x.radius-absR*y.radius).maxCoeff()>1e-10||
           ((T.linear().transpose()*d).cwiseAbs()-y.radius-absR.transpose()*x.radius).maxCoeff()>1e-10)
            return false;
        if(x.id>=0&&y.id>=0){
            if(!hit(a.t[x.id],b.t[y.id](T)))return false;
            face=y.id;return true;
        }
        if(y.id>=0||(x.id<0&&x.radius.squaredNorm()>y.radius.squaredNorm()))
            return visit(x.left,j)||visit(x.right,j);
        return visit(i,y.left)||visit(i,y.right);
    }
};
extern "C" Tree* make(int n,const double* v){
    Tree* a=new Tree;
    a->t.resize(n);
    for(auto& tri:a->t)for(auto& p:tri.p){
        p=Eigen::Map<const V>(v);v+=3;
    }
    a->init();
    return a;
}
extern "C" void dispose(Tree* a){delete a;}
// Pair indices refer to the moving links, then fixed groups, then the shell.
// Return the first intersecting face on the second mesh of each pair, or -1.
extern "C" void audit(int nt,int nlinks,int nfixed,int np,int nv,int nf,
              Tree** trees,const double* poses,const int* pairs,
              const float* q,const int* f,int* out){
    #pragma omp parallel num_threads(8)
    {
        Tree shell;
        std::vector<Tr> world(nlinks+nfixed+1,Tr::Identity());
        shell.t.resize(nf);
        #pragma omp for schedule(static)
        for(int t=0;t<nt;t++){
            const float* v=q+3*nv*t;
            for(int i=0;i<nf;i++)for(int j=0;j<3;j++)
                shell.t[i].p[j]=Eigen::Map<const Eigen::Vector3f>(v+3*f[3*i+j]).cast<double>();
            if(shell.b.empty()||t%100==0){
                shell.b.clear();shell.init();
            } else shell.refit();
            for(int k=0;k<nlinks;k++)
                world[k].matrix()=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(
                        poses+16*(t*nlinks+k));
            for(int k=0;k<np;k++){
                int i=pairs[2*k],j=pairs[2*k+1];
                Tr T=world[i].inverse()*world[j];
                Pair pair{*trees[i],j==nlinks+nfixed?shell:*trees[j],T,T.linear().cwiseAbs()};
                pair.visit(0,0);
                out[t*np+k]=pair.face;
            }
        }
    }
}
