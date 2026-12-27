// Deterministic projections of estimated geometry only. Coordinates in metres.
// No dynamics, image history, true positions, velocities or collision cache.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>
#include <limits>
using std::min;
using std::max;
struct V {
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double s)const{return {x*s,y*s,z*s};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    double sq()const{return dot(*this);}
    double len()const{return std::sqrt(sq());}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
static_assert(sizeof(V)==3*sizeof(double));
struct Plane { V n; double d; double dist(V x)const{return n.dot(x)+d;} };
struct Tri {int i[3];};
struct Box {
    V lo,hi;
    void set(V a,V b,V c) {
        lo={min({a.x,b.x,c.x}),min({a.y,b.y,c.y}),min({a.z,b.z,c.z})};
        hi={max({a.x,b.x,c.x}),max({a.y,b.y,c.y}),max({a.z,b.z,c.z})};
    }
    bool overlaps(Box b,double t)const{
        return lo.x<=b.hi.x+t && hi.x>=b.lo.x-t &&
               lo.y<=b.hi.y+t && hi.y>=b.lo.y-t &&
               lo.z<=b.hi.z+t && hi.z>=b.lo.z-t;
    }
};
// Separate a triangle from a convex support at the plane that requires
// the least sum of squared displacements of its three vertices.
static int supports(int nf,const Tri *tri,V* p,const int *locked,
        int parts,const Box *box,const int *start,const Plane *eq,double margin){
    int count=0;
    for(int j=0;j<nf;j++){
        const int *idx=tri[j].i;
        V a=p[idx[0]],b=p[idx[1]],c=p[idx[2]];
        Box shape;shape.set(a,b,c);
        for(int k=0;k<parts;k++){
            if(!shape.overlaps(box[k],margin))continue;
            double loss=1e30;
            int best=-1;
            for(int l=start[k];l<start[k+1];l++){
                const Plane f=eq[l];
                double x=max(0.,margin-f.dist(a)),y=max(0.,margin-f.dist(b)),z=max(0.,margin-f.dist(c));
                double cost=x*x+y*y+z*z;
                if(cost<1.e-16){best=-1;break;}
                if(cost<loss){loss=cost;best=l;}
            }
            if(best<0)continue;
            Plane h=eq[best];
            for(int i:tri[j].i){
                double d=margin-h.dist(p[i]);
                if(d>1e-8&&!locked[i]){p[i]=p[i]+h.n*d;count++;}
            }
            a=p[idx[0]];b=p[idx[1]];c=p[idx[2]];
            shape.set(a,b,c);
        }
    }
    return count;
}
// SAT between two non-incident elements. A positive gap on any tested
// axis proves separation. For a violation split the smallest correction
// across the two sets of unlocked vertices.
static int separate(const Tri &fi,const Tri &fj,V *p,const int *locked,double margin){
    for(int i:fi.i)for(int j:fj.i)if(i==j)return 0;
    V a[3],b[3],e[3],f[3];
    for(int i=0;i<3;i++){a[i]=p[fi.i[i]];b[i]=p[fj.i[i]];}
    for(int i=0;i<3;i++){e[i]=a[(i+1)%3]-a[i];f[i]=b[(i+1)%3]-b[i];}
    V na=e[0].cross(e[1]),nb=f[0].cross(f[1]),axis={};
    double high=-1.e9,xmax=0,ymin=0;
    auto test=[&](V n){
        if(n.sq()<1.e-26)return false;
        n=n*(1./n.len());
        double ax=n.dot(a[0]),aa=ax,by=n.dot(b[0]),bb=by;
        for(int j=1;j<3;j++){
            double x=n.dot(a[j]),y=n.dot(b[j]);
            ax=max(ax,x);aa=min(aa,x);by=min(by,y);bb=max(bb,y);
        }
        if(by-ax>=margin-1e-7||aa-bb>=margin-1e-7)return true;
        if(by-ax>high){high=by-ax;axis=n;xmax=ax;ymin=by;}
        if(aa-bb>high){high=aa-bb;axis=n*(-1);xmax=-aa;ymin=-bb;}
        return false;
    };
    if(test(na)||test(nb))return 0;
    for(V s:e)for(V t:f)if(test(s.cross(t)))return 0;
    for(int i=0;i<3;i++){
        if(test(na.cross(e[i]))||test(nb.cross(f[i])))return 0;
        for(int j=0;j<3;j++){
            V d=b[j]-a[i];
            if(test(d)||test(d*e[i].sq()-e[i]*d.dot(e[i]))||test(d*f[j].sq()-f[j]*d.dot(f[j])))return 0;
        }
    }
    if(high < -.05)return 0;
    if(margin<=0)return 1;
    double mid=(xmax+ymin)*.5;
    for(int i:fi.i)if(locked[i])mid=max(mid,p[i].dot(axis)+margin*.5);
    for(int i:fj.i)if(locked[i])mid=min(mid,p[i].dot(axis)-margin*.5);
    for(int i:fi.i)if(!locked[i])p[i]=p[i]-axis*max(0.,p[i].dot(axis)-mid+margin*.5);
    for(int j:fj.i)if(!locked[j])p[j]=p[j]+axis*max(0.,mid+margin*.5-p[j].dot(axis));
    return 1;
}
static int cloth(int nf,const Tri *t,V *p,const int *locked,double margin){
    std::vector<Box> b(nf);
    std::vector<int> order(nf);std::iota(order.begin(),order.end(),0);
    for(int i=0;i<nf;i++) b[i].set(p[t[i].i[0]],p[t[i].i[1]],p[t[i].i[2]]);
    std::sort(order.begin(),order.end(),[&](int i,int j){
        return b[i].lo.x==b[j].lo.x?i<j:b[i].lo.x<b[j].lo.x;
    });
    int n=0;
    for(int u=0;u<nf;u++){
        int i=order[u];
        for(int v=u+1;v<nf;v++){
            int j=order[v];
            if(b[j].lo.x>b[i].hi.x+margin)break;
            if(b[i].overlaps(b[j],margin))n+=separate(t[i],t[j],p,locked,margin);
        }
    }
    return n;
}
extern "C" int crossings9(int nf,const Tri *t,V *p,const int *locked){
    return cloth(nf,t,p,locked,0.);
}
extern "C" void fit9(int nf,int edges,int parts,int rounds,
                     const Tri *tri,const int *ij,const double *rest,V* p,const int *locked,
                     const Box *box,const int *start,const Plane *eq,const double *settings,int *trace){
    for(int k=0;k<rounds;k++){
        int touched=0;
        for(int u=0;u<edges;u++){
            int i=ij[2*u],j=ij[2*u+1];
            int count=2-locked[i]-locked[j];
            if(!count)continue;
            V d=p[j]-p[i];
            double x=d.len();
            double change=std::clamp(x,rest[u]*settings[0],rest[u]*settings[1])-x;
            if(std::abs(change)<1.e-6||x<1.e-12)continue;
            d=d*(change/(count*x));
            if(!locked[i])p[i]=p[i]-d;
            if(!locked[j])p[j]=p[j]+d;
            touched++;
        }
        int ext=supports(nf,tri,p,locked,parts,box,start,eq,settings[2]);
        int pair=cloth(nf,tri,p,locked,settings[3]);
        trace[3*k]=touched;trace[3*k+1]=ext;trace[3*k+2]=pair;
        if(touched+ext+pair==0)break;
    }
}
