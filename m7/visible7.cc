// Independent double-precision ray / triangle visibility checks.
// The rays are not normalized. A distance of 1 advances optical Z by 1 m.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
struct P {
    double v[3];
    P operator-(P b) const { return {v[0]-b.v[0],v[1]-b.v[1],v[2]-b.v[2]}; }
    P cross(P b) const {
        return {v[1]*b.v[2]-v[2]*b.v[1],v[2]*b.v[0]-v[0]*b.v[2],v[0]*b.v[1]-v[1]*b.v[0]};
    }
    double dot(P b) const { return v[0]*b.v[0]+v[1]*b.v[1]+v[2]*b.v[2]; }
};
struct Box {
    double lo[3]={1e9,1e9,1e9},hi[3]={-1e9,-1e9,-1e9};
    void grow(P a){
        for(int k=0;k<3;k++){
            lo[k]=std::min(lo[k],a.v[k]);
            hi[k]=std::max(hi[k],a.v[k]);
        }
    }
    bool test(P o,P d,double a,double b) const {
        for(int k=0;k<3;k++){
            double x=lo[k]-o.v[k]-1.e-9,y=hi[k]-o.v[k]+1.e-9;
            if(std::abs(d.v[k])<1.e-15){
                if(x>0||y<0)return false;
            } else {
                x/=d.v[k]; y/=d.v[k];
                a=std::max(a,std::min(x,y)); b=std::min(b,std::max(x,y));
                if(a>b)return false;
            }
        }
        return true;
    }
};
struct Node {
    Box box;
    int begin=0,end=0,left=-1,right=-1;
};
struct Tree {
    const P *v;
    const int *faces;
    std::vector<Node> nodes;
    std::vector<int> order;
    std::vector<P> centroids;
    int build(int a,int b){
        int id=int(nodes.size());
        nodes.emplace_back();
        Node n;
        n.begin=a;n.end=b;
        for(int i=a;i<b;i++)for(int j=0;j<3;j++)
            n.box.grow(v[faces[3*order[i]+j]]);
        if(b-a>8){
            int axis=0;
            for(int k=1;k<3;k++)
                if(n.box.hi[k]-n.box.lo[k]>n.box.hi[axis]-n.box.lo[axis])axis=k;
            int mid=(a+b)/2;
            std::nth_element(order.begin()+a,order.begin()+mid,order.begin()+b,[&](int x,int y){
                return centroids[x].v[axis]<centroids[y].v[axis];
            });
            n.left=build(a,mid);n.right=build(mid,b);
        }
        nodes[id]=n;
        return id;
    }
    void query(int id,P o,P d,double near,double& best,int& hit) const {
        const auto &n=nodes[id];
        if(!n.box.test(o,d,near,best))return;
        if(n.left>=0){
            query(n.left,o,d,near,best,hit);
            query(n.right,o,d,near,best,hit);
            return;
        }
        for(int i=n.begin;i<n.end;i++){
            int j=order[i];
            P a=v[faces[3*j]],e=v[faces[3*j+1]]-a,f=v[faces[3*j+2]]-a;
            P p=d.cross(f),s=o-a;
            double det=e.dot(p);
            if(std::abs(det)<1.e-15)continue;
            double x=s.dot(p)/det;
            if(x< -1e-8||x>1+1e-8)continue;
            P q=s.cross(e);
            double y=d.dot(q)/det;
            if(y< -1e-8||x+y>1+1e-8)continue;
            double t=f.dot(q)/det;
            if(t>=near && t<best){best=t;hit=j;}
        }
    }
    Tree(const P* points,const int* f,int count):v(points),faces(f),order(count),centroids(count){
        std::iota(order.begin(),order.end(),0);
        for(int i=0;i<count;i++)for(int k=0;k<3;k++)
            centroids[i].v[k]=v[f[3*i]].v[k]+v[f[3*i+1]].v[k]+v[f[3*i+2]].v[k];
        build(0,count);
    }
};
}

extern "C" void cast_visible(const P* v,const int* f,int n,const P* origins,
                            const P* dirs,int rays,double near,double* z,int* ids){
    Tree acc(v,f,n);
    for(int i=0;i<rays;i++)acc.query(0,origins[i],dirs[i],near,z[i],ids[i]);
}
