// Exact continuous material-to-optical-centre rays. Reuse M7's two-sided
// triangle predicate, accelerating rigid geometry in its local coordinates.
#include "../m7/visible7.cc"
#include <memory>
#include <cstdint>
#include <limits>

namespace {
using Tables=std::vector<std::unique_ptr<Tree>>;
inline P apply(const double* m,P p,double w) {
    P q;
    for(int j=0;j<3;j++){
        const double* a=m+j*4;
        q.v[j]=a[0]*p.v[0]+a[1]*p.v[1]+a[2]*p.v[2]+w*a[3];
    }
    return q;
}
}
extern "C" void* init8(){ return new Tables; }
extern "C" void push8(void* h,const P* v,const int* f,int nf) {
    static_cast<Tables*>(h)->emplace_back(new Tree(v,f,nf));
}
extern "C" void drop8(void* h){delete static_cast<Tables*>(h);}

// tags: 0 in view, 1 cloth, 2 robot, 3 static scene, 4 outside, 5 numerical boundary
extern "C" void trace8(void* h,const P* q,const int* faces,int nf,int nv,int nt,
        const double* K,const double* ext,const int* size,const double* local,
        double near,int jobs,uint8_t* tags,float* separation) {
    const Tables& world=*static_cast<Tables*>(h);
    const int links=world.size()-1;
    #pragma omp parallel for schedule(dynamic,4) num_threads(jobs)
    for(int t=0;t<nt;t++){
        const P* cloth=q+nv*t;
        Tree cloth_tree(cloth,faces,nf);
        for(int eye=0;eye<2;eye++){
            const int row=2*t+eye;
            const double* T=ext+row*16; // T_bed_optical
            const double* k=K+9*eye;
            P o={{T[3],T[7],T[11]}};
            const double* inv=local+t*16*links;
            std::vector<P> orig(links);
            for(int j=0;j<links;j++) orig[j]=apply(inv+j*16,o,1);
            for(int a=0;a<nv;a++) {
                int id=nv*row+a;
                P ray=cloth[a]-o;
                const double* d=ray.v;
                double z=d[0]*T[2]+d[1]*T[6]+d[2]*T[10];
                double u=k[0]*(d[0]*T[0]+d[1]*T[4]+d[2]*T[8])/z+k[2];
                double v=k[4]*(d[0]*T[1]+d[1]*T[5]+d[2]*T[9])/z+k[5];
                if(z<=near||u<-.5||u>=size[eye*2]-.5||v<-.5||v>=size[eye*2+1]-.5) {
                    tags[id]=4; separation[id]=NAN;continue;
                }
                for(double& b:ray.v)b/=z;
                double best=z+2.e-5;
                int hit=-1;
                cloth_tree.query(0,o,ray,near,best,hit);
                int tag=hit<0?5:(std::abs(z-best)<=2.e-5?0:1);
                hit=-1;
                world[0]->query(0,o,ray,near,best,hit);
                if(hit>=0)tag=3;
                for(int j=0;j<links;j++) {
                    hit=-1;
                    world[j+1]->query(0,orig[j],apply(inv+16*j,ray,0),near,best,hit);
                    if(hit>=0)tag=2;
                }
                tags[id]=tag;
                separation[id]=tag==5?NAN:static_cast<float>(z-best);
            }
        }
    }
}
