// Check a candidate in the same units and with the same non-incident triangle
// test as M9. This operates on the perception side, before condition9.
#include "../m9/separate9.cc"
namespace {
inline V rounded(V x){return {(float)x.x,(float)x.y,(float)x.z};}
inline V normal(V* p,Tri t){
    return (p[t.i[1]]-p[t.i[0]]).cross(p[t.i[2]]-p[t.i[0]]);
}
}
extern "C" int protect93(int n,int nf,Tri *f,V *rest,V *q0,V *candidate,int *trace,double *scale){
    std::vector<int> order(nf),bad(n);
    std::vector<Box> box(nf),original(nf);
    std::iota(order.begin(),order.end(),0);
    std::vector<V> step(n);
    for(int i=0;i<n;i++){
        step[i]=candidate[i]-q0[i];
        scale[i]=1.;
    }
    for(int i=0;i<nf;i++){
        auto j=f[i].i;
        original[i].set(q0[j[0]],q0[j[1]],q0[j[2]]);
    }
    for(int pass=0;pass<10;pass++){
        std::fill(bad.begin(),bad.end(),0);
        for(int i=0;i<n;i++)candidate[i]=rounded(q0[i]+step[i]*scale[i]);
        int flip=0,strain=0,hit=0;
        for(int i=0;i<nf;i++){
            const int *m=f[i].i;
            box[i].set(candidate[m[0]],candidate[m[1]],candidate[m[2]]);
            V before=normal(q0,f[i]),after=normal(candidate,f[i]);
            if(before.dot(after)<.05*before.sq()){
                for(int j:f[i].i)bad[j]=1;
                flip++;
            }
            for(int k=0;k<3;k++){
                int a=m[k],b=m[(k+1)%3];
                double l=(candidate[a]-candidate[b]).len();
                double old=(q0[a]-q0[b]).len(),len=(rest[a]-rest[b]).len();
                if(l>max(1.35*len,old)+1.e-7 || l<min(.65*len,old)-1.e-7){
                    bad[a]=bad[b]=1;strain++;
                }
            }
        }
        std::sort(order.begin(),order.end(),[&](int i,int j){
            return box[i].lo.x==box[j].lo.x ? i<j : box[i].lo.x<box[j].lo.x;
        });
        for(int a=0;a<nf;a++){
            int i=order[a];
            for(int b=a+1;b<nf;b++){
                int j=order[b];
                if(box[j].lo.x>box[i].hi.x)break;
                if(!box[i].overlaps(box[j],0.))continue;
                if(!separate(f[i],f[j],candidate,nullptr,0.))continue;
                if(original[i].overlaps(original[j],0.) && separate(f[i],f[j],q0,nullptr,0.))continue;
                for(int k:f[i].i)bad[k]=1;
                for(int k:f[j].i)bad[k]=1;
                hit++;
            }
        }
        trace[3*pass]=flip;trace[3*pass+1]=strain;trace[3*pass+2]=hit;
        if(!flip&&!strain&&!hit)return pass;
        for(int i=0;i<n;i++)if(bad[i])scale[i]*=pass>=4?0.:.42;
    }
    // Do not present a global update as safe if a new pair did not resolve.
    std::copy(q0,q0+n,candidate);
    std::fill(scale,scale+n,0.);
    return -1;
}
