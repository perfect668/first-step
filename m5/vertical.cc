// Same barycentric test and tolerance as M4 assess.roof, but keep the
// lowest covering layer and visit only samples in each triangle's XY bounds.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
extern "C" void clearances(int nt, int nv, int nf, int nr, int nx, int ny,
                          double x0,double y0,double h,const float* q,
                          const int* f,const int* ids,const double* rays,
                          int* counts,double* gaps) {
    #pragma omp parallel num_threads(8)
    {
        std::vector<double> d(nr);
        #pragma omp for schedule(dynamic,8)
        for(int t=0;t<nt;++t){
            std::fill(d.begin(),d.end(),std::numeric_limits<double>::infinity());
            const float* p=q+3*nv*t;
            for(int i=0;i<nf;++i){
                const float* a=p+3*f[3*i];
                const float* b=p+3*f[3*i+1];
                const float* c=p+3*f[3*i+2];
                double x=a[0],y=a[1],z=a[2],ux=b[0]-x,uy=b[1]-y,vx=c[0]-x,vy=c[1]-y;
                double det=ux*vy-uy*vx;
                if(std::abs(det)<1.e-13)continue;
                int l=std::max(0,(int)std::floor((std::min({a[0],b[0],c[0]})-x0)/h));
                int r=std::min(nx-1,(int)std::ceil((std::max({a[0],b[0],c[0]})-x0)/h));
                int o=std::max(0,(int)std::floor((std::min({a[1],b[1],c[1]})-y0)/h));
                int e=std::min(ny-1,(int)std::ceil((std::max({a[1],b[1],c[1]})-y0)/h));
                if(l>r||o>e)continue;
                for(int j=o;j<=e;++j)for(int k=l;k<=r;++k){
                    int id=ids[j*nx+k];
                    if(id<0)continue;
                    double dx=rays[id*3]-x,dy=rays[id*3+1]-y;
                    double s=(dx*vy-dy*vx)/det,u=(dy*ux-dx*uy)/det;
                    if(s>=-1.e-9&&u>=-1.e-9&&s+u<=1+1.e-9){
                        double gap=z+s*(b[2]-z)+u*(c[2]-z)-rays[id*3+2];
                        if(gap>=0)d[id]=std::min(d[id],gap);
                    }
                }
            }
            counts[t]=std::count_if(d.begin(),d.end(),[](double v){return std::isfinite(v);});
            if(gaps)std::copy(d.begin(),d.end(),gaps+nr*t);
        }
    }
}
