// Intersect every moving shell triangle with a convex support offset by d along its face normals.
// The minimum d is a signed clearance in plane space. Negative d gives actual interior depth.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
struct Point {
    double x[3];
    double eval(const double* p) const {return p[0]*x[0]+p[1]*x[1]+p[2]*x[2]+p[3];}
};
struct Clip {
    std::vector<Point> a,b;
    std::vector<const double*> facets;
    bool test(const Point* tri,double d) {
        a.assign(tri,tri+3);
        for (const auto* eq:facets) {
            b.clear();
            auto x=a.back();
            double prev=x.eval(eq)-d;
            for (auto y:a) {
                double next=y.eval(eq)-d;
                if ((prev<0)!=(next<0)) {
                    double u=prev/(prev-next);
                    Point z;
                    for(int k=0;k<3;k++) z.x[k]=x.x[k]+u*(y.x[k]-x.x[k]);
                    b.push_back(z);
                }
                if (next<0) b.push_back(y);
                prev=next;x=y;
            }
            if (b.empty()) return false;
            a.swap(b);
        }
        return true;
    }
};
extern "C" void depth(int frames,int n,int nf,int planes,const float* q,const int* faces,
                      const double* eq,const double* bounds,double* out) {
    #pragma omp parallel for schedule(dynamic,8) num_threads(8)
    for(int t=0;t<frames;t++){
        const float* p=q+t*n*3;
        Clip clip;
        double best=0.0032;
        int id=-1,count=0,thick=0;
        for(int f=0;f<nf;f++){
            Point tri[3];
            bool ok=true;
            for(int j=0;j<3;j++){
                double x=p[faces[3*f]*3+j];
                double y=p[faces[3*f+1]*3+j];
                double z=p[faces[3*f+2]*3+j];
                if (std::max({x,y,z})<bounds[j]-.0033 || std::min({x,y,z})>bounds[j+3]+.0033) {ok=false;break;}
                tri[0].x[j]=x;tri[1].x[j]=y;tri[2].x[j]=z;
            }
            if(!ok)continue;
            clip.facets.clear();
            double lo=-1,hi=std::max(.002,best);
            for(int i=0;i<planes;i++){
                const double* e=eq+4*i;
                double a=tri[0].eval(e),b=tri[1].eval(e),c=tri[2].eval(e);
                lo=std::max(lo,std::min({a,b,c}));
                if(lo>=hi){ok=false;break;}
                if(std::max({a,b,c})>-.12) clip.facets.push_back(e);
            }
            if(!ok||!clip.test(tri,hi))continue;
            // Reinsert planes far from the surface if a deep intersection is possible.
            if(lo<-.12) {
                clip.facets.clear();
                for(int i=0;i<planes;i++)clip.facets.push_back(eq+4*i);
            }
            if(lo<.002 && clip.test(tri,.002))thick++;
            if(lo<0 && clip.test(tri,0))count++;
            if(lo>=best||!clip.test(tri,best))continue;
            hi=best;
            while(hi-lo>1.e-7){
                double mid=(lo+hi)*.5;
                if(clip.test(tri,mid))hi=mid;else lo=mid;
            }
            best=hi;id=f;
        }
        out[t*4]=best*1000;out[t*4+1]=id;out[t*4+2]=count;out[t*4+3]=thick;
    }
}
