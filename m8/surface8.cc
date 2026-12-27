// Orthographic audit renderer. Triangles use the original material indices.
// A z-buffer resolves layers. Only the blanket is present in the side view.
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include <cstdint>
struct V3 {
    double x,y,z;
    V3 operator+(V3 b)const{return{x+b.x,y+b.y,z+b.z};}
    V3 operator-(V3 b)const{return{x-b.x,y-b.y,z-b.z};}
    V3 operator*(double c)const{return{x*c,y*c,z*c};}
    V3 cross(V3 b)const{return{y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double dot(V3 b)const{return x*b.x+y*b.y+z*b.z;}
    V3 unit()const{return *this*(1/std::sqrt(1.e-20+dot(*this)));}
};
inline double edge(double v){return std::abs(v-std::round(v));}
inline double sat(double x){return std::clamp(x,0.,1.);}
inline unsigned char tone(double v){return static_cast<uint8_t>(std::clamp(v+.5,0.,255.));}

extern "C" void render8(const V3* q,const int* tri,int nf,const V3* screen,
    V3* rgba,const V3* dirs,int w,int h,double scale,double width,int mode,double* depth) {
    constexpr int NV=1891;
    V3 n[NV]={};
    const V3 eye=dirs[2], light=V3{-.42,.34,1}.unit();
    std::vector<V3> flat(nf);
    std::vector<double> shade(NV);
    for(int i=0;i<nf;i++){
        const auto* f=tri+3*i;
        V3 a=q[f[0]],b=q[f[1]],c=q[f[2]];
        auto normal=(b-a).cross(c-a);
        for(int k=0;k<3;k++)n[f[k]]=n[f[k]]+normal;
        flat[i]=normal.unit();
    }
    for(int i=0;i<NV;i++){
        V3 normal=n[i].unit();
        shade[i]=.50+.37*std::abs(normal.dot(light))+.13*std::abs(normal.dot(eye));
    }
    V3 base=(mode==0?V3{47,170,151}:V3{102,131,228});
    V3 chalk=mode==0?V3{215,255,238}:V3{233,240,255};
    for(int i=0;i<nf;i++){
        const int* f=tri+3*i;
        V3 a=screen[f[0]],b=screen[f[1]],c=screen[f[2]];
        int x0=std::max(int(std::floor(std::min({a.x,b.x,c.x}))),0);
        int x1=std::min(int(std::ceil(std::max({a.x,b.x,c.x}))),w-1);
        int y0=std::max(int(std::floor(std::min({a.y,b.y,c.y}))),0);
        int y1=std::min(int(std::ceil(std::max({a.y,b.y,c.y}))),h-1);
        V3 ab=b-a,ac=c-a;
        double det=ab.x*ac.y-ab.y*ac.x;
        if(std::abs(det)<1.e-8)continue;
        double two=std::abs(flat[i].dot(eye));
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            double r=((x-a.x)*ac.y-(y-a.y)*ac.x)/det;
            double s=(ab.x*(y-a.y)-ab.y*(x-a.x))/det;
            double t=1.-r-s;
            if(std::min({r,s,t})< -1.e-7)continue;
            int pos=y*w+x;
            double z=a.z+ab.z*r+ac.z*s;
            if(z<depth[pos])continue;
            depth[pos]=z;
            double g=shade[f[0]]*t+shade[f[1]]*r+shade[f[2]]*s;
            g=g*(.89+.11*std::abs(flat[i].dot(light)));
            double u=(f[0]/31)*t+(f[1]/31)*r+(f[2]/31)*s;
            double v=(f[0]%31)*t+(f[1]%31)*r+(f[2]%31)*s;
            double d=std::min(edge(u),edge(v))*scale*.03;
            double boundary=std::min({u,v,60.-u,30.-v})*scale*.03;
            double line=sat(1.-std::abs(d)/(width*.82))*(.38+.29*two);
            V3 col=base*g+V3{1,1,1}*(23*sat((g-.7)*3));
            col=col*(1-line)+chalk*line;
            if(boundary<width)col=col*(.46+.30*boundary/width);
            rgba[pos]=col;
        }
    }
}
