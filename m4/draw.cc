// Headless two-sided rasterizer. Local fabric coordinates follow material vertices.
#include <algorithm>
#include <cmath>
#include <cstdint>
using std::max;
using std::min;
struct V {
    float x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(float s) const {return {x*s,y*s,z*s};}
    V cross(V b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    float dot(V v) const {return x*v.x+y*v.y+z*v.z;}
    V unit() const {return (*this)*(1.f/std::sqrt(dot(*this)+1e-20f));}
    V map(const float *m) const {return {m[0]*x+m[1]*y+m[2]*z+m[3],
        m[4]*x+m[5]*y+m[6]*z+m[7],m[8]*x+m[9]*y+m[10]*z+m[11]};}
};
struct Vertex {V p,n;float u,v;V rgb;float mode;};
struct Pixel {float z;V beauty;float sx,sy,sz;};
static const V light=V{-.42,.28,1}.unit();
static inline float sq(float v){return v*v;}
static inline float frac(float x) {return x-floorf(x);}
static inline V surface(const Vertex& a,float u,float v) {
    int type=int(a.mode);
    if(type==1) {
        bool i=frac((u+.22f)*.5f)<.5f,j=frac((v+.5f)*.5f)<.5f;
        float thread=3.5f*sinf(148.f*(u-v))+2.2f*cosf(98.f*(u+v));
        float shade=(i&&j?114.f:(i||j?178.f:241.f))+thread;
        return V{shade,shade+1.f,shade+(i||j?3.f:-3.f)};
    }
    if(type==2) {
        float d=min(min(u,1.8f-u),min(v,.9f-v));
        V col=a.rgb;
        if(d<.009f) col=V{186,102,18};
        else if(d<.014f || (d>.031f&&d<.036f)) col=V{255,239,183};
        else if(d>.018f && d<.026f) col=V{231,140,26};
        float line=2.f*sinf(1514*u)+1.5f*cosf(1480*v);
        return col+V{line,line,line};
    }
    return a.rgb;
}
extern "C" void raster(int w,int h,int count,const Vertex* pts,const int *f,const float* cam,
                       const float* sun,Pixel* pixels,float* shadow,int shadowpass) {
    V eye=V{cam[8],cam[9],cam[10]}.unit(), half=(eye+light).unit();
    for(int i=0;i<count;i++){
        const auto &a=pts[f[3*i]], &b=pts[f[3*i+1]], &c=pts[f[3*i+2]];
        V p=a.p.map(cam),q=b.p.map(cam),r=c.p.map(cam);
        int l=max(0,(int)std::ceil(min({p.x,q.x,r.x}))), k=min(w-1,(int)std::floor(max({p.x,q.x,r.x})));
        int t=max(0,(int)std::ceil(min({p.y,q.y,r.y}))), m=min(h-1,(int)std::floor(max({p.y,q.y,r.y})));
        if(l>k||t>m)continue;
        V u=q-p,v=r-p;
        float det=u.x*v.y-u.y*v.x;
        if(std::abs(det)<1e-9f)continue;
        float inv=1.f/det;
        V flat=(b.p-a.p).cross(c.p-a.p).unit();
        for(int y=t;y<=m;y++)for(int x=l;x<=k;x++){
            float j=((x-p.x)*v.y-(y-p.y)*v.x)*inv,s=((y-p.y)*u.x-(x-p.x)*u.y)*inv;
            if(j<-.000002f||s<-.000002f||j+s>1.000002f)continue;
            float z=p.z+j*u.z+s*v.z;
            int id=y*w+x;
            if(shadowpass){shadow[id]=max(z,shadow[id]);continue;}
            auto& bfr=pixels[id];
            if(z<=bfr.z)continue;
            float i0=1.f-j-s;
            V world=a.p*i0+b.p*j+c.p*s;
            V n=a.n*i0+b.n*j+c.n*s;
            n=n.dot(n)>.06f?n.unit():flat;
            if(n.dot(eye)<0)n=n*(-1);
            V base=surface(a,i0*a.u+j*b.u+s*c.u,i0*a.v+j*b.v+s*c.v);
            float rim=1-n.dot(eye);
            float spec=(a.mode==0?20.f:7.f)*powf(max(0.f,n.dot(half)),26)+rim*rim*10;
            float sh=.55f+.09f*n.z+.405f*max(0.f,n.dot(light))+.075f*max(0.f,n.dot(eye));
            V color=base*sh+V{spec,spec,spec};
            V shadowPt=world.map(sun);
            bfr={z,color,shadowPt.x,shadowPt.y,shadowPt.z};
        }
    }
}

extern "C" void finish(int w,int h,int sw,float scale, const Pixel* pix,const float* shadow,unsigned char *rgb) {
    int ix[24],iy[24],sx[24],sy[24];float wt[24];
    for(int i=0;i<24;i++){
        float d=(.006f+.011f*(i/6)),a=i*2.4f;
        ix[i]=roundf(cosf(a)*d*scale);iy[i]=roundf(sinf(a)*d*scale);
        wt[i]=1.f/(d*.9f);
        sx[i]=roundf(2.7*cosf(a)*sqrtf(i));sy[i]=roundf(2.7*sinf(a)*sqrtf(i));
    }
    #pragma omp parallel for num_threads(8) schedule(dynamic,16)
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int id=y*w+x;
        Pixel p=pix[id];
        if(p.z<-99) continue;
        float ao=0,shade=0;
        int u=roundf(p.sx),v=roundf(p.sy);
        bool shadowed=(u>14&&v>14&&u<sw-14&&v<sw-14);
        for(int i=0;i<24;i++){
            int l=x+ix[i],r=y+iy[i];
            if(l>=0&&l<w&&r>=0&&r<h){
                float dz=pix[r*w+l].z-p.z;
                if(dz>.0003f && dz<.13f)ao+=min(1.f,dz*wt[i])*(1-dz/.13f);
            }
            if(shadowed){
                float z=shadow[(v+sy[i])*sw+u+sx[i]]-p.sz;
                if(z>.003f+.00095f*(abs(sx[i])+abs(sy[i])))shade+=1;
            }
        }
        float fac=1-.33f*shade/24-.48f*ao/24;
        V col=p.beauty*fac;
        rgb[id*3]=std::clamp(col.x,0.f,255.f);
        rgb[id*3+1]=std::clamp(col.y,0.f,255.f);
        rgb[id*3+2]=std::clamp(col.z,0.f,255.f);
    }
}
