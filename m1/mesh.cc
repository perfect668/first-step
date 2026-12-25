// CPU orthographic rasterizer. Vertices are projected from recorded geometry only.
#include <algorithm>
#include <cmath>

struct Vec {
    float x, y, z;
    Vec operator-(const Vec& b) const {return {x-b.x, y-b.y, z-b.z};}
    Vec cross(Vec b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    Vec map(const float *m) const {
        return {m[0]*x+m[1]*y+m[2]*z+m[3], m[4]*x+m[5]*y+m[6]*z+m[7],
                m[8]*x+m[9]*y+m[10]*z+m[11]};
    }
};

extern "C" void draw(int w, int h, int n, unsigned char *pixels, float *depth,
                     const Vec *mesh, const float *view, const float *colors, int per_face) {
    for (int i=0;i<n;++i) {
        Vec a=mesh[3*i].map(view), b=mesh[3*i+1].map(view), c=mesh[3*i+2].map(view);
        float xmin=std::min({a.x,b.x,c.x}), xmax=std::max({a.x,b.x,c.x});
        float ymin=std::min({a.y,b.y,c.y}), ymax=std::max({a.y,b.y,c.y});
        if (xmin>=w || xmax<0 || ymin>=h || ymax<0) continue;
        Vec u=b-a, v=c-a, p=u.cross(v);
        if (std::abs(p.z)<1.e-7f) continue;
        float inv=1.f/p.z;
        float l=std::copysign(1.f,p.z)/std::sqrt(p.x*p.x+p.y*p.y+p.z*p.z);
        float d=l*(-.35f*p.x-.67f*p.y+.65f*p.z);
        float shade=.54f+.44f*std::max(0.f,d)+.08f*std::abs(l*p.z);
        float spec=22.f*std::pow(std::max(0.f,l*(-.19f*p.x-.37f*p.y+.909f*p.z)),20.f);
        const float *color=colors+(per_face?3*i:0);
        int x0=std::max(0,(int)std::ceil(xmin)),x1=std::min(w-1,(int)xmax);
        int y0=std::max(0,(int)std::ceil(ymin)),y1=std::min(h-1,(int)ymax);
        for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
            float t=((x-a.x)*v.y-(y-a.y)*v.x)*inv, s=((y-a.y)*u.x-(x-a.x)*u.y)*inv;
            if(t<-.000001f || s<-.000001f || t+s>1.000001f) continue;
            float z=a.z+u.z*t+v.z*s;
            int k=y*w+x;
            if(z<=depth[k]) continue;
            depth[k]=z;
            for(int j=0;j<3;++j) pixels[3*k+j]=(unsigned char)std::min(255.f,color[j]*shade+spec);
        }
    }
}
