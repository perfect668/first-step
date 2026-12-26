// Pinhole rasterizer for recorded 24 Hz state. Reuse M4 fabric and lighting.
#include "../m4/draw.cc"
#include <vector>

static inline Vertex between(Vertex a,Vertex b,float t) {
    float s=1.f-t;
    return {a.p*s+b.p*t,a.n*s+b.n*t,a.u*s+b.u*t,a.v*s+b.v*t,a.rgb,a.mode};
}

extern "C" void sensor(int w,int h,int count,const Vertex *pts,const int *f,const float* extr,
                     const float *K,const float* sun,Pixel *pix,int *face,int shell,int depth) {
    const V eye{extr[8],extr[9],extr[10]};
    const float near=K[4];
    if(count==0)return;
    int nv=1+*std::max_element(f,f+3*count);
    struct Projected{V uv;float z;int outside;};
    // Shared vertices are projected once per mesh and lens. Homogeneous
    // 5-plane rejection is conservative, including the near clip plane.
    thread_local std::vector<Projected> cache;
    if(int(cache.size())<nv)cache.resize(nv);
    for(int j=0;j<nv;j++){
        V p=pts[j].p.map(extr);
        float x=K[0]*p.x+K[2]*p.z,y=K[1]*p.y+K[3]*p.z;
        int mask=(p.z<near)|((x<-.001f)<<1)|((x>(w-1)*p.z+.001f)<<2)
              |((y<-.001f)<<3)|((y>(h-1)*p.z+.001f)<<4);
        V uv=p.z>=near?V{p.x*K[0]/p.z+K[2],p.y*K[1]/p.z+K[3],1.f/p.z}:V{};
        cache[j]={uv,p.z,mask};
    }
    for(int i=0;i<count;i++) {
        int ia=f[3*i],ib=f[3*i+1],ic=f[3*i+2];
        const auto &ap=cache[ia],&bp=cache[ib],&cp=cache[ic];
        if(ap.outside & bp.outside & cp.outside)continue;
        const Vertex* poly[5];
        Vertex extra[3];
        V s[5];
        int n=3;
        if((ap.outside|bp.outside|cp.outside)&1){
            n=0;
            for(int a=0;a<3;a++) {
                int j=f[3*i+a],k=f[3*i+(a+1)%3];
                float za=cache[j].z,zb=cache[k].z;
                if(za>=near){poly[n]=pts+j;s[n++]=cache[j].uv;}
                if((za>=near)!=(zb>=near)){
                    extra[a]=between(pts[j],pts[k],(near-za)/(zb-za));
                    poly[n]=extra+a;
                    V p=extra[a].p.map(extr);
                    s[n++]={p.x*K[0]/p.z+K[2],p.y*K[1]/p.z+K[3],1.f/p.z};
                }
            }
        } else {
            poly[0]=pts+ia;poly[1]=pts+ib;poly[2]=pts+ic;
            s[0]=ap.uv;s[1]=bp.uv;s[2]=cp.uv;
        }
        for(int o=2;o<n;o++) {
            V p=s[0],q=s[o-1],r=s[o];
            int l=max(0,int(ceilf(min({p.x,q.x,r.x})))),rr=min(w-1,int(floorf(max({p.x,q.x,r.x}))));
            int t=max(0,int(ceilf(min({p.y,q.y,r.y})))),bt=min(h-1,int(floorf(max({p.y,q.y,r.y}))));
            if(l>rr||t>bt)continue;
            V u=q-p,v=r-p;
            float det=u.x*v.y-u.y*v.x;
            if(fabsf(det)<1.e-9f)continue;
            const auto& a=*poly[0];const auto& b=*poly[o-1];const auto& c=*poly[o];
            V flat=depth?V{0,0,0}:(b.p-a.p).cross(c.p-a.p).unit();
            for(int y=t;y<=bt;y++){
                int first=l,last=rr;
                // A long edge in an oblique CAD view can have a very large
                // axis-aligned box. Intersect a conservative row strip, then
                // run the unchanged barycentric and Z tests at pixel centres.
                if(rr-l>32 && bt-t>1) {
                    V a0[3]={p,q,r};
                    float lo=float(rr),hi=float(l);
                    float eps=.0001f+.00002f*(1.f+fabsf(u.y)+fabsf(v.y));
                    for(int e=0;e<3;e++){
                        V m=a0[e],n=a0[(e+1)%3];
                        if(m.y>n.y)std::swap(m,n);
                        if(m.y>y+eps || n.y<y-eps)continue;
                        float dy=n.y-m.y;
                        if(dy>1e-6f){
                            float inv=(n.x-m.x)/dy;
                            float xa=m.x+max(0.f,y-eps-m.y)*inv,xb=m.x+min(dy,y+eps-m.y)*inv;
                            lo=min(lo,min(xa,xb));hi=max(hi,max(xa,xb));
                        } else {
                            lo=min(lo,min(m.x,n.x));hi=max(hi,max(m.x,n.x));
                        }
                    }
                    float pad=2.f+.00002f*(fabsf(u.x)+fabsf(v.x));
                    first=max(l,int(lo-pad));last=min(rr,int(hi+pad));
                }
                for(int x=first;x<=last;x++) {
                    float j=((x-p.x)*v.y-(y-p.y)*v.x)/det,k=((y-p.y)*u.x-(x-p.x)*u.y)/det;
                    if(j<-.000001f||k<-.000001f||j+k>1.000001f)continue;
                    float b0=(1.f-j-k)*p.z,b1=j*q.z,b2=k*r.z;
                    float z=1.f/(b0+b1+b2);
                    int id=y*w+x;
                    if(-z<=pix[id].z)continue;
                    face[id]=shell==1?i:shell;
                    if(depth){pix[id].z=-z;continue;}
                    b0*=z;b1*=z;b2*=z;
                    V world=a.p*b0+b.p*b1+c.p*b2,normal=a.n*b0+b.n*b1+c.n*b2;
                    normal=normal.dot(normal)>.06f?normal.unit():flat;
                    if(normal.dot(eye)>0)normal=normal*(-1);
                    V base=surface(a,a.u*b0+b.u*b1+c.u*b2,a.v*b0+b.v*b1+c.v*b2);
                    float shade=.55f+.09f*normal.z+.405f*max(0.f,normal.dot(light))-.075f*normal.dot(eye);
                    float shine=(a.mode==0?20.f:7.f)*powf(max(0.f,normal.dot((light-eye).unit())),26);
                    V shadow=world.map(sun);
                    pix[id]={-z,base*shade+V{shine,shine,shine},shadow.x,shadow.y,shadow.z};
                }
            }
        }
    }
}

// Compatibility entry point for the early fixed-view audit.
extern "C" void lens(int w,int h,int count,const Vertex *pts,const int *f,const float* extr,
                     float focal,const float* sun,Pixel *pix,int *face,int shell) {
    float k[5]={focal,focal,(w-1)*.5f,(h-1)*.5f,.02f};
    sensor(w,h,count,pts,f,extr,k,sun,pix,face,shell?1:-1,0);
}

extern "C" void shade7(int n,int sw,const Pixel *pix,const float* shadow,uint8_t *rgb) {
    const int dx[9]={-3,0,3,-2,0,2,-3,0,3},dy[9]={-3,-2,-3,0,0,0,3,2,3};
    for(int i=0;i<n;i++) {
        const Pixel &a=pix[i];
        if(a.z<=-99.f) continue;
        int x=int(a.sx+.5f),y=int(a.sy+.5f);
        float lum=1.f;
        if(x>4 && x<sw-5 && y>4 && y<sw-5) {
            int mask=0;
            for(int k=0;k<9;k++)
                mask+=shadow[(y+dy[k])*sw+x+dx[k]]>a.sz+.0055f;
            lum=1.f-.035f*mask;
        }
        V c=a.beauty*lum;
        rgb[i*3]=std::clamp(c.x,0.f,255.f);
        rgb[i*3+1]=std::clamp(c.y,0.f,255.f);
        rgb[i*3+2]=std::clamp(c.z,0.f,255.f);
    }
}

extern "C" void zpixels(int n,float z0,float z1,float unit,int invalid,const Pixel* pix,uint16_t *d) {
    for(int i=0;i<n;i++) {
        float z=-pix[i].z;
        d[i]=(z<z0||z>z1)?invalid:uint16_t(z/unit+.5f);
    }
}
