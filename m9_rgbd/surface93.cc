// Local image measurements in mm. No simulation, material IDs from rendering,
// ground-truth visibility or measured world state. Eigen + standard C++17.
#include <Eigen/Dense>
#include <algorithm>
#include <vector>
#include <array>
#include <cmath>
#include <cstdint>
using namespace Eigen;
using V=Vector3d;
using P=Vector2d;
using Mat=Matrix3d;
using std::abs;
using std::min;
using std::max;
using std::clamp;
constexpr int N=1891, NE=180, NL=40, NF=9;
static inline double sq(double x){return x*x;}
static inline V norm(V x){double d=x.norm();return d>1e-5?x/d:V(0,0,0);}
struct Cam {
    int w,h; double fx,fy,cx,cy;
    V origin; Mat R;
    explicit Cam(const double *a):w(a[0]),h(a[1]),fx(a[2]),fy(a[3]),cx(a[4]),cy(a[5]) {
        for (int k=0;k<3;k++) {
            origin[k]=a[6+4*k+3]*1000.;
            for(int j=0;j<3;j++)R(k,j)=a[6+4*k+j];
        }
    }
    V opt(V x) const{return R.transpose()*(x-origin);}
    P uv(V a) const{return {fx*a.x()/a.z()+cx,fy*a.y()/a.z()+cy};}
    V world(int u,int v,double z) const{return origin+R*V((u-cx)/fx*z,(v-cy)/fy*z,z);}
    V grad(P dir,V c) const {
        return R*V(dir.x()*fx/c.z(),dir.y()*fy/c.z(),-(dir.x()*fx*c.x()+dir.y()*fy*c.y())/sq(c.z()));
    }
    bool inside(P uv,int d=0) const{return uv[0]>=d&&uv[1]>=d&&uv[0]<w-d&&uv[1]<h-d;}
};
// Project only the CURRENT ESTIMATE to identify likely hidden surfaces. Store
// nearest Z, never labels. A small conservative tolerance at the silhouette.
struct Envelope {
    int w,h;
    std::vector<float> data;
    Envelope(const Cam &c,const V* q):w((c.w+1)/2),h((c.h+1)/2),data(w*h,1e9f) {
        std::array<P,N> uv; std::array<double,N> z;
        for(int i=0;i<N;i++){V a=c.opt(q[i]);z[i]=a.z();uv[i]=.5*c.uv(a);}
        auto tri=[&](int a,int b,int d) {
            if(min(z[a],min(z[b],z[d]))<20)return;
            P o=uv[a],s=uv[b]-o,t=uv[d]-o;
            double det=s.x()*t.y()-s.y()*t.x();if(abs(det)<1e-7)return;
            int x0=max(0,int(ceil(min(o[0],min(uv[b][0],uv[d][0])))));
            int x1=min(w-1,int(floor(max(o[0],max(uv[b][0],uv[d][0])))));
            int y0=max(0,int(ceil(min(o[1],min(uv[b][1],uv[d][1])))));
            int y1=min(h-1,int(floor(max(o[1],max(uv[b][1],uv[d][1])))));
            double z0=1./z[a],dz1=1./z[b]-z0,dz2=1./z[d]-z0;
            for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
                double j=((x-o.x())*t.y()-(y-o.y())*t.x())/det;
                double k=((y-o.y())*s.x()-(x-o.x())*s.y())/det;
                if(j>=0&&k>=0&&j+k<=1){
                    float &f=data[y*w+x];
                    f=min(f,float(1./(z0+j*dz1+k*dz2)));
                }
            }
        };
        for(int i=0;i<1860;i++)if(i%31!=30){tri(i,i+31,i+1);tri(i+31,i+32,i+1);}
    }
    bool front(P uv,double z)const{
        int i=int(std::round(uv.x()*.5)),j=int(std::round(uv.y()*.5));
        return (i>=0&&i<w&&j>=0&&j<h&&data[j*w+i]+6.0>=z);
    }
};

inline bool cloth(const uint8_t *p){
    // Warm ochre fabric and its pale stitched bands. Reject achromatic
    // robot, bedding, clothing and pink/orange skin under variable lighting.
    const int rb=p[0]-p[2],gb=p[1]-p[2];
    return rb>=21 && p[0]>40 && gb*100>rb*37 && gb*100<rb*98 && 10*p[2]<8*p[0];
}
inline bool hem(const uint8_t *p){
    int rb=p[0]-p[2],gb=p[1]-p[2];
    return rb>29 && p[0]>40 && gb*100>rb*37 && gb*100<rb*58 && p[2]*2<p[0];
}
// Native depth grid with calibrated forward projection into the RGB sensor.
// Disocclusions remain holes. Every depth centre competing for an RGB pixel
// is compared at its RGB optical Z. No resizing or RGB-as-depth indexing.
struct Cloud {
    Cam c;
    std::vector<uint16_t> z,nearest;
    Cloud(const Cam &rgb,const Cam &d,const uint8_t *col,const uint16_t *raw):c(d),z(d.w*d.h,0){
        Mat rot=rgb.R.transpose()*d.R;
        V t=rgb.opt(d.origin);
        if((rot-Mat::Identity()).norm()>1e-7 || std::abs(t.y())>1e-5 || std::abs(t.z())>1e-5) return;
        // rig-v2 only, rectified parallel optical axes verified also at the wrapper.
        nearest.assign(rgb.w*rgb.h,65535);
        std::vector<double> ux(d.w);
        for(int x=0;x<d.w;x++)ux[x]=(x-d.cx)*rgb.fx/d.fx+rgb.cx;
        double base=rgb.fx*t.x();
        for(int y=0;y<d.h;y++){
            int v=int(std::nearbyint((y-d.cy)*rgb.fy/d.fy+rgb.cy));
            if(v<0||v>=rgb.h)continue;
            for(int x=0;x<d.w;x++){
                uint16_t val=raw[y*d.w+x];if(!val)continue;
                int u=int(std::nearbyint(ux[x]+base/val));
                if(u<0||u>=rgb.w)continue;
                uint16_t &m=nearest[v*rgb.w+u];m=min(m,val);
            }
        }
        for(int y=0;y<d.h;y++){
            int v=int(std::nearbyint((y-d.cy)*rgb.fy/d.fy+rgb.cy));
            if(v<0||v>=rgb.h)continue;
            for(int x=0;x<d.w;x++){
                uint16_t val=raw[y*d.w+x];if(!val)continue;
                int u=int(std::nearbyint(ux[x]+base/val));
                if(u<0||u>=rgb.w)continue;
                int k=v*rgb.w+u;
                if(val==nearest[k] && cloth(col+3*k))z[y*d.w+x]=val;
            }
        }
    }
};
// Robust local tangent plane from registered depth. For material boundaries
// fit only the strip towards the first inner row, then extrapolate to the hem.
void plane(const Cloud &a,const Envelope& vis,V p,V u,V v,bool boundary,double length,double *out){
    const Cam &c=a.c;
    V ex=norm(u),n=norm(ex.cross(v)),ey=n.cross(ex);
    if(n.squaredNorm()<.5){out[7]=1;return;}
    const double rx=boundary?std::clamp(.5*length+3.,12.,22.):12.,ry=boundary?11.:12.;
    V x=p+ey*(boundary?9.:0.);
    V center=c.opt(x);P uv=c.uv(center);
    if(center.z()<100 || !c.inside(uv,1)){out[7]=2;return;}
    if(!vis.front(uv,center.z())){out[7]=3;return;}
    double f=max(c.fx,c.fy)/center.z();
    int r=min(54,int(ceil((boundary?27.:22.)*f))+1);
    int step=std::max(1,int(f*(boundary?1.5:3.4)));
    int kx=int(std::round(uv.x())),ky=int(std::round(uv.y()));
    V buf[600];
    int count=0,matched=0;
    for(int j=max(ky-r,0);j<=min(ky+r,c.h-1);j+=step){
        for(int i=max(kx-r,0);i<=min(kx+r,c.w-1);i+=step){
            int d=a.z[j*c.w+i];if(!d||abs(d-center.z())>35.)continue;
            V q=c.world(i,j,d)-x;
            double s=ex.dot(q),t=ey.dot(q);
            if(abs(s)>rx||abs(t)>ry)continue;
            matched++;
            if(abs(n.dot(q))>16. || count==600)continue;
            buf[count++]=q;
        }
    }
    out[6]=count;
    if(count<5){out[7]=matched>5?5:4;return;}
    V normal=n,mean=V::Zero();
    double sigma=0.,span=0.,num=0.;
    for(int it=0;it<3;it++){
        Mat B=Mat::Zero();
        V r=V::Zero();
        num=0.;
        const double band=it==0?8.:(it==1?2.:1.);
        for(int j=0;j<count;j++){
            V b=buf[j];
            double residual=normal.dot(b-mean);
            double w=1./(1.+sq(residual/band));
            if(it>0&&abs(residual)>band*4)continue;
            num+=w;r+=w*b;B.noalias()+=w*b*b.transpose();
        }
        if(num<3.5){out[7]=6;return;}
        mean=r/num;B=B/num-mean*mean.transpose();
        SelfAdjointEigenSolver<Mat> eigen(B);
        normal=eigen.eigenvectors().col(0);
        if(normal.dot(n)<0)normal=-normal;
        sigma=sqrt(max(0.,eigen.eigenvalues()[0]));
        span=sqrt(max(0.,eigen.eigenvalues()[1]));
    }
    out[5]=sigma;out[8]=span;
    if(sigma>2.25||span<1.9||normal.dot(n)<.55){out[7]=7;return;}
    double h=normal.dot(x+mean-p);
    if(abs(h)>15.){out[7]=8;return;}
    double wt=min(1.,num/(boundary?12.:9.))*min(1.,span/4.5)/(1.+sq(sigma/.95));
    if(boundary)wt*=min(1.,6./max(1.,abs(normal.cross(mean+x-p).norm()*.52)));
    for(int j=0;j<3;j++)out[j]=normal[j];
    out[3]=h;out[4]=wt;
}
// Subpixel silhouette location from cloth/background pixel *pairs*. Endpoints
// of each material segment are estimated jointly, so a missing point contributes
// no constraint instead of being snapped to another layer or the nearest pixel.
void silhouette(const Cam& cam,const Envelope& vis,const uint8_t* rgb,const Cloud* dep,
                const uint16_t* original,V a,V b,V inside,double* out){
    V x=cam.opt(a),y=cam.opt(b),mid=.5*(x+y);
    if(min(x.z(),y.z())<100.)return;
    P A=cam.uv(x),B=cam.uv(y),center=cam.uv(mid);
    if(!cam.inside(center)||!vis.front(center,mid.z()))return;
    P t=B-A;
    int j=abs(t.x())>=abs(t.y())?0:1,k=1-j;
    if(abs(t[j])<2.5)return;
    P l=norm(V(-t.y(),t.x(),0.)).head<2>();
    P inner=cam.uv(cam.opt(inside))-center;
    if(abs(l.dot(inner))<1.2)return;
    if(l.dot(inner)<0)l=-l;
    int dir=l[k]>0?1:-1;
    int w=cam.w,h=cam.h,limit=j==0?h:w;
    int increment=(j==0?w:1)*dir;
    int n=0;
    for(int u=max(1,int(ceil(min(A[j],B[j]))));u<=min((j==0?w:h)-2,int(floor(max(A[j],B[j])))) && n<NL;u++){
        double t2=(u-A[j])/t[j];
        double s=t2*x.z()/((1.-t2)*y.z()+t2*x.z());
        double v=A[k]+t2*t[k];
        V opt=(1-s)*x+s*y;
        V m=cam.grad(l,opt);
        double len=m.norm();
        if(len<.015)continue;
        V axis=m/len;
        int radius=min(30,int(ceil(18*len/abs(l[k])))+1);
        int best=0;
        double err=0.,score=1e9,winner=0.;
        for(int z=max(2,int(v)-radius);z<=min(limit-3,int(v)+radius+1);z++){
            int idx=(j==0?z*w+u:u*w+z);
            double weight=0.;
            if(rgb){
                auto here=rgb+3*idx;
                auto prev=here-3*increment;
                if(!cloth(here)||!cloth(here+3*increment)||cloth(prev))continue;
                if(hem(here)||hem(here+3*increment))weight=1.;
                else if(hem(here+6*increment))weight=.45;
                else continue;
                if(prev[0]<53&&prev[1]<53&&prev[2]<53)weight*=.18;
                if(cloth(prev-3*increment))weight*=.3;
                // The outer silhouette may actually belong to a deeper fold.
                // Look inward for registered depth from the candidate layer.
                if(dep){
                    double bestdist=1.e6;
                    int valid=0;
                    for(int along=-2;along<=2;along++)for(int across=0;across<=3;across++){
                        int xx=(j==0?u+along:z+dir*across),yy=(j==0?z+dir*across:u+along);
                        if(xx<0||xx>=w||yy<0||yy>=h)continue;
                        int index=yy*w+xx;
                        auto val=dep->nearest[index];
                        if(val==65535||!cloth(rgb+3*index))continue;
                        bestdist=min(bestdist,abs(val-opt.z()));valid++;
                    }
                    if(valid && bestdist>32.)continue;
                    if(valid && bestdist>19.)weight*=.1;
                    if(!valid)weight*=.7;
                }
            }else{
                int zh=dep->z[idx],zp=original[idx-increment],zi=dep->z[idx+increment];
                if(!zh || !zi || !zp || abs(zh-opt.z())>25 || abs(zi-zh)>22 || zp<zh+20)continue;
                weight=1.;
            }
            double signedD=(z-.5*dir-v)*l[k]/len;
            if(abs(signedD)>17.)continue;
            double cost=abs(signedD)+4.*(1-weight);
            if(cost<score){best=z;score=cost;err=signedD;winner=weight;}
        }
        if(best){
            double *e=out+8*n++;
            for(int i=0;i<3;i++)e[i]=axis[i];
            e[3]=err;e[4]=s;e[5]=winner;e[6]=len;e[7]=abs(l[k])/len;
        }
    }
    for(int i=0;i<n;i++)out[i*8+5]/=max(8,int(ceil(abs(t[j]))));
}

extern "C" int extract93(const double* xyz,const int* edges,const double* calib,
                          const uint8_t *rgb,const uint16_t *raw,double *nodes,
                          double *strips,double *rgbobs,double *zobs) {
    Cam c(calib),d(calib+18);
    std::vector<V> p(N);
    for(int i=0;i<N;i++)p[i]=Map<const V>(xyz+3*i);
    Envelope ec(c,p.data());
    if(!raw){
        for(int i=0;i<NE;i++){
            const int *e=edges+4*i;
            V a=p[e[0]],b=p[e[1]],in=.5*(p[e[2]]+p[e[3]]);
            silhouette(c,ec,rgb,nullptr,nullptr,a,b,in,rgbobs+NL*8*i);
        }
        return 0;
    }
    Cloud cloud(c,d,rgb,raw);
    Envelope ed(d,p.data());
    for(int i=0;i<NE;i++){
        const int *e=edges+4*i;
        V a=p[e[0]],b=p[e[1]],in=.5*(p[e[2]]+p[e[3]]);
        silhouette(c,ec,rgb,&cloud,nullptr,a,b,in,rgbobs+NL*8*i);
        silhouette(d,ed,nullptr,&cloud,raw,a,b,in,zobs+NL*8*i);
        plane(cloud,ed,(a+b)*.5,b-a,in-(a+b)*.5,true,(b-a).norm(),strips+i*NF);
    }
    for(int i=1;i<60;i++)for(int j=1;j<30;j++){
        int a=31*i+j;
        plane(cloud,ed,p[a],p[a+31]-p[a-31],p[a+1]-p[a-1],false,0,nodes+a*NF);
    }
    return 0;
}

// Shared objective for all masks. Interior point-to-plane data, edge-strip
// planes, image contours and a soft material metric. The four corners break
// the bending penalty. No command or tool depth enters the reconstruction.
struct Eq {
    Mat a=Mat::Zero(),off=Mat::Zero(),next2=Mat::Zero();
    V b=V::Zero();
    void one(const V &n,double d,double w){
        a.noalias()+=w*n*n.transpose();b+=w*d*n;
    }
};
bool conflict(const double* x,const double* y){
    if(x[4]<=0||y[4]<=0)return false;
    double dot=Map<const V>(x).dot(Map<const V>(y));
    return abs(dot)>.76 && abs(x[3]-(dot<0?-1.:1.)*y[3])>6.;
}
double prefer(const double *x,const double *y){
    if(!conflict(x,y))return x[4];
    if(x[4]>1.5*y[4])return x[4]*.65;
    return 0.;
}
static inline V bound(V a,double limit){
    if(a.squaredNorm()>limit*limit)a*=limit/a.norm();
    return a;
}
extern "C" int solve93(const double *xyz,const int* edges,const double *nodes,
    const double *strips,const double *rgbobs,const double *zobs,const double *params,
    double *result,double *diag){
    // Coordinates are bed-frame millimetres throughout.
    std::vector<V> p(N),d(N,V::Zero());
    for(int i=0;i<N;i++)p[i]=Map<const V>(xyz+3*i);
    const double prior=params[0],bend=params[1],length=params[2],strength=params[3],
                 pixels=params[4],zedge=params[5],smooth=params[6],interior=params[7];
    std::array<V,NE> x;
    for(auto &a:x)a.setZero();
    for(int loop=0;loop<4;loop++){
        std::array<Eq,NE> e;
        for(int i=0;i<NE;i++){
            int j=(i+1)%NE;
            int a=edges[4*i],b=edges[4*i+1];
            int c=edges[4*((i+NE-1)%NE)];
            V tangent=norm(p[b]-p[a]);double len=(p[b]-p[a]).norm();
            e[i].a.diagonal().array()+=prior;
            double ww=length*std::clamp((44.-abs(len-30.)*4.)/32.,.1,1.);
            double goal=clamp(30.-len,-4.,4.);
            auto pair=[&](const V& n,double r,double u,double v,double w) {
                e[i].a.noalias()+=w*u*u*n*n.transpose(); e[i].b+=w*u*r*n;
                e[j].a.noalias()+=w*v*v*n*n.transpose(); e[j].b+=w*v*r*n;
                e[i].off.noalias()+=w*u*v*n*n.transpose();
            };
            pair(tangent,goal,-1.,1.,ww);
            double curvature=(p[a]-(p[b]+p[c])*.5).norm();
            const bool corner=a==0||a==30||a==1860||a==1890;
            const double reg=corner?0.:bend/(1.+sq(curvature/4.));
            int h=(i+NE-1)%NE;
            V rhs=bound(2.*p[a]-p[c]-p[b],6.);
            e[h].a.diagonal().array()+=reg;
            e[i].a.diagonal().array()+=4*reg;
            e[j].a.diagonal().array()+=reg;
            e[h].off.diagonal().array()-=2*reg;
            e[i].off.diagonal().array()-=2*reg;
            e[h].next2.diagonal().array()+=reg;
            e[h].b+=reg*rhs;e[i].b-=2*reg*rhs;e[j].b+=reg*rhs;
            double s=smooth;
            if(curvature>6.)e[i].a.diagonal().array()+=.025;
            e[i].a.diagonal().array()+=s;
            e[j].a.diagonal().array()+=s;e[i].off.diagonal().array()-=s;
            for(int v=0;v<2;v++){
                const double *q=strips+(v*NE+i)*NF;
                const double *other=strips+((1-v)*NE+i)*NF;
                double w=prefer(q,other)*strength;
                if(w>0.){
                    V n=Map<const V>(q);
                    double r=n.dot((p[b]-p[a])*.5);
                    double re=q[3]-.5*n.dot(x[i]+x[j]);
                    w*=loop==0?1.:min(1.,1.7/(.001+abs(re)));
                    e[i].one(n,q[3]+r,.5*w);
                    e[j].one(n,q[3]-r,.5*w);
                    if(!loop)diag[a*6+v]=q[4];
                }
                if(!loop&&v==0&&conflict(q,other))diag[a*6+4]=1;
                for(int type=0;type<2;type++){
                    const double* obs=(type==0?rgbobs:zobs)+(v*NE+i)*NL*8;
                    for(int k=0;k<NL;k++,obs+=8){
                        if(!obs[5])break;
                        double f=obs[4],r=obs[3],mag=obs[7];
                        V n=Map<const V>(obs);
                        double err=r-n.dot((1-f)*x[i]+f*x[j]);
                        double wt=obs[5]*(type==0?pixels:zedge)/std::clamp(sq(mag/1.7),.5,16.);
                        // Huber reweighting first, then suppress incompatible contours.
                        if(loop>0){
                            double tol=max(.87,.61*mag);
                            if(abs(err)>max(4.,2.5*mag)){
                                if(loop==3&&type==0)diag[6*a+5]+=1.;
                                wt*=.025;
                            }else wt*=min(1.,tol/(.001+abs(err)));
                        }
                        if(!loop&&type==0)diag[6*a+2+v]+=obs[5];
                        pair(n,r,1.-f,f,wt);
                    }
                }
            }
        }
        std::array<Mat,NE> inv;
        for(int i=0;i<NE;i++)inv[i]=e[i].a.inverse();
        for(int sweep=0;sweep<14;sweep++){
            for(int index=0;index<NE;index++){
                int i=sweep%2?NE-1-index:index;
                int k=(i+NE-2)%NE,h=(i+NE-1)%NE,j=(i+1)%NE,m=(i+2)%NE;
                V y=e[i].b-e[i].off*x[j]-e[h].off*x[h]-e[i].next2*x[m]-e[k].next2*x[k];
                x[i]=bound(inv[i]*y,15.);
            }
        }
    }
    for(int i=0;i<NE;i++)d[edges[4*i]]=x[i];
    std::vector<Mat> inv(N);
    std::vector<V> rhs(N);
    double gamma=.10;
    for(int a=1;a<60;a++)for(int b=1;b<30;b++){
        int i=31*a+b;
        Eq e;
        e.a.diagonal().array()+=.12+4*gamma;
        for(int v=0;v<2;v++){
            const double *q=nodes+(v*N+i)*NF;
            const double *z=nodes+((1-v)*N+i)*NF;
            double w=prefer(q,z)*interior;
            if(w>0.){
                e.one(Map<const V>(q),q[3],w);
                diag[i*6+v]=q[4];
            }
            if(!v&&conflict(q,z))diag[i*6+4]=1.;
        }
        inv[i]=e.a.inverse();
        rhs[i]=e.b;
    }
    for(int sweep=0;sweep<5;sweep++)for(int a=1;a<60;a++)for(int b=1;b<30;b++){
        int i=sweep%2?N-1-31*a-b:31*a+b;
        V s=gamma*(d[i+1]+d[i-1]+d[i+31]+d[i-31]);
        for(int j:{i-1,i+1,i-31,i+31}){
            V dv=p[j]+d[j]-p[i]-d[i];
            double len=dv.norm();
            if(len>1e-5 && len>20 && len<40)s+=.018*clamp(len-30.,-2.,2.)*(dv/len);
        }
        d[i]=bound(inv[i]*(rhs[i]+s),13.);
    }
    // Reject a locally reversing update. Existing invalid elements are measured separately.
    int prevented=0;
    for(int round=0;round<6;round++){
        int bad=0;
        for(int i=0;i<1860;i++)if(i%31!=30){
            for(int f=0;f<2;f++){
                int a=i+(f?31:0),b=i+(f?32:31),c=i+1;
                V u=p[b]-p[a],v=p[c]-p[a];
                if(u.cross(v).dot((u+d[b]-d[a]).cross(v+d[c]-d[a]))<0){
                    d[a]*=.35;d[b]*=.35;d[c]*=.35;bad++;
                }
            }
        }
        prevented+=bad;
        if(!bad)break;
    }
    for(int i=0;i<N;i++)Map<V>(result+3*i)=p[i]+d[i];
    return prevented;
}
