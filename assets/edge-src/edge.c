/* Float32 reference geometry is in edge_sampling.py. No image pixels are moved. */
#include <math.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
static inline int clamp(int i, int n) { return i<0 ? 0 : (i>=n ? n-1 : i); }
static inline float mix(float a, float b, float t) { return a+(b-a)*t; }

/* Map the native pixel centre into the global statistics grid. Round only
   the interpolation fraction, matching OpenCV INTER_LINEAR's 32 phases. */
API void displacement(int n, int w, int h, const float *rgb, const float *grid,
                      const float *xx, const float *yy, int m, const float *taps,
                      float norm, float *out) {
    for (int k=0;k<n;k++) {
        int x=(int)floorf(xx[k]), y=(int)floorf(yy[k]);
        float tx=xx[k]-x, ty=yy[k]-y;
        float dx=0,dy=0,sum=0,home=0;
        for(int t=0;t<m;t++) {
            int i=(int)taps[3*t],j=(int)taps[3*t+1];
            int u=clamp(x+i,w),v=clamp(y+j,h);
            int du=(clamp(x+1+i,w)-u)*4,dv=(clamp(y+1+j,h)-v)*w*4;
            const float *p=grid+(v*w+u)*4;
            float q[4];
            for(int c=0;c<4;c++) {
                q[c]=mix(mix(p[c],p[c+du],tx),mix(p[c+dv],p[c+dv+du],tx),ty);
            }
            float a=q[0]-rgb[3*k],b=q[1]-rgb[3*k+1],c=q[2]-rgb[3*k+2];
            float err=((a*a+b*b+c*c)/3.f+q[3])/98.f;
            float support=err<24.f ? expf(-err) : 0.f;
            if(!i && !j) home=support;
            float wt=taps[3*t+2]*support;
            dx+=wt*i; dy+=wt*j; sum+=wt;
        }
        float gain=(1.f-home)*sum/(sum*sum+norm*norm*.015625f);
        out[2*k]=dx*gain;
        out[2*k+1]=dy*gain;
    }
}
API void sample(int n,int w,int h,int channels,const float *src,const float *uv,float *out) {
    for(int k=0;k<n;k++) {
        float x=uv[2*k]*w-.5f,y=uv[2*k+1]*h-.5f;
        int i=(int)floorf(x),j=(int)floorf(y);
        int u=clamp(i,w),v=clamp(j,h);
        int du=(clamp(i+1,w)-u)*channels,dv=(clamp(j+1,h)-v)*w*channels;
        const float *p=src+(v*w+u)*channels;
        for(int c=0;c<channels;c++)
            out[c*n+k]=mix(mix(p[c],p[c+du],x-i),mix(p[c+dv],p[c+dv+du],x-i),y-j);
    }
}
