"""Small Windows OpenCL 1.2 backend for the pinned Vivid graph.

The OpenCL queue is private to one engine. All transfers are blocking at
Python memory boundaries. No driver, SDK or model conversion is bundled.
"""
import ctypes as c
from ctypes import c_void_p as P, c_size_t as Z, c_uint as U, c_int as I, c_char_p as S, byref
import hashlib
import os
from pathlib import Path
import sys
import threading

import numpy as np
import edge_sampling as edge
from tools.prepare_vivid import values

EXPECTED = 'ec8b44e105e5673a87c9ba4d398118839af0be3f3381fbb0954a30f4f08eea55'


def check(n):
    if n:
        raise RuntimeError(f'OpenCL error {n}')


def library():
    dll = c.WinDLL('OpenCL.dll', winmode=0x800)
    def bind(name, result, *args):
        f = getattr(dll, 'cl'+name)
        f.restype, f.argtypes = result, args
    bind('GetPlatformIDs', I,U,P,P)
    bind('GetDeviceIDs', I,P,c.c_ulonglong,U,P,P)
    bind('GetDeviceInfo', I,P,U,Z,P,P)
    bind('CreateContext', P,P,U,P,P,P,P)
    bind('CreateCommandQueue', P,P,P,c.c_ulonglong,P)
    bind('CreateProgramWithSource', P,P,U,P,P,P)
    bind('BuildProgram', I,P,U,P,S,P,P)
    bind('GetProgramBuildInfo', I,P,P,U,Z,P,P)
    bind('CreateKernel', P,P,S,P)
    bind('CreateBuffer', P,P,c.c_ulonglong,Z,P,P)
    bind('SetKernelArg', I,P,U,Z,P)
    bind('EnqueueNDRangeKernel', I,P,P,U,P,P,P,U,P,P)
    for op in ('Read','Write'):
        bind('Enqueue'+op+'Buffer', I,P,P,U,Z,Z,P,U,P,P)
    for kind in ('Context','CommandQueue','Program','Kernel','MemObject'):
        bind('Release'+kind, I,P)
    return dll


def device(cl):
    platforms = (P*32)()
    count = U()
    check(cl.clGetPlatformIDs(len(platforms),platforms,byref(count)))
    choices = []
    for platform in platforms[:count.value]:
        devices = (P*32)()
        if cl.clGetDeviceIDs(platform,4,len(devices),devices,byref(count)):
            continue
        for d in devices[:count.value]:
            name,mem,units,unified = c.create_string_buffer(512),c.c_ulonglong(),U(),U()
            for code,buf in ((0x102b,name),(0x101f,mem),(0x1002,units),(0x1035,unified)):
                check(cl.clGetDeviceInfo(d,code,c.sizeof(buf),byref(buf),None))
            if mem.value >= 1024**3:
                choices.append((not unified.value,units.value,mem.value,d,name.value.decode(errors='replace')))
    if not choices:
        raise RuntimeError('No suitable OpenCL GPU')
    return max(choices)[-2:]


def weights(path):
    # Only the eleven convolution weights/biases of the shipped atlas are read.
    model = path.read_bytes()
    if hashlib.sha256(model).hexdigest() != EXPECTED:
        raise ValueError('Unknown atlas')
    tensors = values(values(model,7)[0],5)
    def array(t):
        return np.frombuffer(values(t,9)[0],'<f').reshape(values(t,1))
    for i in range(11):
        a,b = map(array,tensors[2*i:2*i+2])
        n,channels,h,w = a.shape
        if n not in (4,9,13,16) or len(b)!=n:
            raise ValueError('Unexpected convolution shape')
        rows = a.transpose(2,3,1,0).reshape(-1,n)
        yield np.pad(np.vstack((b,rows)),((0,0),(0,16-n))).astype('f',order='C')


class Backend:
    def __init__(self,path):
        self.handles = []
        self.buffers = {}
        self.kernels = {}
        self.lock = threading.Lock()
        self.tiles = 0
        self.filtered = 0
        cl = self.cl = library()
        d,self.name = device(cl)
        dev = P(d)
        self.context = self.create('Context',None,1,byref(dev),None,None)
        self.queue = self.create('CommandQueue',self.context,d,0)
        source = S(PROGRAM.encode('ascii'))
        self.program = self.create('ProgramWithSource',self.context,1,byref(source),None)
        if cl.clBuildProgram(self.program,1,byref(dev),b'-cl-std=CL1.2',None,None):
            log = c.create_string_buffer(16384)
            cl.clGetProgramBuildInfo(self.program,d,0x1183,len(log),log,None)
            raise RuntimeError(log.value.decode(errors='replace'))
        self.weights = [self.put('weight'+str(i),a) for i,a in enumerate(weights(path))]
        self.taps = self.put('taps',edge.TAPS)

    def create(self,kind,*args):
        err = I()
        handle = getattr(self.cl,'clCreate'+kind)(*args,byref(err))
        check(err.value)
        self.handles.append((kind.replace('WithSource',''),handle))
        return handle

    def close(self):
        for _,buf in self.buffers.values():
            self.cl.clReleaseMemObject(buf)
        self.buffers.clear()
        while self.handles:
            kind,obj = self.handles.pop()
            getattr(self.cl,'clRelease'+kind)(obj)

    def __del__(self):
        self.close()

    def buf(self,name,size):
        old,obj = self.buffers.get(name,(0,None))
        if size > old:
            err = I()
            new = self.cl.clCreateBuffer(self.context,1,size,None,byref(err))
            check(err.value)
            if obj:
                self.cl.clReleaseMemObject(obj)
            self.buffers[name] = size,new
            obj = new
        return P(obj)

    def put(self,name,arr):
        a = np.ascontiguousarray(arr,dtype='f')
        obj = self.buf(name,a.nbytes)
        check(self.cl.clEnqueueWriteBuffer(self.queue,obj,1,0,a.nbytes,a.ctypes.data,0,None,None))
        return obj

    def read(self,obj,shape,dtype):
        a = np.empty(shape,dtype)
        check(self.cl.clEnqueueReadBuffer(self.queue,obj,1,0,a.nbytes,a.ctypes.data,0,None,None))
        return a

    def run(self,name,n,*args):
        if name not in self.kernels:
            self.kernels[name] = self.create('Kernel',self.program,name.encode())
        kernel = self.kernels[name]
        for i,a in enumerate(args):
            if isinstance(a,float):
                a = c.c_float(a)
            elif not isinstance(a,P):
                a = I(a)
            check(self.cl.clSetKernelArg(kernel,i,c.sizeof(a),byref(a)))
        check(self.cl.clEnqueueNDRangeKernel(self.queue,kernel,1,None,byref(Z(n)),None,0,None,None))

    def chroma(self,src,amount):
        h,w,channels = src.shape
        if channels!=3 or not amount:
            raise ValueError('Invalid chroma input')
        n = w*h
        with self.lock:
            x = self.put('linear',src)
            y = self.buf('encoded',n*16)
            u = self.buf('uv0',n*8)
            v = self.buf('uv1',n*8)
            self.run('encode_uv',n,x,y,u)
            scale = float(1/(2*(amount*33/65535)**2))
            self.run('blur_uv',n,u,v,w,h,0,scale)
            self.run('finish_uv',n,y,u,v,x,w,h,scale)
            out = self.read(x,src.shape,'f')
            self.filtered += n
            return out

    def setup(self,controls,grid):
        fine,prior,g1,g2 = controls
        if fine.ndim!=3 or fine.shape[2]!=23 or prior.ndim!=3 or prior.shape[2]!=13:
            raise ValueError('Unexpected guides')
        if g1.shape[:3]!=(1,32,8) or g2.shape!=(1,27,8,*g1.shape[3:]) or grid.shape[2]!=4:
            raise ValueError('Unexpected coefficient grid')
        for key,arr in (('stats',grid),('fine',fine),('prior',prior)):
            setattr(self,key,(self.put(key,arr),arr.shape[1],arr.shape[0]))
        for i,(g,groups,channels) in enumerate(((g1,4,8),(g2,9,3))):
            h,w = g.shape[3:]
            arr = g.reshape(groups,channels,8,h,w).transpose(0,2,3,4,1)
            setattr(self,'grid'+str(i+1),(self.put('grid'+str(i),arr),w,h))

    def render(self,src,xx,yy,frame_size,crop,proxy):
        h,w,channels = src.shape
        if channels!=3 or w!=len(xx) or h!=len(yy):
            raise ValueError('Invalid Vivid tile')
        n = w*h
        width,height = frame_size
        ys,xs = crop
        ph,pw = proxy
        sx,sy = (xs.stop-xs.start)/width,(ys.stop-ys.start)/height
        def axis(a,span,full,start,scale,padded):
            f = a.astype('f')
            q = (f.clip(0,full-1)+.5)*np.float32(span/full)-.5
            pos = 2*((start+(f+.5)*scale)/padded-.5*scale/padded)-1
            return np.stack((np.rint(q*32)/32,pos),axis=1)
        x = self.put('x',axis(xx,self.stats[1],width,xs.start,sx,pw))
        y = self.put('y',axis(yy,self.stats[2],height,ys.start,sy,ph))
        linear = self.put('source',src)
        rgb = self.buf('rgb',n*16)
        pos = self.buf('pos',n*8)
        a,b,c0,guide = [self.buf(key,n*64) for key in ('a','b','c','guide')]
        stage = self.buf('stage',n*32)
        dst = self.buf('out',n*6)
        self.run('prepare',n,linear,rgb,pos,a,guide,*self.stats,*self.fine,*self.prior,
                 self.taps,len(edge.TAPS),edge.NORM,x,y,w,2./pw,2./ph,.5*sx/pw,.5*sy/ph)
        def conv(index,inp,out):
            self.run('conv'+str(index),n,inp,out,self.weights[index],w,h)
        conv(0,a,b)
        conv(1,b,c0)
        self.run('refine',n,c0,guide,self.weights[2])
        conv(3,rgb,a)
        conv(4,a,b)
        conv(5,b,a)
        conv(6,a,b)
        self.run('first',n,rgb,pos,b,guide,*self.grid1,stage)
        conv(7,stage,a)
        conv(8,a,b)
        conv(9,b,a)
        conv(10,a,b)
        self.run('second',n,stage,pos,b,guide,*self.grid2,dst)
        out = self.read(dst,src.shape,'u2')
        self.tiles += 1
        return out


PROGRAM = r"""
float3 encode3(float3 x) {
    return select(1.055f*pow(fmax(0.f,x),(float3)(1.f/2.4f))-.055f,12.92f*x,x<=.0031308f);
}
float3 decode3(float3 x) {
    return select(pow(fmax(0.f,(x+.055f)/1.055f),(float3)(2.4f)),x/12.92f,x<=.04045f);
}
kernel void encode_uv(global const float *x,global float4 *enc,global float2 *uv) {
    int p=get_global_id(0);
    float3 c=encode3(vload3(p,x));
    float y=dot(c,(float3)(.2126f,.7152f,.0722f));
    enc[p]=(float4)(c,y);
    uv[p]=(c.zx-y)/(float2)(1.8556f,1.5748f);
}
float2 filter_uv(global const float2 *src,int p,int w,int h,int step,float scale) {
    int t=step==0 ? p%w : p/w;
    int m=step==0 ? w : h;
    step=step==0 ? 1 : w;
    float2 center=src[p],sum=0;
    float total=1;
    for(int j=-4;j<=4;j++) {
        if(!j)continue;
        float2 delta=src[p+(clamp(t+j,0,m-1)-t)*step]-center;
        float spatial=abs(j)==1?.95f:abs(j)==2?.82f:abs(j)==3?.64f:.45f;
        float weight=spatial*exp(-dot(delta,delta)*scale);
        sum+=delta*weight; total+=weight;
    }
    return center+sum/total;
}
kernel void blur_uv(global const float2 *src,global float2 *dst,int w,int h,int step,float scale) {
    int p=get_global_id(0);
    dst[p]=filter_uv(src,p,w,h,step,scale);
}
kernel void finish_uv(global const float4 *enc,global const float2 *uv,global const float2 *tmp,
                      global float *out,int w,int h,float scale) {
    int p=get_global_id(0);
    float2 d=(filter_uv(tmp,p,w,h,w,scale)-uv[p])*(float2)(1.8556f,1.5748f);
    float3 delta=(float3)(d.y,-(.2126f*d.y+.0722f*d.x)/.7152f,d.x);
    float3 c=enc[p].xyz;
    float3 lim=select(fmax(1.f-c,0.f)/fmax(delta,1.e-8f),c/fmax(-delta,1.e-8f),delta<0.f);
    lim=select(lim,(float3)(1.f),delta==0.f);
    float gain=clamp(fmin(lim.x,fmin(lim.y,lim.z)),0.f,1.f);
    if(gain>0.f && any(delta!=0.f))vstore3(decode3(c+gain*delta),p,out);
}
"""
PROGRAM += r"""
float4 stats_at(global const float4 *a,int w,int h,float2 xy) {
    xy=clamp(xy,(float2)(0),(float2)(w-1,h-1));
    int2 ij=convert_int2(xy);
    float2 t=xy-convert_float2(ij);
    int p=ij.y*w+ij.x,dx=ij.x<w-1,dy=ij.y<h-1?w:0;
    return mix(mix(a[p],a[p+dx],t.x),mix(a[p+dy],a[p+dx+dy],t.x),t.y);
}
float lookup(global const float *a,int w,int h,int nc,int channel,float2 uv) {
    float2 xy=clamp(uv*(float2)(w,h)-.5f,(float2)(0),(float2)(w-1,h-1));
    int2 ij=convert_int2(xy);
    float2 t=xy-convert_float2(ij);
    int p=(ij.y*w+ij.x)*nc+channel,dx=ij.x<w-1?nc:0,dy=ij.y<h-1?w*nc:0;
    return mix(mix(a[p],a[p+dx],t.x),mix(a[p+dy],a[p+dx+dy],t.x),t.y);
}
kernel void prepare(global const float *src,global float4 *rgb,global float2 *position,
                    global float *a,global float *guide,global const float4 *stats,int sw,int sh,
                    global const float *fine,int fw,int fh,global const float *prior,int pw,int ph,
                    global const float *taps,int m,float norm,global const float2 *xx,global const float2 *yy,
                    int w,float dx,float dy,float hx,float hy) {
    int p=get_global_id(0);
    float2 x=xx[p%w],y=yy[p/w];
    float3 c=encode3(vload3(p,src));
    rgb[p]=(float4)(c,1);
    float2 offset=0;
    float total=0,home=0;
    for(int k=0;k<m;k++) {
        float3 r=vload3(k,taps);
        float4 q=stats_at(stats,sw,sh,(float2)(x.x,y.x)+r.xy);
        float3 e=q.xyz-c*255.f;
        float err=(dot(e,e)/3.f+q.w)/98.f;
        float support=err<24.f?exp(-err):0.f;
        if(r.x==0 && r.y==0)home=support;
        float wt=r.z*support;
        offset+=wt*r.xy; total+=wt;
    }
    float gain=(1.f-home)*total/(total*total+norm*norm*.015625f);
    float2 pos=(float2)(x.y,y.y)+offset*gain*(float2)(dx,dy);
    position[p]=pos;
    float2 uv=.5f*(pos+1.f)+(float2)(hx,hy);
    vstore3(c,0,a+16*p);
    for(int k=0;k<10;k++) {
        float f=lookup(fine,fw,fh,23,k,uv);
        a[16*p+3+k]=k<8?f:1.f/(1.f+exp(-f));
    }
    for(int k=0;k<13;k++)
        guide[16*p+k]=lookup(prior,pw,ph,13,k,uv)+lookup(fine,fw,fh,23,10+k,uv);
}
float16 gelu(float16 v) { return (.5f*v)*(1.f+erf(v*.7071067811865475f)); }
kernel void conv1(global const float16 *x,global float16 *out,constant const float16 *b,int w,int h) {
    int p=get_global_id(0),i=p%w,j=p/w;
    float16 r=b[0];
    for(int y=-1;y<=1;y++)for(int k=-1;k<=1;k++) {
        if((uint)(i+k)<(uint)w && (uint)(j+y)<(uint)h)
            r=fma(x[p+y*w+k],b[5+y*3+k],r);
    }
    out[p]=gelu(r);
}
kernel void refine(global const float *x,global float *guide,constant const float16 *b) {
    int p=get_global_id(0);
    float16 r=b[0];
    for(int k=0;k<16;k++) r=fma((float16)(x[p*16+k]),b[1+k],r);
    for(int k=0;k<13;k++) guide[p*16+k]+=.1f*tanh(r[k]);
}
float coeff(global const float *a,int w,int h,int channels,int channel,int group,float2 pos,float z) {
    float3 xyz=clamp(((float3)(pos,z)+1.f)*(float3)(.5f*w,.5f*h,4.f)-.5f,
                     (float3)(0),(float3)(w-1,h-1,7));
    int3 i=convert_int3(xyz);
    float3 t=xyz-convert_float3(i);
    int p=(((group*8+i.z)*h+i.y)*w+i.x)*channels+channel;
    int dx=i.x<w-1?channels:0,dy=i.y<h-1?w*channels:0,dz=i.z<7?h*w*channels:0;
    float u=mix(mix(a[p],a[p+dx],t.x),mix(a[p+dy],a[p+dx+dy],t.x),t.y);
    p+=dz;
    float v=mix(mix(a[p],a[p+dx],t.x),mix(a[p+dy],a[p+dx+dy],t.x),t.y);
    return mix(u,v,t.z);
}
kernel void first(global const float4 *rgb,global const float2 *position,global const float *net,
                  global const float *guide,global const float *grid,int w,int h,global float *out) {
    int p=get_global_id(0);
    float4 z=tanh(vload4(0,net+16*p)+vload4(0,guide+16*p));
    float4 x=rgb[p];
    float2 pos=position[p];
    for(int k=0;k<8;k++) {
        float t=0;
        for(int j=0;j<4;j++)t+=x[j]*coeff(grid,w,h,8,k,j,pos,z[j]);
        out[8*p+k]=fmax(0.f,t);
    }
}
kernel void second(global const float *stage,global const float2 *position,global const float *net,
                   global const float *guide,global const float *grid,int w,int h,global ushort *out) {
    int p=get_global_id(0);
    float2 pos=position[p];
    float3 t=0;
    for(int j=0;j<9;j++) {
        float z=tanh(net[p*16+j]+guide[p*16+4+j]);
        float x=j==8?1.f:stage[8*p+j];
        for(int k=0;k<3;k++)t[k]+=x*coeff(grid,w,h,3,k,j,pos,z);
    }
    vstore3(convert_ushort3_sat_rte(clamp(t,0.f,1.f)*65535.f),p,out);
}
"""

# All feature maps are interleaved. Each work item accumulates one spatial
# position and all output channels, sharing the filter weights across a warp.
for _index,_channels in ((0,13),(3,3),(4,16),(5,16),(6,16),(7,8),(8,16),(9,16),(10,16)):
    _stride = {3:4,7:8}.get(_index,16)
    _activation = 'gelu(r)' if _index==0 else 'r' if _index in (6,10) else 'fmax(0.f,r)'
    PROGRAM += f"""
kernel void conv{_index}(global const float *x,global float16 *out,constant const float16 *b,int w,int h) {{
    int p=get_global_id(0),i=p%w,j=p/w;
    float16 r=b[0];
    for(int y=-1;y<=1;y++)for(int k=-1;k<=1;k++) {{
        if((uint)(i+k)>=(uint)w || (uint)(j+y)>=(uint)h)continue;
        int idx=(p+y*w+k)*{_stride};
        int off=1+(4+3*y+k)*{_channels};
        #pragma unroll
        for(int c=0;c<{_channels};c++)r=fma((float16)(x[idx+c]),b[off+c],r);
    }}
    out[p]={_activation};
}}
"""
