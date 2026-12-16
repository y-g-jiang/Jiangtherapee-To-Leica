"""M9 BF547 Auto WB as integers. Only calibration, controls and 600 corrected RGBs are inputs.
Direct formulation of addresses in white.asm. Does not call the instruction interpreter.
"""
from pathlib import Path
from bisect import bisect_right
import struct
plane=(Path(__file__).resolve().parent/"assets"/"m9"/"plane.bin").read_bytes()
h=lambda src,p,n,fmt='h':struct.unpack_from('<'+str(n)+fmt,src,p)
starts=h(plane,0x20c,51,'I')
xstop=h(plane,0x2d8,50,'i')
ystop=h(plane,0x3a0,325,'i')
ids=h(plane,0x8b4,325,'i')
def which(x,y):
    if x<0 or y<0:return 0
    i=bisect_right(xstop,x)
    if i>=50:return 0
    j=bisect_right(ystop,y,starts[i],starts[i+1])
    return 0 if j==starts[i+1] else ids[j]
def trunc(a,b):
    return (abs(a)//abs(b))*(-1 if a*b<0 else 1)
def axis(c,i):
    q,r=[(c[x+i]<<13)//(c[x+2]+c[x+3]) for x in (0,4)]
    top,base=h(plane,2+4*i,2)
    slope=trunc((top-base)<<12,q-r)
    return lambda n,g:base+(((((n<<13)//(2*g))-r)*slope)>>12)

def signed(n,bits=16):
    top=1<<(bits-1)
    return ((n+top)%(2*top))-top
def d(n,k):
    return trunc(n,k) if k else (-1 if n>=0 else 1)
def brightness(col,v):
    # 0xAA03C. Breakpoints and amplitudes are signed Q8, divide before multiplying.
    a,l,m,p,q,r,t,b=[h(plane,0x60+14*i+2*col,1)[0] for i in range(8)]
    if v<=l:return 0
    if v<m:return signed(d(a,m-l)*(v-l))>>8
    if v<=p:return a>>8
    if v<=q:return signed(a-d(a,q-p)*(v-p))>>8
    if v<=r:return 0
    if v<=t:return signed(b-d(b,t-r)*(v-r))>>8
    return b>>8
def influence(p):
    # Trace+0x44. Keep each half/quarter rounding at its actual instruction.
    a,b,c,e,f,g,j,k,l,m,n,o=p
    return [c-o-((l+k+a+b+m)>>1)-n,
            n-(c>>1)-2*j-g-3*(l+m+k),
            (f>>1)+2*c-b-a+2*m-n-o+(g>>2),
            -l, -c-2*(j+l)-4*k+o-g-3*m,
            -c-g-(f>>1)-a-n-o-2*(b+m),
            -c-5*(a+b+n+o),0,
            (b>>1)+(g>>1)+(n>>1)-j-4*(l+k+o+m)]
def boundary(x,y):
    a,b,c,e,f,g=h(plane,0x1dc,6)
    if x<=c:
        if y<=e:return c,e
        if y<=e+((d((b-e)<<6,a-c)*(x-c))>>6):
            return c+d((a-c)*(y-e),b-e),y
    elif y<=e:
        y=max(y,e+((d((g-e)<<6,f-c)*(x-c))>>6))
    return x,y
def ratios(k,xy):
    result=[]
    for i,v in enumerate(xy):
        n,r=[d(k[p+i]<<13,k[p+2]+k[p+3]) for p in (0,4)]
        top,base=h(plane,2+4*i,2)
        result.append(r+(((v-base)*d((n-r)<<8,top-base))>>8))
    return result
def gains(q):
    r,b=[min(65536,d(1<<26,v)) for v in q]
    scale=d(1<<28,min(r,b)) if min(r,b)<16384 else 16384
    def finish(n):
        n=min(65536,max(16384,signed(n*scale,32)>>14))&65535
        return 16384 if n in (16383,16385) else n
    return tuple(finish(n) for n in (r,16384,b))
def solve(control,cal,stats):
    assert control[25]==0 and len(stats)==3600 and len(cal)==16
    k=h(cal,0,8,'H')
    trace=bytearray(368)
    def put(p,*arr):
        struct.pack_into('<%dH'%len(arr),trace,p,*(int(v)&65535 for v in arr))
    put(0,*k)
    iso=signed(control[9],8)
    low=100 if iso<=10 else 300 if iso<=14 else 500
    bv=h(control,33,1)[0]
    alt=control[30]==1
    if alt:
        shift=(1126,1203,1280,1336,1460,1536,1613,1715,1792,1868,1971,2048,2124,2227,2304,2380,2483)
        v=signed(h(control,31,1)[0]+h(control,35,1)[0]-shift[min(control[9],16)])
        delta=signed(v-bv)
        put(24,delta)
        bv=v
    put(20,600,bv)
    light=[brightness(i,bv) for i in range(7)]
    light.extend((0,light[3]))
    put(0x1a,*light)
    xx,yy=axis(k,0),axis(k,1)
    num=[0]*14
    total=[[0]*14 for _ in range(2)]
    for r,g,b in struct.iter_unpack('<3H',stats):
        if min(r,g,b)<=low or max(r,g,b)>13499:continue
        x,y=signed(xx(r,g)),signed(yy(b,g))
        z=which(x,y)
        num[z]+=1
        total[0][z]+=x
        total[1][z]+=y
    centers=[]
    for i,base in enumerate([0x10,0x38]):
        center=list(h(plane,base,14))
        for z,count in enumerate(num):
            if z==9 or not count:continue
            avg=d(total[i][z],count)
            center[z]=avg if count>10 else d(avg*count+center[z]*(10-count),10)
        centers.append(center)
        put((0xd8,0xf4)[i],*center)
    n=sum(num)-num[0]-num[2]
    pct=[a*100//n if n else 0 for a in num]
    put(0x110,*num,n,*pct)
    peak,knee,cut=h(plane,10,3)
    def power(x):
        if not 0<x<=100:return 0
        if x<=cut:return x*knee//cut
        return knee+((((peak-knee)*256//(100-cut))*(x-cut))>>8)
    weight=[power(pct[j]) for j in (1,*range(3,14))]
    suppress=influence(weight)
    put(0x2c,*weight,*suppress)
    order=[7,3,9,8,6,1,10,2,5]
    final=[]
    for idx,col,offset in zip(order,[3,1,5,4,2,0,6,7,8],[0,1,6,2,3,4,5,7,8]):
        w=power(pct[idx])+suppress[offset]
        a=light[col]
        final.append(max(0,w+(a//2 if w<=0 and a>0 else a)))
    put(0x56,*final)
    raw=[sum(row[i]*w for i,w in zip(order,final))//sum(final) if sum(final) else h(plane,p,1)[0] for row,p in zip(centers,[0x1c,0x44])]
    maximum,l,r=h(plane,0x1d6,3)
    p=signed(d(num[0]*100,n+num[0]))
    amount=0 if p<l else maximum if p>r else (d(maximum<<8,r-l)*(p-l))>>8
    if alt:
        l,r,amp=h(plane,0xd0,3)
        fade=d(amp,256) if delta<l else 0 if delta>r else (amp-((d(amp<<8,r-l)*(delta-l))>>8))>>8
        mix=[d(value*fade+t*(100-fade),100) for value,t in zip(raw,[h(plane,j,1)[0] for j in (0x1f4,0x202)])]
    else:
        mix=[]
        for v,row,limit in zip(raw,centers,[90,50]):
            w=d(v*(100-amount),100)+d(row[0]*amount,100)
            mix.append(min(v+limit,max(v-limit,w)))
    put(0x14a,*raw,*mix,*h(plane,0x1dc,6),p,amount)
    xy=boundary(*mix)
    put(0x10,*xy)
    q=ratios(k,xy)
    struct.pack_into('<ii',trace,0x168,*q)
    return gains(q),bytes(trace)
