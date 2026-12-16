"""Prepare JTL Vivid graphs once, before packaging. No external ONNX tools.

The tiny protobuf reader preserves all untouched wire fields byte for byte.
This conversion is limited to the two pinned opset-20 graphs. Both input and
output must match the manifest. Learned tensors stay in the original .bin.
"""
from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np

FOLDER = Path(__file__).resolve().parents[1] / 'assets' / 'vivid'
UP=b'/ups.0/ups.0.0/Conv_output_0'
END=b'/decoders.2/decoders.2.1/Add_1_output_0'

def var(n):
    assert n>=0
    return bytes([n]) if n<128 else bytes([128|(n&127)])+var(n>>7)

def readvar(s,i):
    v=0
    for shift in range(0,70,7):
        b=s[i];i+=1;v|=(b&127)<<shift
        if not b&128:return v,i
    raise ValueError('Invalid varint')

def unpack(s):
    i=0
    while i<len(s):
        a=i
        k,i=readvar(s,i)
        t=k&7
        if t==2:
            n,i=readvar(s,i); v=s[i:i+n]; i+=n
        elif t==0:v,i=readvar(s,i)
        else:
            n={1:8,5:4}[t];v=s[i:i+n];i+=n
        yield k>>3,v,s[a:i]
    if i!=len(s):raise ValueError('Truncated protobuf')

def field(i,x):
    if isinstance(x,int):return var(i*8)+var(x)
    return var(i*8+2)+var(len(x))+x

def values(s,k):return [v for i,v,_ in unpack(s) if i==k]

def node(op,inputs,output,**attr):
    data=b''.join(field(1,v) for v in inputs)+field(2,output)+field(3,b'jtl/'+output)+field(4,op.encode())
    for name,x in attr.items():
        data+=field(5,field(1,name.encode())+field(3,x)+field(20,2))
    return field(1,data)

def indices(name,items):
    a=np.array(items,dtype='<i8')
    return field(5,field(1,len(a))+field(2,7)+field(8,name)+field(9,a.tobytes()))

def change_output(msg,key):
    return field(1,b''.join(field(2,key) if i==2 else b for i,v,b in unpack(msg)))


def convert(model):
    # Only the decoder runs at batch size four. The skip features and
    # coordinates are shared. Average before both affine grid projections.
    graph=values(model,7)[0]
    end=END
    body=[];extra=[];hits=[]
    for key,msg,raw in unpack(graph):
        out=values(msg,2) if key==1 else []
        if out==[UP]:
            if values(msg,4)!=[b'Conv']:raise ValueError('Unexpected head')
            hits.append('begin')
            base=b'jtl_original'
            body.append(change_output(msg,base))
            phases=[base]
            # DepthToSpace CRD packs 64 features, each as [00,01,10,11].
            # Repeat with each possible flip of the two phase bits.
            for j in (1,2,3):
                idx=b'phase_index'+str(j).encode()
                extra.append(indices(idx,np.arange(256)^j))
                outname=b'phase'+str(j).encode()
                body.append(node('Gather',[base,idx],outname,axis=1))
                phases.append(outname)
            body.append(node('Concat',phases,UP,axis=0))
        elif out==[end]:
            hits.append('end')
            body.append(change_output(msg,b'four_phase_features'))
            extra.append(indices(b'phase_axis',[0]))
            body.append(node('ReduceMean',[b'four_phase_features',b'phase_axis'],end,keepdims=1))
        else:body.append(raw)
    if hits!=['begin','end']:raise ValueError(hits)
    converted=b''.join(body+extra)

    return b''.join(field(7,converted) if key==7 else raw for key,msg,raw in unpack(model))



def edge_atlas(model):
    # The 1.2 atlas interpolates two separable axes. A contour can bend
    # within a row, so the guides now read a shared per-pixel XY tensor.
    graph=values(model,7)[0]
    old=values(graph,1)
    if values(old[77],3)!=[b'prior_sampled']:
        raise ValueError('Unexpected atlas sampler')
    body=[]
    for name in (b'fine',b'prior'):
        attr=field(1,b'padding_mode')+field(4,b'border')+field(20,3)
        body.append(field(1,field(1,name+b'_grid')+field(1,b'guide_uv')+
                          field(2,name)+field(3,name+b'_edge')+field(4,b'GridSample')+field(5,attr)))
    for key,msg,raw in unpack(graph):
        if key==1 and msg in old[:78]:continue
        if key==5 and values(msg,8)[0].startswith((b'fine_',b'prior_')):continue
        if key==11 and values(msg,1)[0] in (b'uv_x',b'uv_y'):continue
        body.append(raw)
        if key==11 and values(msg,1)==[b'position']:
            body.append(field(11,field(1,b'guide_uv')+field(2,values(msg,2)[0])))
    return b''.join(field(7,b''.join(body)) if i==7 else raw for i,v,raw in unpack(model))


def controls_only(model):
    """Keep every four-phase control and inspection output. The application
    renders its own same-side result, so skip the separate graded_rgb branch."""
    graph = values(model,7)[0]
    used = {values(v,1)[0] for v in values(graph,12)} - {b'graded_rgb'}
    nodes = set()
    for n in reversed(values(graph,1)):
        if used.intersection(values(n,2)):
            nodes.add(n)
            used.update(values(n,1))
    def keep(k,v):
        if k==1:return v in nodes
        if k==5:return values(v,8)[0] in used
        if k in (12,13):return values(v,1)[0] in used
        return True
    body = b''.join(raw for k,v,raw in unpack(graph) if keep(k,v))
    return b''.join(field(7,body) if k==7 else raw for k,v,raw in unpack(model))


def prepare(folder=FOLDER):
    manifest=json.loads((folder/'model.json').read_text(encoding='utf-8'))
    ready={}
    for name,expected in {**manifest['four_phase'],**manifest['edge_sampling']}.items():
        path=folder/name
        model=path.read_bytes()
        digest=hashlib.sha256(model).hexdigest()
        if digest==expected:
            continue
        if digest!=manifest['models'][name]:
            raise ValueError(f'Unexpected original JTL Vivid graph: {name}')
        converted=edge_atlas(model) if name=="atlas.onnx" else convert(model)
        if hashlib.sha256(converted).hexdigest()!=expected:
            raise ValueError(f'Unexpected converted JTL Vivid graph: {name}')
        ready[path]=converted

    for name,expected in manifest['metering'].items():
        path=folder/name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==expected:
            continue
        parent=folder/name.replace('_control.onnx','.onnx')
        converted=controls_only(ready[parent] if parent in ready else parent.read_bytes())
        if hashlib.sha256(converted).hexdigest()!=expected:
            raise ValueError(f'Unexpected control graph: {name}')
        ready[path]=converted
    # Check all graphs before replacing any. Safe to resume after interruption.
    for path,model in ready.items():
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as stream:
            temp=Path(stream.name)
        try:
            temp.write_bytes(model)
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)
    return len(ready)


if __name__=='__main__':
    print('JTL Vivid graphs prepared:',prepare())
