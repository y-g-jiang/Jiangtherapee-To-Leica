"""Decode the single-plane JCam JPEG XL DNG layout unsupported by bundled LibRaw."""
from types import SimpleNamespace
import numpy as np
import tifffile
from linear_dng import geometry, values, working_matrix, fixed_matrix


def read(path, *, spectral=False):
    with tifffile.TiffFile(path) as dng:
        p=dng.pages[0]
        tags=p.tags
        if p.photometric!=32803 or p.samplesperpixel!=1 or p.compression!=52546:
            return None
        if not (p.dtype==np.uint16 and tuple(tags[33421].value)==(2,2) and
                bytes(tags[50710].value)==bytes([0,1,2]) and
                tuple(values(tags,50718,[1,1]))==(1.,1.) and
                not any(t in tags for t in (50712,50715,50716,51008))):
            raise ValueError('暂不支持这种 JPEG XL DNG 标定方式')
        active,(top,left,h,w)=geometry(p)
        a,b,c,d=active
        pattern=np.array(list(tags[33422].value)).reshape(2,2)
        if sorted(pattern.flat)!=[0,1,1,2] or (pattern[0,0]==1)!=(pattern[1,1]==1):
            raise ValueError('无法识别 JPEG XL DNG 色阵')
        # The two greens keep separate black levels, as in the LibRaw path.
        i,j=np.argwhere(pattern==1)[1]
        pattern[i,j]=3
        black=values(tags,50714,[0])
        if black.size not in (1,4):
            raise ValueError('无法识别 JPEG XL DNG 黑电平')
        levels=np.empty(4)
        levels[pattern.ravel()]=np.broadcast_to(black,(4,))
        if spectral:
            basis=dict(working_basis=fixed_matrix(tags,baseline=False))
        else:
            matrix,wb=working_matrix(tags)
            basis=dict(camera_whitebalance=[*wb,1.],color_matrix=matrix/wb[None,:])
        flip={1:0,2:1,3:3,4:2,5:4,6:6,7:7,8:5}[int(values(tags,274,1)[0])]
        sizes=SimpleNamespace(height=c-a,width=d-b,iheight=c-a,iwidth=d-b,top_margin=a,
                              left_margin=b,flip=flip,pixel_aspect=1.)
        raw=p.asarray(maxworkers=4)[a:c,b:d]
        return SimpleNamespace(path=path,raw_image_visible=raw,raw_pattern=pattern,color_desc=b'RGBG',
                               raw_color=lambda y,x:pattern[(y-a)%2,(x-b)%2],sizes=sizes,
                               visible_crop=(left,top,w,h),**basis,
                               black_level_per_channel=levels,white_level=int(values(tags,50717)[0]),
                               camera_white_level_per_channel=None)
