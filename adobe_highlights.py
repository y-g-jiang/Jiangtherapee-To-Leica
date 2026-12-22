"""Adobe Linear DNG recovery shared by the two 35 mm routes and the standalone editor."""
import numpy as np
import sensor
import capture


def recover(image, matrix, cancelled=lambda:False):
    """Recover once in the fixed camera basis. Never white-balance the RAW.

    When two channels clip, one independent measurement cannot constrain
    chromaticity. Regularize extreme extrapolations in the camera's fixed
    neutral coordinates in proportion to the second channel's loss and
    saturation of the proposed colour. This prior cannot infer a lamp's
    actual spectrum. The measured samples set hard lower bounds.
    """
    if image.max()<=.970: return image
    out=image.copy()
    sites=capture.loss(image)
    sensor.spectral_recover(out,np.ones(3,'f'),sites,matrix,cancelled)
    np.maximum(out,image,out=out)
    scale=sensor.recovery_coordinates(matrix)
    for y in range(0,len(out),128):
        if cancelled():raise InterruptedError('已取消')
        rows=slice(y,y+128)
        lost=sites[rows]
        mask=(lost>0).sum(axis=2)>=2
        if not mask.any():continue
        weights=lost[mask].astype('f')/255
        source=image[rows][mask]
        proposal=out[rows][mask]
        # Scale-free chromaticity of the proposal in neutral coordinates.
        z=proposal*scale
        value=z.max(axis=1,keepdims=True)
        direction=z/np.maximum(value,1.e-7)
        # The second lost channel removes the final measured colour ratio.
        uncertainty=np.sort(weights,axis=1)[:,1:2]
        projected=source*scale
        strength=uncertainty*(1.-direction.min(axis=1,keepdims=True))
        direction+=(1.-direction)*strength
        magnitude=(projected/np.maximum(direction,1.e-7)).max(axis=1,keepdims=True)
        bounded=np.maximum(source,direction*magnitude/scale)
        out[rows][mask]=np.maximum(source,proposal+(bounded-proposal)*weights*uncertainty)
    return out
