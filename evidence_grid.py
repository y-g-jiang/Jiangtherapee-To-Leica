import cv2
import numpy as np

def preview_evidence(cells,size):
    if cells is None:return None
    return cv2.resize(cells,size,interpolation=cv2.INTER_AREA if size[0]<=cells.shape[1] and size[1]<=cells.shape[0] else cv2.INTER_LINEAR)


def tile_evidence(cells,width,height,left,top,right,bottom):
    if cells is None:return None
    if cells.shape==(height,width):return cells[top:bottom,left:right]
    def axis(first,last,source,target):
        coord=np.clip((np.arange(first,last,dtype='f')+.5)*(source/target)-.5,0,source-1)
        lower=coord.astype(np.int32)
        return lower,np.minimum(lower+1,source-1),coord-lower.astype('f')
    col,next_col,frac_x=axis(left,right,cells.shape[1],width)
    row,next_row,frac_y=axis(top,bottom,cells.shape[0],height)
    def horizontal(rows):return cells[rows[:,None],col]*(1-frac_x)+cells[rows[:,None],next_col]*frac_x
    return horizontal(row)*(1-frac_y[:,None])+horizontal(next_row)*frac_y[:,None]
