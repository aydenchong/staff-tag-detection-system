"""Image-coordinate geometry and non-biometric appearance consistency."""
import math
import numpy as np


def bbox_area(b):
    return max(0.,b[2]-b[0])*max(0.,b[3]-b[1])


def iou(a,b):
    overlap=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    return overlap/max(1.,bbox_area(a)+bbox_area(b)-overlap)


def center(box):
    x1,y1,x2,y2=box
    return ((x1+x2)/2,(y1+y2)/2)


def diag(box):
    return math.hypot(box[2]-box[0],box[3]-box[1])


def clip_box(b,w,h):
    x1,y1,x2,y2=map(float,b)
    out=(max(0.,x1),max(0.,y1),min(w-1.,x2),min(h-1.,y2))
    if min(out[2]-out[0],out[3]-out[1])<8 or bbox_area(out)<100:
        return None
    return out


def appearance_descriptor(frame,box):
    """Cheap normalized BGR + luminance histograms from the inner body.

    An appearance consistency cue only: similar uniforms/backgrounds can
    produce the same descriptor. It is not biometric identification.
    """
    h,w=frame.shape[:2]
    x1,y1,x2,y2=box
    dx=.16*(x2-x1);dy=.16*(y2-y1)
    x1=max(0,round(x1+dx));x2=min(w,round(x2-dx))
    y1=max(0,round(y1+dy));y2=min(h,round(y2-dy))
    patch=frame[y1:y2,x1:x2]
    if patch.size<75 or patch.ndim!=3 or patch.shape[2]!=3:
        return None
    px=patch.reshape(-1,3).astype(np.int32)
    gray=(29*px[:,0]+150*px[:,1]+77*px[:,2])//256
    all_channels=(px[:,0],px[:,1],px[:,2],gray)
    hist=[]
    for c in all_channels:
        counts=np.bincount(c//32,minlength=8).astype(np.float32)
        hist.append(counts/max(1.,float(counts.sum())))
    return np.stack(hist)


def similarity(a,b):
    if a is None or b is None:
        return 0.
    intersections=np.minimum(a,b).sum(axis=1)
    return float(.15*intersections[:3].sum()+.55*intersections[3])
