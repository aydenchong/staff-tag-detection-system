"""Strict tag acceptance and independently validated Lucas-Kanade propagation."""
from dataclasses import dataclass
from types import SimpleNamespace
import csv
import math
import numpy as np


@dataclass(frozen=True)
class Anchor:
    frame: int
    timestamp: float
    x: float
    y: float
    combined: float
    appearance: float
    fusion: float
    support: float
    status: str


def read_anchors(path):
    result = {}
    required = {"frame", "timestamp", "center_x", "center_y", "combined_score",
                "template_score", "fusion_score", "person_support", "status"}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing CSV columns: {sorted(required-set(reader.fieldnames or []))}")
        for row in reader:
            a = Anchor(int(row["frame"]), float(row["timestamp"]),
                       float(row["center_x"]), float(row["center_y"]),
                       float(row["combined_score"]), float(row["template_score"]),
                       float(row["fusion_score"]), float(row["person_support"]),
                       row["status"])
            if a.frame in result:
                raise ValueError(f"Multiple top-1 records at frame {a.frame}. Use top1_comparison.csv.")
            if not all(math.isfinite(v) for v in (a.timestamp,a.x,a.y,a.combined,
                                                  a.appearance,a.fusion,a.support)):
                raise ValueError(f"Non-finite value at frame {a.frame}")
            result[a.frame] = a
    return result


def classify_anchor(a, brightness, args):
    # Intentionally heuristic and configurable; darkness is an uncertainty flag.
    if brightness < args.min_brightness:
        return None, "review_dark_frame"
    if (a.status == "person_supported_candidate" and a.support >= args.min_support
            and a.appearance >= args.min_appearance and a.fusion >= args.min_fusion):
        return "person_supported_candidate", "person_association"
    if a.combined >= args.min_visual and a.appearance >= args.min_appearance:
        return "visual_only_candidate", "high_visual_score_unconfirmed"
    return None, "review_low_score"


def ncc(a, b):
    if a is None or b is None or a.shape != b.shape:
        return None
    av, bv = a.astype(np.float32), b.astype(np.float32)
    av -= av.mean()
    bv -= bv.mean()
    denom = float(np.linalg.norm(av)*np.linalg.norm(bv))
    if denom < 1e-5:
        return None
    return float(np.clip(np.sum(av*bv)/denom,-1.0,1.0))


def patch_at(cv2, gray, x, y, radius):
    h,w=gray.shape
    # Do not extrapolate or pad at image edges.
    if x-radius<0 or y-radius<0 or x+radius>=w or y+radius>=h:
        return None
    side=2*radius+1
    return cv2.getRectSubPix(gray,(side,side),(float(x),float(y)))


def seed_track(cv2, gray, anchor, kind, args):
    x,y=anchor.x,anchor.y
    patch=patch_at(cv2,gray,x,y,args.patch_radius)
    if patch is None or float(patch.std()) < args.min_texture:
        return None,"anchor_patch_untrackable"
    h,w=gray.shape
    r=args.feature_radius
    x1,x2=max(0,round(x)-r),min(w,round(x)+r+1)
    y1,y2=max(0,round(y)-r),min(h,round(y)+r+1)
    if x2-x1<5 or y2-y1<5:
        return None,"anchor_roi_too_small"
    try:
        pts=cv2.goodFeaturesToTrack(gray[y1:y2,x1:x2],maxCorners=24,
                                   qualityLevel=.01,minDistance=3,blockSize=3)
    except cv2.error:
        return None,"feature_detection_failed"
    if pts is None or len(pts)<args.min_points:
        return None,"not_enough_anchor_features"
    pts=pts.astype(np.float32)
    pts[:,:,0]+=x1
    pts[:,:,1]+=y1
    return {"anchor":anchor,"kind":kind,"x":float(x),"y":float(y),"points":pts,
            "anchor_patch":patch.copy(),"last_patch":patch.copy()},"seed_ok"


def track_step(cv2, prev, gray, track, args):
    old=track["points"]
    params=dict(winSize=(21,21),maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,20,.03))
    try:
        new, forward, _=cv2.calcOpticalFlowPyrLK(prev,gray,old,None,**params)
        if new is None or forward is None:
            return None,"flow_forward_failed",{}
        valid=(forward.reshape(-1)>0)&np.isfinite(new.reshape(-1,2)).all(axis=1)
        if int(valid.sum()) < args.min_points:
            return None,"flow_forward_failed",{}
        old_ok=old[valid]
        new_ok=new[valid]
        back, backward, _=cv2.calcOpticalFlowPyrLK(gray,prev,new_ok,None,**params)
    except cv2.error:
        return None,"optical_flow_error",{}
    if back is None or backward is None:
        return None,"flow_backward_failed",{}
    o,n,b=old_ok.reshape(-1,2),new_ok.reshape(-1,2),back.reshape(-1,2)
    fb=np.linalg.norm(b-o,axis=1)
    valid=(backward.reshape(-1)>0)&np.isfinite(fb)&(fb<=args.max_fb)
    h,w=gray.shape
    valid&=(n[:,0]>=0)&(n[:,0]<w)&(n[:,1]>=0)&(n[:,1]<h)
    if int(valid.sum())<args.min_points:
        return None,"forward_backward_check_failed",{}
    motion=n[valid]-o[valid]
    median=np.median(motion,axis=0)
    coherent=np.linalg.norm(motion-median,axis=1)<=args.max_residual
    if int(coherent.sum())<args.min_points:
        return None,"inconsistent_feature_motion",{}
    median=np.median(motion[coherent],axis=0)
    if float(np.linalg.norm(median))>args.max_step:
        return None,"motion_jump",{}
    x,y=track["x"]+float(median[0]),track["y"]+float(median[1])
    patch=patch_at(cv2,gray,x,y,args.patch_radius)
    if patch is None or float(patch.std())<args.min_texture:
        return None,"patch_untrackable",{}
    step_ncc=ncc(track["last_patch"],patch)
    anchor_ncc=ncc(track["anchor_patch"],patch)
    quality={"flow_points":int(coherent.sum()),
             "flow_fb_error":float(np.median(fb[valid][coherent])),
             "step_ncc":step_ncc,"anchor_ncc":anchor_ncc}
    if step_ncc is None or step_ncc<args.min_step_ncc:
        return None,"step_appearance_changed",quality
    if anchor_ncc is None or anchor_ncc<args.min_anchor_ncc:
        return None,"anchor_appearance_changed",quality
    out=dict(track)
    out.update(x=x,y=y,points=n[valid][coherent].reshape(-1,1,2).astype(np.float32),
               last_patch=patch.copy())
    return out,"flow_validated",quality


POLICY = SimpleNamespace(min_brightness=35., min_support=.50, min_appearance=.80, min_fusion=.70, min_visual=.85)

def strict_eligible(anchor, brightness):
    return classify_anchor(anchor, brightness, POLICY)[0] is not None
