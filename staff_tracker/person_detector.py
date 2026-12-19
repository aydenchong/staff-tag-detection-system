"""Overhead person detector, tag-centered ROI fallback and exact association."""
import math
import time
from . import geometry as bodyflow


def contains(pt, b):
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def inset(pt, b):
    """Normalized distance from the nearest edge; zero is on the boundary."""
    if not contains(pt, b):
        return -1.
    x, y = pt
    return min((x-b[0])/max(1., b[2]-b[0]), (b[2]-x)/max(1., b[2]-b[0]),
               (y-b[1])/max(1., b[3]-b[1]), (b[3]-y)/max(1., b[3]-b[1]))


def hit_list(anchor, people):
    return [p for p in people if contains((anchor.x, anchor.y), p["box"])]


def crop_square(pt, width, height, side):
    n = min(side, width, height)
    x, y = pt
    x0 = max(0, min(width-n, round(x-n/2)))
    y0 = max(0, min(height-n, round(y-n/2)))
    return x0, y0, n


def valid_person(box, confidence, width, height, source):
    x1, y1, x2, y2 = map(float, box)
    if not all(math.isfinite(v) for v in (x1,y1,x2,y2,confidence)):
        return None
    b = (max(0.,x1), max(0.,y1), min(float(width-1),x2), min(float(height-1),y2))
    if b[2]-b[0] < 10 or b[3]-b[1] < 10 or bodyflow.bbox_area(b) < 180:
        return None
    return {"box": b, "confidence": float(confidence), "source": source}


def build_detector(args):
    from ultralytics import YOLO
    if not args.weights.is_file():
        raise FileNotFoundError(f"Top-View weights not found: {args.weights}")
    model = YOLO(str(args.weights))
    names = model.names
    if not isinstance(names, dict):
        names = dict(enumerate(names))
    classes = [int(k) for k,v in names.items()
               if str(v).strip().lower() in {"persona","personas","person","people","human","pedestrian"}]
    if model.task != "detect" or not classes:
        raise RuntimeError(f"Expected person detection model, got {model.task}, {names}")
    print(f"Top-View model: {args.weights} | class names: {names} | selected classes: {classes}")

    def predict(img, imgsz, confidence, source):
        h,w = img.shape[:2]
        result = model.predict(source=img, classes=classes, imgsz=imgsz, conf=confidence,
                               device=args.device, verbose=False, max_det=300)[0]
        if result.boxes is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        out = [valid_person(b,c,w,h,source) for b,c in zip(boxes,scores)]
        return [p for p in out if p is not None]
    return predict


def search_roi(frame, anchor, predict, args):
    h,w = frame.shape[:2]
    x0,y0,n = crop_square((anchor.x,anchor.y),w,h,args.roi_size)
    crop = frame[y0:y0+n,x0:x0+n]
    local = predict(crop,args.roi_imgsz,args.roi_conf,"tag_roi")
    results = []
    for p in local:
        x1,y1,x2,y2 = p["box"]
        # A crop-edge truncation is unreliable if it is NOT a source-image edge.
        # The physical camera edge is allowed.
        if ((x1<=2 and x0>0) or (y1<=2 and y0>0) or
            (x2>=n-3 and x0+n<w) or (y2>=n-3 and y0+n<h)):
            continue
        mapped = valid_person((x1+x0,y1+y0,x2+x0,y2+y0),
                              p["confidence"],w,h,"tag_roi")
        if mapped is not None:
            results.append(mapped)
    return results, (x0,y0,n)


def choose_person(anchor, global_people, roi_people=None):
    """Only exact containment; never pick the nearest person to an outside tag.

    A global unique containment remains the default. If it misses, a single
    containing ROI detection is eligible. Ambiguous global bodies can be
    resolved only if a unique ROI matches exactly one of them geometrically.
    """
    g = hit_list(anchor,global_people)
    if len(g)==1:
        return g[0],len(g),0,"global_contains_tag"
    if roi_people is None:
        return None,len(g),0,"roi_not_yet_searched"
    r = hit_list(anchor,roi_people)
    if len(r)==1:
        if not g:
            return r[0],0,1,"roi_contains_tag"
        agreeing = [p for p in g if bodyflow.iou(p["box"],r[0]["box"])>=.35]
        if len(agreeing)==1:
            return r[0],len(g),1,"roi_resolves_global_ambiguity"
    return None,len(g),len(r),(
        "ambiguous_persons" if len(g)>1 or len(r)>1 else "tag_outside_persons")


def associate(frame, anchor, global_people, predict, args, allow_roi=True):
    p,ng,nr,reason = choose_person(anchor,global_people)
    roi_box=None
    roi_time=0.
    if p is None and allow_roi:
        t=time.perf_counter()
        people,roi_box=search_roi(frame,anchor,predict,args)
        roi_time=time.perf_counter()-t
        p,ng,nr,reason=choose_person(anchor,global_people,people)
    return p,ng,nr,reason,roi_box,roi_time


def strong_pair(anchor, person, args):
    # Low person confidence is accepted for direct *candidate* output; a
    # strong starting anchor for continued body flow needs more evidence.
    return (anchor.combined>=args.strong_tag_score and
            anchor.appearance>=args.strong_tag_appearance and
            person["confidence"]>=args.strong_person_conf and
            inset((anchor.x,anchor.y),person["box"])>=args.strong_inset)
