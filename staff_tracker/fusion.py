"""Soft COCO-person support for coarse-to-fine tag candidates."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    frame: int
    timestamp: float
    x: float
    y: float
    appearance: float
    motion: float
    combined: float


@dataclass(frozen=True)
class Person:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def spatial_support(c: Candidate, p: Person, margin: float):
    """Soft outside-box distance normalized by person dimensions.

    1.0 geometrically inside the box; gradually decreases beyond its edge.
    No positive support beyond the expanded box; confidence gently modulates it.
    """
    w, h = max(1.0, p.x2-p.x1), max(1.0, p.y2-p.y1)
    dx = max(p.x1-c.x, 0.0, c.x-p.x2)
    dy = max(p.y1-c.y, 0.0, c.y-p.y2)
    # A minimum 14-pixel tolerance helps small and partially clipped persons.
    distance = math.hypot(dx/max(14.0, margin*w), dy/max(14.0, margin*h))
    proximity = clamp(1.0-distance)
    support = proximity*(0.75+0.25*clamp(p.confidence))
    relation = "inside" if dx == 0 and dy == 0 else ("near" if proximity > 0 else "outside")
    return support, relation


def fuse(c: Candidate, persons: list[Person], margin=0.35, person_weight=0.25,
         static_rescue=0.50):
    best_support, relation, person_id = 0.0, "no_person" if not persons else "outside", None
    for i, person in enumerate(persons):
        support, location = spatial_support(c, person, margin)
        if support > best_support:
            best_support, relation, person_id = support, location, i
    appearance, combined = clamp(c.appearance), clamp(c.combined)
    # Person evidence can partly rescue a visually good static candidate.
    # A motion score of zero is not an automatic exclusion.
    visual = combined + static_rescue*best_support*max(0.0, appearance-combined)
    # If detector missed all persons, preserve visual ranking and flag uncertainty.
    score = ((1.0-person_weight)*visual+person_weight*best_support) if persons else combined
    if not persons:
        status = "review_no_person"
    elif best_support >= 0.50 and appearance >= 0.80 and score >= 0.70:
        status = "person_supported_candidate"
    elif best_support > 0:
        status = "review_weak_candidate"
    else:
        status = "review_no_association"
    return {"candidate": c, "person_support": best_support, "relation": relation,
            "person_index": person_id, "adjusted_visual": visual, "fusion_score": score,
            "status": status}


def rank_fusion(candidates, persons, args):
    return sorted([fuse(c, persons, args.margin, args.person_weight, args.static_rescue)
                   for c in candidates],
                  key=lambda r: (r["fusion_score"], r["candidate"].combined,
                                 r["candidate"].appearance), reverse=True)


def detect_persons(model, frame, args):
    # COCO person class = 0. No identification or face recognition.
    result = model.predict(source=frame, classes=[0], conf=args.person_conf,
                           imgsz=args.imgsz, device=args.device, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    confidence = result.boxes.conf.cpu().numpy()
    return [Person(*map(float, box), float(conf)) for box, conf in zip(boxes, confidence)]


def make_row(idx, fps, candidate, result, rank, baseline, persons, elapsed):
    return {"frame":idx,"timestamp":idx/fps,"rank":rank,"center_x":candidate.x,
            "center_y":candidate.y,"template_score":candidate.appearance,
            "motion_score":candidate.motion,"combined_score":candidate.combined,
            "adjusted_visual":result["adjusted_visual"],"person_support":result["person_support"],
            "relation":result["relation"],"person_index":result["person_index"],
            "fusion_score":result["fusion_score"],"status":result["status"],
            "persons":len(persons),"baseline_x":baseline.x,"baseline_y":baseline.y,
            "baseline_combined":baseline.combined,"person_inference_seconds":elapsed}
