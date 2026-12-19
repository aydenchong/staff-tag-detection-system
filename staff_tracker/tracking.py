"""Detector-led staff continuity, conservative motion/appearance gates and offline interpolation."""
import math
import time
from collections import Counter
from types import SimpleNamespace
import numpy as np
from . import tag_flow as tagflow
from . import geometry as geo
from . import geometry as anti
from . import person_detector as base
from .io_utils import write_csv, write_json
from . import reid

DIRECT = "staff_body_direct_candidate"
REVIEW = "staff_body_direct_review"
REDETECTED = "staff_body_redetected"
INTERPOLATED = "staff_body_interpolated"
ACTIVE = {DIRECT, REVIEW, REDETECTED, INTERPOLATED}
BOX_KEYS = ("body_x1", "body_y1", "body_x2", "body_y2")

def shift(box,velocity,dt):
    dx,dy=np.asarray(velocity)*dt
    return (float(box[0]+dx),float(box[1]+dy),float(box[2]+dx),float(box[3]+dy))


def predicted_box(track,idx,w,h):
    return anti.clip_box(shift(track["box"],track["velocity"],idx-track["last_obs"]),w,h)


def cap_velocity(v,max_speed):
    v=np.asarray(v,dtype=float);speed=float(np.linalg.norm(v))
    return v*min(1.,max_speed/max(speed,1e-6))


def start_track(frame,anchor,p,idx,hid,confirmed,hits,previous,args,encoder=None):
    box=p["box"]
    desc=anti.appearance_descriptor(frame,box)
    if desc is None:return None
    velocity=np.zeros(2,dtype=float)
    if previous is not None and idx>previous["last_obs"]:
        measured=(np.asarray(anti.center(box))-np.asarray(anti.center(previous["box"])))/(idx-previous["last_obs"])
        velocity=cap_velocity(.65*measured+.35*previous["velocity"],args.max_speed)
    gallery = reid.add_anchor(previous.get("gallery", []) if previous else [], encoder.encode(frame,box)) if encoder is not None else []
    return dict(id=hid,box=box,velocity=velocity,anchor_desc=desc,last_obs=idx,gallery=gallery,last_attempt=idx,
                last_direct=idx,confirmed=confirmed,hits=hits,
                tag_uv=((anchor.x-box[0])/max(1.,box[2]-box[0]),
                        (anchor.y-box[1])/max(1.,box[3]-box[1])))


def projected_tag(track,box):
    u,v=track["tag_uv"]
    return box[0]+u*(box[2]-box[0]),box[1]+v*(box[3]-box[1])


def independent_hint(track,tag_track,pred):
    # Only a live Exp22 optical-flow estimate of THIS direct anchor can help
    # association. A hint that is far from the predicted body is ignored as
    # unreliable: it cannot start or transfer a staff track.
    if tag_track is None or tag_track["anchor"].frame!=track["last_direct"] or pred is None:
        return None
    point=(float(tag_track["x"]),float(tag_track["y"]))
    return point if math.dist(point,projected_tag(track,pred))<=max(22.,.75*anti.diag(pred)) else None


def evidence(track,pred,person,frame,idx,args,hint=None,encoder=None):
    if pred is None:return None
    box=person["box"]
    s1=geo.bbox_area(pred);s2=geo.bbox_area(box)
    if min(s1,s2)<=0 or max(s1,s2)/min(s1,s2)>2.7:return None
    distance=math.dist(anti.center(pred),anti.center(box))
    gap=max(1,idx-track["last_obs"])
    diagonal=max(anti.diag(pred),anti.diag(box))
    # Motion can cover a sizeable fraction of body length in 3 frames.
    # A low IoU is allowed only within this bounded center-motion gate.
    gate=max(18.,.60*diagonal)+min(25.,5.*gap)
    if distance>gate:return None
    app=anti.similarity(track["anchor_desc"],anti.appearance_descriptor(frame,box))
    overlap=geo.iou(pred,box)
    cosine = reid.gallery_similarity(track.get("gallery", []), encoder.encode(frame,box)) if encoder is not None else None
    # Deep mismatch vetoes a visually similar distractor. Strong deep matches
    # can rescue moderate histogram changes, but never override geometry.
    if cosine is not None and cosine < args.reid_min_similarity: return None
    strong_deep = cosine is not None and cosine >= args.reid_strong_similarity
    if app < args.min_body_appearance and not (strong_deep and app >= .45): return None
    if overlap < .08 and app < args.min_body_appearance+.08 and not strong_deep: return None
    if hint is not None:
        # An estimated tag is NOT a new tag observation: it can only constrain
        # continuing a previously established body hypothesis.
        pad=5.
        if not base.contains(hint,(box[0]-pad,box[1]-pad,box[2]+pad,box[3]+pad)):
            return None
    score=reid.blend_score(app,cosine,max(0.,1.-distance/gate),overlap)
    return dict(person=person,score=score,appearance=app,distance=distance,overlap=overlap,reid_similarity=cosine)


def choose_match(track,pred,people,frame,idx,args,hint=None,encoder=None):
    matches=[m for p in people if (m:=evidence(track,pred,p,frame,idx,args,hint,encoder)) is not None]
    matches.sort(key=lambda m:m["score"],reverse=True)
    if not matches:return None,"no_consistent_person"
    if len(matches)>1 and matches[0]["score"]-matches[1]["score"]<args.ambiguity_margin:
        return None,"ambiguous_person_match"
    return matches[0],"person_reidentified_locally"


def update_observation(track,person,idx,args):
    # Re-detection refreshes motion and the measured body rectangle only.
    # It does NOT renew the last direct tag age or appearance reference.
    box=person["box"]
    dt=max(1,idx-track["last_obs"])
    measured=(np.asarray(anti.center(box))-np.asarray(anti.center(track["box"])))/dt
    velocity=cap_velocity(.70*measured+.30*track["velocity"],args.max_speed)
    return dict(track,box=box,last_obs=idx,velocity=velocity)


def local_detect(frame,track,pred,predict,idx,args,hint,encoder=None):
    x,y=anti.center(pred)
    # The tag-flow hint can shift the search window toward the moving staff
    # member, but cannot by itself choose a new body.
    if hint is not None:
        px,py=projected_tag(track,pred)
        x+=.6*(hint[0]-px);y+=.6*(hint[1]-py)
    side=max(args.roi_size,math.ceil(2.0*max(pred[2]-pred[0],pred[3]-pred[1])))
    local_args=SimpleNamespace(roi_size=side,roi_imgsz=args.roi_imgsz,roi_conf=args.roi_conf)
    t=time.perf_counter()
    people,roi=base.search_roi(frame,SimpleNamespace(x=x,y=y),predict,local_args)
    match,reason=choose_match(track,pred,people,frame,idx,args,hint,encoder)
    return match,reason,roi,time.perf_counter()-t


def expired(track,idx,fps,args):
    age=(idx-track["last_direct"])/fps
    limit=args.max_tag_gap if track["confirmed"] else args.tentative_gap
    return age>limit+1e-9


def observation_into(row,box,hid,confirmed,state,source,anchor,confidence):
    row.update(staff_state=state,hypothesis_id=hid,body_anchor_frame=anchor,
               person_source=source,person_confidence=confidence,
               body_confirmed=int(confirmed))
    row.update(zip(BOX_KEYS,box))


def interpolate(records,max_gap):
    """Offline fill only between adjacent observed body boxes of the SAME
    hypothesis, and at most max_gap source frames. Never extrapolate past
    last body detection or across a loss/conflict/dark frame.
    """
    left=None
    filled=0
    for row in records:
        if row["released_track_id"] is not None:
            left=None
        if row["staff_state"] not in {DIRECT,REVIEW,REDETECTED}:
            continue
        right=row
        if left is not None and left["hypothesis_id"]==right["hypothesis_id"]:
            gap=right["frame"]-left["frame"]
            if 1<gap<=max_gap:
                block=records[left["frame"]+1:right["frame"]]
                if all(r["staff_state"]=="unknown" and r["released_track_id"] is None and not r["dark_frame"] for r in block):
                    a=np.array([left[k] for k in BOX_KEYS]);b=np.array([right[k] for k in BOX_KEYS])
                    # Only carry stronger status if both endpoints support it.
                    confirmed=bool(left["body_confirmed"] and right["body_confirmed"])
                    for r in block:
                        t=(r["frame"]-left["frame"])/gap
                        box=(1-t)*a+t*b
                        observation_into(r,tuple(box),left["hypothesis_id"],confirmed,INTERPOLATED,
                                         "offline_same_track_interpolation",left["body_anchor_frame"],None)
                        r["association_reason"]="interpolated_between_validated_body_observations"
                        filled+=1
        left=right
    return filled


def intervals(rows,fps):
    result=[];current=None
    for r in rows:
        state=r["staff_state"]
        if state not in ACTIVE:
            if current is not None:result.append(current);current=None
            continue
        if current is None or current["hypothesis_id"]!=r["hypothesis_id"] or r["frame"]!=current["end_frame"]+1:
            if current is not None:result.append(current)
            current=dict(hypothesis_id=r["hypothesis_id"],start_frame=r["frame"],end_frame=r["frame"],
                         start_seconds=r["frame"]/fps,end_seconds_exclusive=(r["frame"]+1)/fps,duration_seconds=1/fps,
                         direct_tag_frames=0,review_frames=0,body_redetected_frames=0,interpolated_frames=0,
                         status="unverified_staff_candidate_interval")
        current["end_frame"]=r["frame"];current["end_seconds_exclusive"]=(r["frame"]+1)/fps
        current["duration_seconds"]=(r["frame"]-current["start_frame"]+1)/fps
        current[{DIRECT:"direct_tag_frames",REVIEW:"review_frames",REDETECTED:"body_redetected_frames",
                 INTERPOLATED:"interpolated_frames"}[state]]+=1
    if current is not None:result.append(current)
    return result


def verify_samples(samples, anchors):
    """Assert that body tracking does not add, remove, or move direct tag candidates."""
    by_id = {int(r["frame"]): r for r in samples}
    if len(samples) != len(anchors) or set(by_id) != set(anchors):
        raise RuntimeError("Incomplete tag sample coverage")
    for i, r in by_id.items():
        actual = bool(r["tag_candidate"])
        if actual != bool(r["strict_tag_eligible"]):
            raise RuntimeError(f"Tag policy changed at frame {i}")
        if actual and (abs(r["tag_x"]-anchors[i].x)>1e-6 or abs(r["tag_y"]-anchors[i].y)>1e-6):
            raise RuntimeError(f"Direct tag coordinates changed at frame {i}")
        if r["direct_associated"] and not actual:
            raise RuntimeError(f"Body association without eligible tag at frame {i}")

def track_video(video, anchors, output, args):
    """Process original frames once; return complete frame states and save diagnostics."""
    if not anchors:
        raise ValueError("No sampled tag candidates to track")
    import cv2
    cv2.setNumThreads(args.threads)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise RuntimeError("Cannot open video")
    t0=time.perf_counter()
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(fps,count,w,h)<=0:raise RuntimeError("Invalid video metadata")
        for a in anchors.values():
            if not 0<=a.frame<count or abs(a.timestamp-a.frame/fps)>.06 or not(0<=a.x<w and 0<=a.y<h):
                raise RuntimeError(f"Video/CSV mismatch at frame {a.frame}")
        spacing=max(1,math.ceil(args.recheck_seconds*fps-1e-9))
        print(f"Tracking | {count} source frames | {len(anchors)} tag samples | {fps:.2f} FPS")
        print(f"Body redetection every {spacing} source frames when active | confirmed cap {args.max_tag_gap:.2f}s | tentative cap {args.tentative_gap:.2f}s")
        print("Strict direct-tag policy; independent tag flow and body interpolation.")
        output.mkdir(parents=True,exist_ok=True)
        predict=base.build_detector(args)
        encoder = reid.ReIDEncoder(args.reid_model,args.threads) if args.reid else None
        if encoder is not None: print("ReID enabled: OSNet retail-0288, CPU, tag-anchored gallery",flush=True)
        tf=SimpleNamespace(patch_radius=9,feature_radius=16,min_texture=6.,min_points=3,max_fb=1.5,
                           max_residual=3.,max_step=35.,min_step_ncc=.55,min_anchor_ncc=.38)
        track=None;tag_track=None;prev=None;hid=0;records=[];samples=[];events=[]
        for idx in range(count):
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode source frame {idx}")
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY);bright=float(gray.mean())
            row=dict(frame=idx,timestamp=idx/fps,tag_state="unknown",tag_x=None,tag_y=None,tag_source_frame=None,
                     tag_input="",tag_score=None,tag_appearance=None,staff_state="unknown",hypothesis_id=None,
                     body_x1=None,body_y1=None,body_x2=None,body_y2=None,person_source="",person_confidence=None,
                     association_reason="no_active_track",body_anchor_frame=None,body_confirmed=0,
                     recheck_called=0,recheck_seconds=0.,recheck_reason="",body_appearance=None,reid_similarity=None,
                     released_track_id=None,dark_frame=int(bright<35))
            def drop(reason):
                nonlocal track
                if track is not None:
                    row["released_track_id"]=track["id"]
                    events.append(dict(frame=idx,timestamp=idx/fps,hypothesis_id=track["id"],event="lost",reason=reason))
                track=None;row["association_reason"]=reason
            if bright<35:
                tag_track=None;drop("dark_frame")
            elif tag_track is not None:
                if (idx-tag_track["anchor"].frame)/fps>.52 or prev is None:tag_track=None
                else:tag_track,_,_=tagflow.track_step(cv2,prev,gray,tag_track,tf)
            if track is not None and expired(track,idx,fps,args):drop("expired_without_direct_tag")
            pred=predicted_box(track,idx,w,h) if track is not None else None
            if track is not None and pred is None:drop("predicted_body_exited_frame")
            hint=independent_hint(track,tag_track,pred) if track is not None else None
            if tag_track is not None:
                a=tag_track["anchor"]
                row.update(tag_state="tag_flow_estimate",tag_x=tag_track["x"],tag_y=tag_track["y"],
                           tag_source_frame=a.frame,tag_input=tag_track["kind"],tag_score=a.combined,tag_appearance=a.appearance)
            direct=None;confirmed=False;direct_hits=0
            if idx in anchors:
                a=anchors[idx];eligible=tagflow.strict_eligible(a,bright)
                tag_track=None
                row.update(tag_state="unknown",tag_x=None,tag_y=None,tag_source_frame=None,tag_input="",tag_score=None,tag_appearance=None)
                why="low_tag_score_or_dark";detected=None;people=[];ng=nr=0;gt=rt=0.;roi_calls=0
                if eligible:
                    row.update(tag_state="direct_visual_review",tag_x=a.x,tag_y=a.y,tag_source_frame=idx,
                               tag_input="strict_template_fusion",tag_score=a.combined,tag_appearance=a.appearance)
                    tag_track,_=tagflow.seed_track(cv2,gray,a,"strict_template_fusion",tf)
                    t=time.perf_counter()
                    people=predict(frame,args.imgsz,args.person_conf,"global")
                    gt=time.perf_counter()-t
                    detected,ng,nr,why,roi,rt=base.associate(frame,a,people,predict,args)
                    roi_calls=int(roi is not None)
                    if detected is not None:
                        same=track is not None and evidence(track,pred,detected,frame,idx,args,None,encoder) is not None
                        strong=base.strong_pair(a,detected,args) and not args.require_two
                        # Weak conflicting observations must not steal an active
                        # confirmed path. A strong direct anchor may begin fresh.
                        if track is not None and not same and track["confirmed"] and not strong:
                            why="weak_conflicting_tag_does_not_steal_track"
                        else:
                            if track is not None and not same:drop("new_direct_hypothesis")
                            direct_hits=track["hits"]+1 if same and track is not None else 1
                            confirmed=bool(same and track is not None and track["confirmed"]) or direct_hits>=2 or strong
                            if same and track is not None:current_id=track["id"]
                            else:
                                hid+=1;current_id=hid
                                events.append(dict(frame=idx,timestamp=idx/fps,hypothesis_id=current_id,
                                                   event="new_direct_hypothesis",reason=why))
                            prior=track if same else None
                            track=start_track(frame,a,detected,idx,current_id,confirmed,direct_hits,prior,args,encoder)
                            direct=detected
                            observation_into(row,detected["box"],current_id,confirmed,DIRECT if confirmed else REVIEW,
                                             detected["source"],idx,detected["confidence"])
                            row["tag_state"]="direct_associated_candidate"
                row["association_reason"]=why
                samples.append(dict(frame=idx,timestamp=idx/fps,original_x=a.x,original_y=a.y,
                    original_score=a.combined,original_appearance=a.appearance,strict_tag_eligible=int(eligible),
                    tag_candidate=int(eligible),tag_x=row["tag_x"],tag_y=row["tag_y"],tag_score=row["tag_score"],
                    tag_appearance=row["tag_appearance"],tag_input=row["tag_input"],global_persons=len(people),
                    global_hits=ng,roi_hits=nr,roi_calls=roi_calls,direct_associated=int(direct is not None),
                    confirmed=int(direct is not None and confirmed),consecutive_hits=direct_hits,
                    person_confidence=direct["confidence"] if direct else None,
                    person_source=direct["source"] if direct else None,
                    tag_inset=base.inset((a.x,a.y),direct["box"]) if direct else None,
                    reason=why,global_seconds=gt,roi_seconds=rt))
                if eligible:print(f"Frame {idx:4d} | {idx/fps:6.2f}s | {why} | tag-body={int(direct is not None)}",flush=True)
            # Re-detect at most one ROI per due tracking frame; never rely on
            # stale LK points. No candidate is rendered yet between observations.
            if direct is None and track is not None and idx-max(track["last_obs"],track.get("last_attempt",track["last_obs"]))>=spacing:
                pred=predicted_box(track,idx,w,h)
                if pred is None:drop("predicted_body_exited_frame")
                else:
                    row["recheck_called"]=1
                    track["last_attempt"]=idx
                    match,why,roi,elapsed=local_detect(frame,track,pred,predict,idx,args,hint,encoder)
                    row.update(recheck_seconds=elapsed,recheck_reason=why)
                    if match is None:
                        # confirmed tracks only: allow a brief, blank retry;
                        # no extrapolated boxes, no renewed tag age, no new track.
                        if encoder is not None and track["confirmed"] and track.get("gallery") and (idx-track["last_obs"])/fps < args.reid_grace_seconds:
                            row["association_reason"]="reid_retry_no_box"
                        else:
                            drop(why)
                    else:
                        person=match["person"];track=update_observation(track,person,idx,args)
                        row.update(body_appearance=match["appearance"],reid_similarity=match["reid_similarity"],association_reason=why)
                        observation_into(row,track["box"],track["id"],track["confirmed"],REDETECTED,
                                         "local_body_detection",track["last_direct"],person["confidence"])
                        events.append(dict(frame=idx,timestamp=idx/fps,hypothesis_id=track["id"],
                                           event="body_redetected",reason=why))
            prev=gray;records.append(row)
        # Offline only: actual detector observations bound each interpolated
        # span; after newest observation or on loss, there is no purple carry.
        filled=interpolate(records,spacing)
        write_csv(output/"frame_states.csv",records,list(records[0]))
        write_csv(output/"sample_association.csv",samples,list(samples[0]))
        write_csv(output/"tracking_events.csv",events,["frame","timestamp","hypothesis_id","event","reason"])
        seg=intervals(records,fps)
        write_csv(output/"staff_candidate_intervals.csv",seg,["hypothesis_id","start_frame","end_frame",
                  "start_seconds","end_seconds_exclusive","duration_seconds","direct_tag_frames","review_frames",
                  "body_redetected_frames","interpolated_frames","status"])
        verify_samples(samples,anchors)
        if encoder is not None:
            write_json(output/"reid_stats.json",dict(embedding_calls=encoder.calls,inference_seconds=encoder.seconds,mean_embedding_seconds=encoder.seconds/max(1,encoder.calls)))
        print(f"Tracked {count} frames; interpolated {filled}; wall time {time.perf_counter()-t0:.2f}s")
        return records
    finally:
        cap.release()
