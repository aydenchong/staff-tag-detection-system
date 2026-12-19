"""Causal motion-adaptive video sampling at source frame indices."""
import math
import time
import numpy as np


def fixed_schedule(start, stop, fps, interval=.2):
    """Stop is exclusive; round timestamps to the nearest source frame."""
    step=max(1.,fps*interval)
    ids=set()
    k=0
    while True:
        idx=start+round(k*step)
        if idx>=stop:
            break
        ids.add(idx)
        k+=1
    return sorted(ids)


def motion_score(previous,current,delta=18):
    """Mean of the two most active cells on a normalized 8x6 grid.

    Pixels are 8-bit grayscale, downscaled to 320x240. The median brightness
    shift is removed, reducing sensitivity to uniform lighting fluctuations.
    A local metric notices one fast person even in a mostly static frame.
    This is general scene motion, NOT a measured person's speed.
    """
    if previous is None:
        return 0.
    if previous.shape!=(240,320) or current.shape!=(240,320):
        raise ValueError("Motion inputs must be 240x320 grayscale.")
    difference=current.astype(np.int16)-previous.astype(np.int16)
    corrected=np.abs(difference-float(np.median(difference)))
    changed=corrected>=delta
    cell=changed.reshape(6,40,8,40).mean(axis=(1,3)).ravel()
    return float(np.partition(cell,-2)[-2:].mean())


def choose_mode(score, args):
    if score>=args.high_motion:
        return "fast",args.fast_interval
    if score>=args.medium_motion:
        return "moving",args.medium_interval
    return "slow",args.slow_interval


def adaptive_schedule(scores, start, stop, fps, args):
    """Pass in one causal motion value per source frame; no future scores used."""
    selected=[]
    rows=[]
    ema=0.
    last=None
    for i,raw in enumerate(scores):
        if i>=stop:
            break
        ema=args.ema_alpha*float(raw)+(1.-args.ema_alpha)*ema
        name,interval=choose_mode(ema,args)
        gap=max(1,math.ceil(fps*interval-1e-9))
        if i<start:
            continue
        use=last is None or i-last>=gap
        if use:
            last=i
            selected.append(i)
        rows.append(dict(frame=i,timestamp=i/fps,raw_motion=float(raw),smooth_motion=ema,
                         motion_mode=name,requested_interval=interval,selected=int(use)))
    if len(rows)!=stop-start:
        raise RuntimeError("Incomplete motion prepass.")
    return selected,rows


def read_video(video,args):
    import cv2
    cv2.setNumThreads(args.threads)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if min(fps,count)<=0:
            raise RuntimeError("Invalid source video metadata.")
        if args.window:
            start=max(0,math.ceil(args.window[0]*fps-1e-9))
            stop=min(count,math.ceil(args.window[1]*fps-1e-9))
        else:
            start,stop=0,count
        if start>=stop:
            raise ValueError("Selected window has no source frames.")
        scores=[]
        previous=None
        t=time.perf_counter()
        for i in range(stop):
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError(f"Cannot decode source frame {i} during motion prepass.")
            # resize color first to keep grayscale conversion cheap
            small=cv2.resize(frame,(320,240),interpolation=cv2.INTER_AREA)
            gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            scores.append(motion_score(previous,gray,args.pixel_delta))
            previous=gray
        print(f"Motion prepass: {stop} frames, {time.perf_counter()-t:.2f}s",flush=True)
        return fps,count,start,stop,scores
    finally:
        cap.release()
