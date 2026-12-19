"""Multiscale rotated/perspective template matching and motion scoring."""
import cv2
import numpy as np


def template_bank(references, angle_step, ratios=(1.0, 0.65, 1.3)):
    bank = []
    for ref in references:
        for scale in (0.75, 1.0, 1.25):
            base = cv2.resize(ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            for ratio in ratios:
                width = base.shape[1]
                height = max(4, round(base.shape[0] * ratio))
                resized = base if ratio == 1.0 else cv2.resize(base, (width, height), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
                h, w = resized.shape
                for angle in range(0, 360, angle_step):
                    m = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1)
                    rw = int(np.ceil(abs(m[0,0])*w + abs(m[0,1])*h))
                    rh = int(np.ceil(abs(m[1,0])*w + abs(m[1,1])*h))
                    m[:,2] += [(rw-w)/2, (rh-h)/2]
                    bank.append(cv2.warpAffine(resized, m, (rw,rh), borderMode=cv2.BORDER_REPLICATE))
    return bank


def read_gray(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f'Cannot read frame {index}')
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), frame


def score_maps(gray, prev, nxt, bank):
    diff = np.maximum(cv2.absdiff(gray, prev), cv2.absdiff(gray, nxt))
    motion = cv2.blur((diff > 18).astype(np.float32), (31,31))
    similarity = np.zeros(gray.shape, np.float32)
    for tpl in bank:
        h,w = tpl.shape
        if h > gray.shape[0] or w > gray.shape[1]:
            continue
        scores = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        roi = similarity[h//2:h//2+scores.shape[0], w//2:w//2+scores.shape[1]]
        np.maximum(roi, scores, out=roi)
    combined = similarity * (0.35 + 0.65 * motion)
    return similarity, motion, combined


def peaks(score, top):
    work = score.copy()
    for rank in range(1, top+1):
        _, value, _, (x,y) = cv2.minMaxLoc(work)
        if value <= 0:
            break
        yield rank, x, y, value
        work[max(0,y-15):y+16,max(0,x-15):x+16] = -1


def fine_templates(references):
    bank = template_bank(references, 30, (0.5,0.75,1.0,1.25))
    for tpl in template_bank(references, 60,(1.0,)):
        h,w=tpl.shape
        src=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        d=(w-1)*0.15
        for dst in ([[d,0],[w-1-d,0],[w-1,h-1],[0,h-1]],
                    [[0,0],[w-1,0],[w-1-d,h-1],[d,h-1]]):
            H=cv2.getPerspectiveTransform(src,np.float32(dst))
            bank.append(cv2.warpPerspective(tpl,H,(w,h),borderMode=cv2.BORDER_REPLICATE))
    return list({(t.shape,t.tobytes()):t for t in bank if t.std()>1e-6}.values())


def refine(gray,coarse,motion,combined,bank,top,radius):
    height,width=gray.shape
    seeds=[]
    for score in (combined,coarse):
        for _,x,y,_ in peaks(score,top):
            if all((x-a)**2+(y-b)**2>radius**2 for a,b in seeds):
                seeds.append((x,y))
    refined=coarse.copy()
    pad=max(max(t.shape) for t in bank)//2+1
    for x,y in seeds:
        x0,x1=max(0,x-radius),min(width,x+radius+1)
        y0,y1=max(0,y-radius),min(height,y+radius+1)
        a,b=max(0,x0-pad),max(0,y0-pad)
        c,d=min(width,x1+pad),min(height,y1+pad)
        patch=gray[b:d,a:c]
        local=np.zeros(patch.shape,np.float32)
        for tpl in bank:
            h,w=tpl.shape
            if h>patch.shape[0] or w>patch.shape[1]: continue
            scores=cv2.matchTemplate(patch,tpl,cv2.TM_CCOEFF_NORMED)
            dest=local[h//2:h//2+scores.shape[0],w//2:w//2+scores.shape[1]]
            np.maximum(dest,scores,out=dest)
        dest=refined[y0:y1,x0:x1]
        np.maximum(dest,local[y0-b:y1-b,x0-a:x1-a],out=dest)
    return refined,refined*(.35+.65*motion),seeds


def load_templates(directory, scale=1.0):
    """Load small tightly-cropped grayscale badge examples; no trained weights."""
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'})
    refs = []
    for path in paths:
        ref = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if ref is None or min(ref.shape) < 4 or float(ref.std()) < 1e-6:
            raise ValueError(f'Invalid or textureless template: {path}')
        if scale != 1.0:
            ref = cv2.resize(ref, (max(4, round(ref.shape[1]*scale)), max(4, round(ref.shape[0]*scale))), interpolation=cv2.INTER_LINEAR)
        refs.append(ref)
    if not refs:
        raise ValueError(f'No reference badge templates in {directory}')
    return refs


def scan_tags(video, indices, fps, count, cfg, output):
    """Compute tag candidates and general person fusion directly in memory.

    Template bank/ranking and the exact two tag-acceptance branches are retained.
    Model loading is once per stage; no temporary review images or subprocesses.
    """
    from types import SimpleNamespace
    import time
    from ultralytics import YOLO
    from .fusion import Candidate, detect_persons, rank_fusion, make_row
    from .io_utils import write_csv

    cv2.setNumThreads(cfg.threads)
    references = load_templates(cfg.templates, cfg.template_scale)
    coarse_bank = template_bank(references, 60, (1.0,))
    fine_bank = fine_templates(references)
    model = YOLO(str(cfg.fusion_model))
    if model.names.get(0) != 'person':
        raise ValueError('COCO fusion model must have person class 0')
    model_args = SimpleNamespace(person_conf=cfg.fusion_conf, imgsz=cfg.fusion_imgsz, device=cfg.device)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {video}')
    top_rows = []
    print(f'Tag search: {len(indices)} sampled frames | {len(coarse_bank)} coarse, {len(fine_bank)} fine templates', flush=True)
    try:
        for idx in indices:
            t0 = time.perf_counter()
            gray, frame = read_gray(cap, idx)
            gap = max(1, round(0.2 * fps))
            prev, _ = read_gray(cap, max(0, idx-gap))
            nxt, _ = read_gray(cap, min(count-1, idx+gap))
            similarity, motion, combined = score_maps(gray, prev, nxt, coarse_bank)
            fine, fine_combined, _ = refine(gray, similarity, motion, combined, fine_bank, cfg.seed_top, cfg.refine_radius)
            group = {}
            # Same ordering and deduplication as original fine combined/appearance CSV.
            for scores in (fine_combined, fine):
                for _, x, y, _ in peaks(scores, cfg.top_candidates):
                    candidate = Candidate(idx, idx/fps, float(x), float(y), float(fine[y,x]), float(motion[y,x]), float(fine_combined[y,x]))
                    key = (candidate.x, candidate.y)
                    if key not in group or group[key].combined < candidate.combined:
                        group[key] = candidate
            if group:
                candidates = list(group.values())
                baseline = max(candidates, key=lambda c: (c.combined, c.appearance))
                start = time.perf_counter()
                persons = detect_persons(model, frame, model_args)
                elapsed = time.perf_counter()-start
                best = rank_fusion(candidates, persons, cfg)[0]
                row = make_row(idx, fps, best['candidate'], best, 1, baseline, persons, elapsed)
            else:
                # A no-response sample explicitly resets tag propagation. The
                # zero-valued placeholder can never pass the strict tag rule.
                candidate = Candidate(idx, idx/fps, 0., 0., 0., 0., 0.)
                best = dict(adjusted_visual=0., person_support=0., relation='none', person_index=None, fusion_score=0., status='no_tag_candidate')
                row = make_row(idx, fps, candidate, best, 1, candidate, [], 0.)
            top_rows.append(row)
            print(f'Frame {idx:5d} | {idx/fps:6.2f}s | {row["status"]} | {time.perf_counter()-t0:.2f}s', flush=True)
    finally:
        cap.release()
    if len(top_rows) != len(indices):
        raise RuntimeError('Incomplete tag scan')
    write_csv(output, top_rows, list(top_rows[0]))
    return output
