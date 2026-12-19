"""Optional on-device Florence-2 person localization in unannotated tag-centered crops."""
import math
import time

BOX = ("body_x1", "body_y1", "body_x2", "body_y2")
DIRECT = {"direct_associated_candidate", "direct_visual_review"}
PERSON_LABELS = {"person","people","human","humans","pedestrian","pedestrians","man","woman","men","women","boy","girl","child","adult","persons","human being"}
TASKS = {"ovd":"<OPEN_VOCABULARY_DETECTION>","od":"<OD>","grounding":"<CAPTION_TO_PHRASE_GROUNDING>"}

def number(value):
    try: x=float(value)
    except (ValueError,TypeError): return None
    return x if math.isfinite(x) else None


def box_of(r):
    box=tuple(number(r.get(k)) for k in BOX)
    if any(x is None for x in box):return None
    return box if box[2]>box[0] and box[3]>box[1] else None


def direct_tag(r):
    if r.get('tag_state') not in DIRECT:return None
    x,y=number(r.get('tag_x')),number(r.get('tag_y'))
    return (x,y) if x is not None and y is not None else None


def crop_rect(point,width,height,side):
    size=min(int(side),width,height)
    x,y=point
    if not (0<=x<width and 0<=y<height):raise ValueError('Original direct tag lies outside source image')
    x0=max(0,min(width-size,round(x-size/2)));y0=max(0,min(height-size,round(y-size/2)))
    return x0,y0,x0+size,y0+size


def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def iou(a,b):
    ov=area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))
    return ov/max(1.,area(a)+area(b)-ov)


def inset(point,b):
    x,y=point
    if not (b[0]<=x<=b[2] and b[1]<=y<=b[3]):return -1.
    return min((x-b[0])/(b[2]-b[0]),(b[2]-x)/(b[2]-b[0]),(y-b[1])/(b[3]-b[1]),(b[3]-y)/(b[3]-b[1]))


def person_label(label):
    # Do not confuse furniture, clothing, faces/heads or generic region proposals
    # with a whole person. OVD/grounding emits the requested phrase "person".
    return str(label).strip().lower().strip('.').removeprefix('a ').removeprefix('the ') in PERSON_LABELS


def parse_candidates(parsed,task,crop,source_w,source_h,tag,min_inset):
    payload=parsed.get(task,{}) if isinstance(parsed,dict) else {}
    boxes=payload.get('bboxes',[]); labels=payload.get('labels') or payload.get('bboxes_labels') or []
    if not isinstance(boxes,list) or not isinstance(labels,list) or len(boxes)!=len(labels):
        if isinstance(boxes,list) and not boxes:return [],'no_box'
        return [],'unrecognized_output_format'
    x0,y0,xr,yr=crop;cw,ch=xr-x0,yr-y0
    result=[]
    for raw,label in zip(boxes,labels):
        if not isinstance(raw,(list,tuple)) or len(raw)!=4:continue
        vv=tuple(number(v) for v in raw)
        if any(v is None for v in vv):continue
        # Florence's parser already returns crop pixels, not normalized 0..1000.
        # Tolerate <=2px rounding, never translate an out-of-bounds rectangle.
        x1,y1,x2,y2=vv
        if x1<-2 or y1<-2 or x2>cw+2 or y2>ch+2:continue
        x1=max(0.,x1);y1=max(0.,y1);x2=min(cw-1.,x2);y2=min(ch-1.,y2)
        b=(x1+x0,y1+y0,x2+x0,y2+y0)
        if b[2]<=b[0] or b[3]<=b[1]:continue
        in_value=inset(tag,b)
        cropped=((x1<=2 and x0>0) or (y1<=2 and y0>0) or (x2>=cw-3 and xr<source_w) or (y2>=ch-3 and yr<source_h))
        if not person_label(label):reason='not_person_label'
        elif min(x2-x1,y2-y1)<10 or area(b)<180:reason='too_small'
        elif area(b)>.85*cw*ch:reason='box_too_large'
        elif cropped:reason='artificial_crop_edge'
        elif in_value<min_inset:reason='tag_outside_or_edge'
        else:reason='eligible'
        result.append(dict(label=str(label),box=b,tag_inset=round(in_value,4),status=reason))
    return result,'ok' if result else 'no_box'


def select_unique(candidates):
    # Suppress duplicate Florence boxes for the same person, never silently
    # select between genuinely distinct overlapping persons containing the tag.
    eligible=sorted((p for p in candidates if p['status']=='eligible'),key=lambda p:p['tag_inset'],reverse=True)
    unique=[]
    for p in eligible:
        if any(iou(p['box'],q['box'])>=.70 for q in unique):p['status']='duplicate';continue
        unique.append(p)
    if len(unique)==1:unique[0]['status']='selected';return unique[0],'unique_person_contains_direct_tag'
    if len(unique)>1:
        for p in unique:p['status']='ambiguous'
        return None,'ambiguous_multiple_people_contain_tag'
    return None,'no_valid_person_contains_tag'


def build_model(args):
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    torch.set_num_threads(args.threads)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    # FP32 is intentional on Ryzen 5600H CPU; no CUDA or unsupported FP16 path.
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    dtype=torch.float32 if args.device=='cpu' else torch.float16
    t=time.perf_counter();print(f'Loading {args.model} on {args.device} ({dtype}) | threads={args.threads}',flush=True)
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=args.offline,trust_remote_code=False)
    model=Florence2ForConditionalGeneration.from_pretrained(args.model,dtype=dtype,local_files_only=args.offline,use_safetensors=True).to(args.device).eval()
    load_s=time.perf_counter()-t;print(f'Model load / download time: {load_s:.2f}s',flush=True)
    def predict(image):
        task=TASKS[args.task]
        prompt=task if args.task=='od' else task+args.query
        t=time.perf_counter()
        inputs=processor(text=prompt,images=image,return_tensors='pt')
        inputs={k:(v.to(device=args.device,dtype=dtype) if v.is_floating_point() else v.to(args.device)) for k,v in inputs.items()}
        preprocess=time.perf_counter()-t
        t=time.perf_counter()
        with torch.inference_mode():
            generated=model.generate(**inputs,max_new_tokens=args.max_tokens,num_beams=args.beams,do_sample=False,use_cache=True)
        if args.device=='cuda':torch.cuda.synchronize()
        inference=time.perf_counter()-t;t=time.perf_counter()
        tokens=generated.shape[-1];text=processor.batch_decode(generated,skip_special_tokens=False)[0]
        # A forced EOS at the length cap may still leave incomplete box tokens.
        # Do not accept such partial output; allow user to increase --max-tokens.
        truncated=tokens>=args.max_tokens+1
        parsed=processor.post_process_generation(text,task=task,image_size=image.size)
        post=time.perf_counter()-t
        return task,parsed,text,dict(preprocess_s=preprocess,inference_s=inference,postprocess_s=post,total_model_s=preprocess+inference+post,generated_tokens=tokens,length_cap_reached=truncated)
    return predict,load_s


def locate_missing_bodies(video, rows, fps, width, height, cfg):
    """Call Florence only for unassociated direct tags with a plausible nearby anchor.

    This avoids calling a generative vision model on every frame. No frame IDs
    or time ranges are baked into the fresh inference path.
    """
    from PIL import Image
    import cv2
    from . import repair

    queue = []
    for i, r in enumerate(rows):
        point = direct_tag(r)
        if point is None or box_of(r) is not None or str(r.get('dark_frame', 0)) == '1':
            continue
        if repair.static_review_cue(rows, i, fps):
            continue
        # A nearby directly tag-linked body is necessary for the later bounded bridge.
        # Reject distant anchors before paying for a Florence call.
        if not any(j != i and rows[j]['tag_state'] == 'direct_associated_candidate' and box_of(rows[j]) is not None for j in range(max(0,i-cfg.max_bridge_frames),min(len(rows),i+cfg.max_bridge_frames+1))):
            continue
        queue.append(i)
    if cfg.max_calls > 0:
        queue = queue[:cfg.max_calls]
    print(f'Florence: {len(queue)} eligible reacquisition calls (no full-frame VLM scan)', flush=True)
    if not queue:
        return []
    predict, _ = build_model(cfg)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {video}')
    planned = set(queue)
    results = []
    try:
        for i in range(queue[-1]+1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'Source video ended at frame {i}')
            if i not in planned:
                continue
            r = rows[i]
            point = direct_tag(r)
            crop = crop_rect(point, width, height, cfg.roi_size)
            x0,y0,x1,y1 = crop
            image = Image.fromarray(cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2RGB))
            task, parsed, _, timing = predict(image)
            people, parse_reason = parse_candidates(parsed, task, crop, width, height, point, cfg.min_inset)
            if timing['length_cap_reached']:
                person, reason = None, 'generation_length_cap_review'
            else:
                person, reason = select_unique(people)
                if parse_reason != 'ok':
                    reason = parse_reason
            b = person['box'] if person else (None,)*4
            results.append(dict(frame=i, timestamp=r['timestamp'], tag_state=r['tag_state'], tag_x=point[0], tag_y=point[1], selected=int(person is not None), new_body_x1=b[0], new_body_y1=b[1], new_body_x2=b[2], new_body_y2=b[3], reason=reason, total_model_s=timing['total_model_s']))
            print(f'Florence frame {i}: {reason} | {timing["total_model_s"]:.2f}s', flush=True)
    finally:
        cap.release()
    return results
