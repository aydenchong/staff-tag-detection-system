"""Short, conservative Florence correction of missing body boxes; original coordinates are immutable."""
import csv
import math
from collections import Counter

BOX = ("body_x1", "body_y1", "body_x2", "body_y2")
DIRECT = {"direct_associated_candidate", "direct_visual_review"}


def number(v):
    try:x=float(v)
    except (ValueError,TypeError):return None
    return x if math.isfinite(x) else None


def box_of(r,keys=BOX):
    b=tuple(number(r.get(k)) for k in keys)
    if any(v is None for v in b):return None
    return b if b[2]>b[0] and b[3]>b[1] else None


def tag_of(r):
    p=(number(r.get('tag_x')),number(r.get('tag_y')))
    return p if None not in p else None


def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)


def area(b):return (b[2]-b[0])*(b[3]-b[1])


def contains(b,p,pad=0):return b[0]-pad<=p[0]<=b[2]+pad and b[1]-pad<=p[1]<=b[3]+pad


def load_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);return list(reader),list(reader.fieldnames or [])


def static_review_cue(rows,i,fps):
    p=tag_of(rows[i]);radius=round(.55*fps)
    if p is None:return False
    # Conservative: repeated almost-identical review-only points without a
    # body may be a stationary false match. This does NOT prove absence.
    neighbors=[j for j in range(max(0,i-radius),min(len(rows),i+radius+1)) if j!=i and rows[j]['tag_state']=='direct_visual_review' and box_of(rows[j]) is None and tag_of(rows[j]) is not None and math.dist(tag_of(rows[j]),p)<=12]
    return any(abs(j-i)>=4 for j in neighbors)


def candidate_link(a,b,gap):
    ratio=max(area(a),area(b))/max(1,min(area(a),area(b)))
    length=max(math.hypot(a[2]-a[0],a[3]-a[1]),math.hypot(b[2]-b[0],b[3]-b[1]))
    return ratio<=2.6 and math.dist(center(a),center(b))<=length*.45+38*gap


def bridge(rows,i,b,fps,max_gap):
    options=[]
    for j in range(max(0,i-max_gap),min(len(rows),i+max_gap+1)):
        r=rows[j];other=box_of(r)
        if j==i or not other or r['tag_state']!='direct_associated_candidate' or tag_of(r) is None or not contains(other,tag_of(r),3):continue
        if not candidate_link(b,other,abs(j-i)):continue
        added=[];ok=True
        for k in range(min(i,j)+1,max(i,j)):
            t=(k-i)/(j-i);bb=tuple((1-t)*x+t*y for x,y in zip(b,other));rr=rows[k]
            # Do not overwrite original body observations. Existing original
            # samples prevent bridging across a different hypothesis.
            if box_of(rr) is not None or str(rr.get('dark_frame'))=='1':ok=False;break
            if rr['tag_state'] in DIRECT and tag_of(rr) is not None and not contains(bb,tag_of(rr),5):ok=False;break
            added.append((k,bb))
        if ok:options.append((abs(j-i),j,added))
    return min(options,key=lambda q:(q[0],q[1])) if options else None


def set_box(r,b,state,i,j):
    r.update(zip(BOX,[f'{v:.3f}' for v in b]));r.update(staff_state=state,body_confirmed='0',person_source='florence_pilot',person_confidence='',hypothesis_id='',body_anchor_frame=str(i),association_reason='short bridge to adjacent original tag/body anchor',florence_action=state,florence_source_frame=str(i),florence_link_frame=str(j))


def repair(original,pilot,fps,max_gap,w,h):
    rows=[dict(x,florence_action='original',florence_source_frame='',florence_link_frame='') for x in original]
    report=[];seen=set();counts=Counter()
    for p in sorted(pilot,key=lambda r:int(r['frame'])):
        i=int(p['frame']);reason='';anchor='';added=0
        if i in seen or not 0<=i<len(rows):raise ValueError('Duplicate or invalid pilot frame')
        seen.add(i);old=original[i];b=box_of(p,('new_body_x1','new_body_y1','new_body_x2','new_body_y2'))
        if abs(float(p['timestamp'])-float(old['timestamp']))>.025 or p['tag_state']!=old['tag_state'] or tag_of(p) is None or tag_of(old) is None or math.dist(tag_of(p),tag_of(old))>.01:raise ValueError(f'Pilot CSV does not match Exp36 at frame {i}')
        if str(p['selected'])!='1' or b is None:reason='no_unique_florence_body'
        elif box_of(old) is not None:reason='existing_original_body_preserved'
        elif old['tag_state'] not in DIRECT or str(old.get('dark_frame'))=='1' or not contains(b,tag_of(old)) or min(b)<0 or b[2]>=w or b[3]>=h:reason='invalid_anchor_geometry'
        elif static_review_cue(original,i,fps):reason='repeated_static_review_cue'
        else:
            match=bridge(original,i,b,fps,max_gap)
            if match is None:reason='no_close_direct_body_anchor'
            else:
                _,j,interpolated=match
                if any(box_of(rows[k]) is not None for k,_ in interpolated) or box_of(rows[i]) is not None:reason='overlap_with_other_repair'
                else:
                    set_box(rows[i],b,'staff_body_florence_keyframe',i,j);anchor=j
                    for k,bb in interpolated:set_box(rows[k],bb,'staff_body_florence_interpolated',i,j);added+=1
                    reason='florence_repaired';counts['new_keyframes']+=1;counts['new_interpolated_frames']+=added
        counts[reason]+=1
        report.append(dict(frame=i,timestamp=old['timestamp'],pilot_selected=p['selected'],action=reason,linked_original_frame=anchor,added_interpolated_frames=added))
    tag_fields=[k for k in original[0] if k.startswith('tag_') or k.startswith('direct_tag_')]
    assert all(a[k]==b[k] for a,b in zip(original,rows) for k in tag_fields)
    assert all(box_of(a)==box_of(b) for a,b in zip(original,rows) if box_of(a) is not None)
    return rows,report,counts
