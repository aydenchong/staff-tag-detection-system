"""Frame-level and interval results, original-coordinate XY and video overlay."""
import csv
import json
import math
import shutil
import statistics
import subprocess
from PIL import Image, ImageDraw, ImageFont

HEADER = 96
BOX = ("body_x1", "body_y1", "body_x2", "body_y2")
PURPLE = (235,75,220)
TAG_COLORS = {"direct_associated_candidate": (95,235,85), "direct_visual_review": (255,175,60), "tag_flow_estimate": (70,190,255)}


def optional_float(v):
    if v is None or v=='':return None
    x=float(v)
    if not math.isfinite(x):raise ValueError('Invalid coordinate')
    return x


def bbox(r):
    b=tuple(optional_float(r.get(k)) for k in BOX)
    if all(x is None for x in b):return None
    if any(x is None for x in b) or b[2]<=b[0] or b[3]<=b[1]:raise ValueError('Invalid partial/inverted body bounding box')
    return b


def tag_xy(r):
    p=(optional_float(r.get('tag_x')),optional_float(r.get('tag_y')))
    if p==(None,None):return None
    if None in p:raise ValueError('Partial tag point')
    return p


def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)


def load_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f);fields=set(rd.fieldnames or []);r=list(rd)
    required={'frame','timestamp','staff_state','tag_state','tag_x','tag_y',*BOX}
    if not required<=fields or len(r)<2 or [int(x['frame']) for x in r]!=list(range(len(r))):raise ValueError('Expected a complete per-frame CSV, such as Experiment 39 frame_states.csv')
    fps=1/statistics.median(float(b['timestamp'])-float(a['timestamp']) for a,b in zip(r,r[1:]))
    if fps<=0 or not math.isfinite(fps) or any(abs(float(x['timestamp'])-i/fps)>.025 for i,x in enumerate(r)):raise ValueError('Invalid constant-FPS timestamps')
    return r,fps


def probe(src):
    if shutil.which('ffprobe'):
        z=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,nb_frames','-of','json',str(src)]))['streams'][0]
        a,b=map(float,z['r_frame_rate'].split('/'));n=int(z['nb_frames']) if z.get('nb_frames','').isdigit() else None
        return int(z['width']),int(z['height']),a/b,n
    import cv2
    cap=cv2.VideoCapture(str(src))
    try:
        if not cap.isOpened():raise RuntimeError('Cannot open video')
        return int(cap.get(3)),int(cap.get(4)),float(cap.get(5)),int(cap.get(7))
    finally:cap.release()


def validate(rows,w,h):
    for r in rows:
        b=bbox(r);p=tag_xy(r)
        if b and not (0<=b[0]<b[2]<w and 0<=b[1]<b[3]<h):raise ValueError(f"Body box outside source frame {r['frame']}")
        if p and not (0<=p[0]<w and 0<=p[1]<h):raise ValueError(f"Tag point outside source frame {r['frame']}")


def get_font(size):
    for name in ('DejaVuSans.ttf','arial.ttf','C:/Windows/Fonts/arial.ttf'):
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default()


FONTS = {i: get_font(i) for i in (13, 14, 16, 18, 20)}


def text(draw,xy,s,c,size=16,background=False):
    if background:
        box=draw.textbbox(xy,s,font=FONTS[size]);draw.rectangle((box[0]-3,box[1]-1,box[2]+3,box[3]+1),fill=(24,24,24))
    draw.text(xy,s,fill=c,font=FONTS[size])


def dashed(draw,b,c,width=2):
    x1,y1,x2,y2=map(round,b)
    for x in range(x1,x2,13):
        for y in (y1,y2):draw.line((x,y,min(x+8,x2),y),fill=c,width=width)
    for y in range(y1,y2,13):
        for x in (x1,x2):draw.line((x,y,x,min(y+8,y2)),fill=c,width=width)


def box_label(state):
    if 'florence_keyframe' in state:return 'STAFF CANDIDATE / Florence'
    if 'florence_interpolated' in state:return 'STAFF CANDIDATE / Florence bridge'
    if 'interpolated' in state:return 'STAFF CANDIDATE / interpolated'
    if 'redetected' in state:return 'STAFF CANDIDATE / body detected'
    if 'review' in state:return 'STAFF CANDIDATE / review'
    return 'STAFF CANDIDATE / tag-linked'


def tag_kind(r):
    return {'direct_associated_candidate':'direct / associated','direct_visual_review':'direct / review','tag_flow_estimate':'flow estimate'}.get(r['tag_state'],'not detected')


def xy_text(p):return f'({p[0]:.1f}, {p[1]:.1f}) px' if p else 'N/A'


def render(frame,r):
    w,h=frame.size;panel=Image.new('RGB',(w+w%2,h+HEADER+h%2),(22,28,36));panel.paste(frame,(0,HEADER));draw=ImageDraw.Draw(panel)
    b=bbox(r);tp=tag_xy(r);cp=center(b) if b else None;state=r['staff_state']
    if b:
        x1,y1,x2,y2=map(round,b);br=(x1,y1+HEADER,x2,y2+HEADER)
        if 'interpolated' in state:dashed(draw,br,PURPLE)
        else:draw.rectangle(br,outline=PURPLE,width=2)
        label=box_label(state);text(draw,(max(0,min(w-290,x1)),max(HEADER,y1+HEADER-19)),label,PURPLE,14,True)
        # A magenta square marks the exact body center. The visible header
        # offset is applied only when drawing, never in the numerical results.
        x,y=map(round,cp);y+=HEADER
        draw.rectangle((x-5,y-5,x+5,y+5),fill=(20,20,20),outline=PURPLE,width=2)
        draw.rectangle((x-1,y-1,x+1,y+1),fill=PURPLE)
    if tp:
        x,y=map(round,tp);y+=HEADER;c=TAG_COLORS.get(r['tag_state'],(190,190,190))
        # Original ring shape and tag color preserved.
        draw.ellipse((x-12,y-12,x+12,y+12),outline=(0,0,0),width=5);draw.ellipse((x-12,y-12,x+12,y+12),outline=c,width=2)
        draw.line((x-4,y,x+4,y),fill=c,width=1);draw.line((x,y-4,x,y+4),fill=c,width=1)
    text(draw,(10,5),f"STAFF TRACKING | Frame {r['frame']} | {float(r['timestamp']):.2f}s",(240,244,250),20)
    status='CANDIDATE PRESENT' if b else 'NO POSITIVE PREDICTION'
    text(draw,(10,32),f'Staff XY: {xy_text(cp)}   |   {status}',PURPLE if b else (195,205,218),18)
    text(draw,(10,56),f'Tag XY: {xy_text(tp)}   |   {tag_kind(r)}   |   Body: {state}',TAG_COLORS.get(r['tag_state'],(195,205,218)),14)
    text(draw,(10,78),'Coordinates: original image, top-left origin | square = body center | ring = tag | dashed = interpolated',(185,195,210),13)
    return panel


def render_video(src,dst,rows,w,h,fps):
    ow=w+w%2;oh=h+HEADER+h%2
    if shutil.which('ffmpeg'):
        dec=subprocess.Popen(['ffmpeg','-v','error','-i',str(src),'-map','0:v:0','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
        enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{ow}x{oh}','-r',f'{fps:.9f}','-i','-','-an','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE)
        try:
            for r in rows:
                data=dec.stdout.read(w*h*3)
                if len(data)!=w*h*3:raise RuntimeError(f"Video ends at frame {r['frame']}")
                enc.stdin.write(render(Image.frombytes('RGB',(w,h),data),r).tobytes())
            enc.stdin.close();dec.stdout.close();dr=dec.wait();er=enc.wait()
            if dr or er:raise RuntimeError(f'ffmpeg failure {dr}/{er}')
        finally:
            if enc.poll() is None:enc.kill();enc.wait()
            if dec.poll() is None:dec.kill();dec.wait()
    else:
        import cv2,numpy as np
        cap=cv2.VideoCapture(str(src));writer=cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*'mp4v'),fps,(ow,oh))
        try:
            if not cap.isOpened() or not writer.isOpened():raise RuntimeError('Video input/output cannot open')
            for r in rows:
                ok,im=cap.read()
                if not ok:raise RuntimeError(f"Video ends at frame {r['frame']}")
                img=render(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),r);writer.write(cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR))
        finally:cap.release();writer.release()


def write_csv(path,rows,fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)


def export(rows,fps,out):
    results=[];intervals=[];current=None
    for i,r in enumerate(rows):
        b=bbox(r);p=tag_xy(r);c=center(b) if b else None
        def val(p,k):return round(p[k],3) if p else ''
        body_kind='interpolated_estimate' if b and 'interpolated' in r['staff_state'] else 'body_candidate' if b else 'unknown'
        tag_evidence='direct_candidate' if r['tag_state'].startswith('direct') else 'flow_estimate' if r['tag_state']=='tag_flow_estimate' else 'none'
        result=dict(frame_index=i,timestamp_seconds=round(float(r['timestamp']),6),staff_present_prediction=int(b is not None),
                    staff_x_px=val(c,0),staff_y_px=val(c,1),body_x1_px=val(b,0),body_y1_px=val(b,1),body_x2_px=val(b,2),body_y2_px=val(b,3),
                    body_evidence=r['staff_state'],body_coordinate_type=body_kind,tag_x_px=val(p,0),tag_y_px=val(p,1),tag_state=r['tag_state'],tag_evidence=tag_evidence,
                    prediction_status='unverified_staff_candidate' if b else 'unknown_or_no_positive_prediction')
        results.append(result)
        if b:
            if current is None:current=dict(start_frame_inclusive=i,end_frame_inclusive=i,start_seconds=round(i/fps,6),end_seconds_exclusive=round((i+1)/fps,6),frame_count=0,duration_seconds=0.,interpolated_frames=0,status='unverified_staff_candidate_interval')
            current.update(end_frame_inclusive=i,end_seconds_exclusive=round((i+1)/fps,6),frame_count=current['frame_count']+1)
            current['duration_seconds']=round(current['frame_count']/fps,6)
            current['interpolated_frames']+=int(body_kind=='interpolated_estimate')
        elif current is not None:intervals.append(current);current=None
    if current is not None:intervals.append(current)
    n=sum(r['staff_present_prediction'] for r in results);assert sum(r['frame_count'] for r in intervals)==n
    assert all((r['staff_x_px']!='' and r['staff_y_px']!='')==bool(r['staff_present_prediction']) for r in results)
    write_csv(out/'staff_frame_predictions.csv',results,list(results[0]));write_csv(out/'staff_presence_intervals.csv',intervals,['start_frame_inclusive','end_frame_inclusive','start_seconds','end_seconds_exclusive','frame_count','duration_seconds','interpolated_frames','status'])
    return n,len(intervals)
