"""Single command-line interface for the staff tracking system."""
import argparse
from pathlib import Path
from .config import ROOT, TrackingConfig, FlorenceConfig
from .pipeline import run, replay, sample_reid_test


def main():
    parser = argparse.ArgumentParser(description='Offline staff tag localization, person tracking and XY export')
    commands = parser.add_subparsers(dest='command',required=True)
    fresh = commands.add_parser('run',help='Fresh inference on any compatible video; models required')
    cached = commands.add_parser('replay',help='Re-render the exact submitted sample from its cached frame states; no models required')
    test = commands.add_parser("reid-test",help="Compare baseline and ReID body tracking with fixed original sample tags")
    for p in (fresh,cached,test):
        p.add_argument('--video',type=Path,default=ROOT/'data'/'sample.mp4')
        p.add_argument('--output',type=Path,default=None)
        p.add_argument('--no-video',action='store_true',help='Write CSV/summary only')
    fresh.add_argument('--templates',type=Path,default=ROOT/'assets'/'templates',help='Directory of small grayscale tag-only reference patches')
    fresh.add_argument('--template-scale',type=float,default=1.0,help='Optional scale adjustment for different projected tag sizes')
    fresh.add_argument('--fusion-model',type=Path,default=ROOT/'models'/'yolo11n.pt')
    for p in (fresh,test):
        p.add_argument('--topview-model',type=Path,default=ROOT/'models'/'Yolo_v11_n.pt')
        p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
        p.add_argument('--threads',type=int,default=4)
        p.add_argument('--reid-model',type=Path,default=ROOT/'models'/'reid'/'person-reidentification-retail-0288.xml')
        p.add_argument('--reid-min-sim',type=float,default=.70)
    fresh.add_argument('--reid',action='store_true',help='Enable optional OSNet appearance matching')
    fresh.add_argument('--sampling',choices=('adaptive','fixed'),default='adaptive')
    fresh.add_argument('--florence',action='store_true',help='Enable optional local Florence-2 body reacquisition')
    fresh.add_argument('--florence-max-calls',type=int,default=8,help='0 = all eligible direct-tag misses; default 8 calls')
    fresh.add_argument('--florence-offline',action='store_true',help='Use only already-downloaded Florence model files')
    fresh.add_argument('--florence-model',default='florence-community/Florence-2-base-ft')
    args=parser.parse_args()
    if args.command=='replay':
        replay(args.video,args.output or ROOT/'outputs'/'replay',no_video=args.no_video)
    elif args.command=='reid-test':
        if args.threads<1 or not 0<=args.reid_min_sim<=.88:parser.error('Invalid ReID threshold or thread count')
        cfg=TrackingConfig(weights=args.topview_model,device=args.device,threads=args.threads,reid=True,reid_model=args.reid_model,reid_min_similarity=args.reid_min_sim)
        sample_reid_test(args.video,args.output or ROOT/'outputs'/'reid_test',cfg,no_video=args.no_video)
    else:
        if args.threads<1 or not 0<=args.reid_min_sim<=.88 or args.florence_max_calls<0 or not 0.25<=args.template_scale<=4:parser.error('threads must be positive, max calls nonnegative, template scale 0.25..4, ReID minimum similarity 0..0.88')
        cfg=TrackingConfig(templates=args.templates,template_scale=args.template_scale,fusion_model=args.fusion_model,weights=args.topview_model,device=args.device,threads=args.threads,reid=args.reid,reid_model=args.reid_model,reid_min_similarity=args.reid_min_sim)
        fl=FlorenceConfig(model=args.florence_model,device=args.device,threads=args.threads,offline=args.florence_offline,max_calls=args.florence_max_calls) if args.florence else None
        run(args.video,args.output or ROOT/'outputs'/'run',cfg,sampling_mode=args.sampling,florence_cfg=fl,no_video=args.no_video)


if __name__=='__main__':
    main()
