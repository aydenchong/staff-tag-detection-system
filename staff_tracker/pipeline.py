"""Application orchestration. Fresh inference and sample replay are intentionally separate."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import json
import time
from .config import ROOT, TrackingConfig, FlorenceConfig
from .io_utils import write_csv, write_json, read_csv, sha256_file
from . import export


def export_results(video, rows, fps, width, height, out, *, no_video=False, mode='fresh'):
    out.mkdir(parents=True, exist_ok=True)
    export.validate(rows, width, height)
    candidate_frames, interval_count = export.export(rows, fps, out)
    if not no_video:
        export.render_video(video, out/'staff_tracking_final.mp4', rows, width, height, fps)
    summary = dict(mode=mode, source_frames=len(rows), fps=fps, source_width_px=width, source_height_px=height,
                   duration_seconds=round(len(rows)/fps, 6), staff_candidate_frames=candidate_frames,
                   candidate_seconds=round(candidate_frames/fps, 6), intervals=interval_count,
                   coordinate_definition='Center of visible person bounding box, original pixel coordinates; top-left origin, x right, y down. Tag coordinates are separate.',
                   interpretation='All body candidates are model predictions; 0 means no positive prediction, not verified absence. No ground-truth accuracy measured.')
    write_json(out/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def replay(video: Path, out: Path, *, no_video=False):
    """Reproduce the submitted sample overlay/CSV without model inference.

    The hash guard prevents accidental reuse of the sample labels on another clip.
    """
    source = ROOT/'reproduction'
    manifest = json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if sha256_file(video) != manifest['source_video_sha256']:
        raise ValueError('Replay is only valid for the original assessment video. Use the run command for a different input.')
    rows, fps = export.load_rows(source/'frame_states.csv')
    width,height,vfps,count = export.probe(video)
    if (count is not None and count != len(rows)) or abs(vfps-fps) > .01:
        raise ValueError('Replay video metadata does not match cached sample')
    return export_results(video, rows, vfps, width, height, out, no_video=no_video, mode='sample_replay_no_inference')


def run(video: Path, out: Path, cfg: TrackingConfig, *, sampling_mode='adaptive', florence_cfg: FlorenceConfig | None=None, no_video=False):
    """End-to-end fresh inference on the supplied video; no cached sample prediction use."""
    # Import heavy dependencies only for a fresh run, not for replay/tests.
    from . import sampling, tag_detector, tag_flow, tracking, repair
    for path in (video, cfg.fusion_model, cfg.weights):
        if not path.is_file():
            raise FileNotFoundError(f'Required input not found: {path}. See README and models/README.md.')
    if not cfg.templates.is_dir():
        raise FileNotFoundError(f'Template directory missing: {cfg.templates}')
    if cfg.reid and (not cfg.reid_model.is_file() or not cfg.reid_model.with_suffix(".bin").is_file()):
        raise FileNotFoundError("ReID weights missing. Run python scripts/download_reid.py")
    if cfg.threads < 1:
        raise ValueError('threads must be positive')
    if florence_cfg is not None and florence_cfg.max_calls < 0:
        raise ValueError('Florence max calls must not be negative')
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    stage = out/'diagnostics';stage.mkdir(exist_ok=True)
    fps,count,start,stop,scores = sampling.read_video(video,cfg)
    if start != 0 or stop != count:
        raise ValueError('Final run expects the entire input video')
    if sampling_mode == 'adaptive':
        indices,schedule = sampling.adaptive_schedule(scores,start,stop,fps,cfg)
    else:
        indices = sampling.fixed_schedule(start,stop,fps,cfg.fixed_interval)
        selected = set(indices)
        schedule = [dict(frame=i,timestamp=i/fps,raw_motion=scores[i],selected=int(i in selected)) for i in range(count)]
    write_csv(stage/'sampling_schedule.csv',schedule,list(schedule[0]))
    config = dict(tracking=asdict(cfg),sampling_mode=sampling_mode,florence=asdict(florence_cfg) if florence_cfg else None,source_video_sha256=sha256_file(video),templates={p.name:sha256_file(p) for p in sorted(cfg.templates.iterdir()) if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}},fusion_weights_sha256=sha256_file(cfg.fusion_model),topview_weights_sha256=sha256_file(cfg.weights))
    if cfg.reid:
        config["reid_model_sha256"] = sha256_file(cfg.reid_model)
        config["reid_weights_sha256"] = sha256_file(cfg.reid_model.with_suffix(".bin"))
    write_json(stage/'run_config.json',config)
    tag_csv = tag_detector.scan_tags(video,indices,fps,count,cfg,stage/'tag_candidates.csv')
    anchors = tag_flow.read_anchors(tag_csv)
    # Core writes its original frame states and provenance into diagnostics/.
    tracking.track_video(video,anchors,stage,cfg)
    original = read_csv(stage/'frame_states.csv')
    width,height,vfps,n = export.probe(video)
    if (n is not None and n != len(original)) or abs(vfps-fps)>.01:
        raise ValueError('Source frame count/FPS mismatch')
    rows = original
    if florence_cfg is not None:
        from . import florence
        pilot = florence.locate_missing_bodies(video,original,vfps,width,height,florence_cfg)
        write_csv(stage/'florence_candidates.csv',pilot,list(pilot[0]) if pilot else ['frame','timestamp','tag_state','tag_x','tag_y','selected','new_body_x1','new_body_y1','new_body_x2','new_body_y2','reason','total_model_s'])
        rows,report,counts = repair.repair(original,pilot,vfps,florence_cfg.max_bridge_frames,width,height)
        write_csv(stage/'repair_report.csv',report,list(report[0]) if report else ['frame','timestamp','pilot_selected','action','linked_original_frame','added_interpolated_frames'])
        write_json(stage/'repair_summary.json',dict(counts))
    write_csv(out/'frame_states.csv',rows,list(rows[0]))
    summary = export_results(video,rows,vfps,width,height,out,no_video=no_video,mode='fresh_inference' + ('_reid' if cfg.reid else '_core') + ('_florence' if florence_cfg else ''))
    summary['wall_time_seconds'] = round(time.perf_counter()-t0,3)
    write_json(out/'summary.json',summary)
    return summary


def sample_reid_test(video: Path, out: Path, cfg: TrackingConfig, *, no_video=False):
    """Fast A/B on the exact sample with frozen original tag candidates.

    Both variants rerun body detection, using the same tag anchors and
    detector weights. Not fresh tag inference and not a holdout evaluation.
    """
    from dataclasses import replace
    from . import tag_flow, tracking
    import math
    source = ROOT / "reproduction"
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if sha256_file(video) != manifest["source_video_sha256"]:
        raise ValueError("Sample test requires the exact sample.mp4. Use run --reid for new videos.")
    for path in (cfg.weights, cfg.reid_model, cfg.reid_model.with_suffix(".bin")):
        if not path.is_file():
            raise FileNotFoundError(f"Required checkpoint missing: {path}")
    anchors = tag_flow.read_anchors(source/"tag_candidates.csv")
    width,height,fps,count = export.probe(video)
    outputs = []
    summaries = []
    for name,enabled in (("baseline",False),("reid",True)):
        print(f"\n=== {name.upper()}: same original tag samples ===",flush=True)
        folder = out/name
        stage = folder/"diagnostics"
        stage.mkdir(parents=True,exist_ok=True)
        settings = replace(cfg,reid=enabled)
        t0 = time.perf_counter()
        tracking.track_video(video,anchors,stage,settings)
        elapsed = time.perf_counter()-t0
        rows = read_csv(stage/"frame_states.csv")
        if count is not None and len(rows) != count:
            raise RuntimeError("Incomplete frame states")
        write_csv(folder/"frame_states.csv", rows,list(rows[0]))
        summary = export_results(video,rows,fps,width,height,folder,no_video=no_video,mode="sample_fixed_tags_"+name)
        summary["body_tracking_seconds"] = round(elapsed,3)
        write_json(folder/"summary.json",summary)
        outputs.append(rows)
        summaries.append(summary)
    baseline,enhanced = outputs
    old,new = summaries
    differences = []
    for a,b in zip(baseline,enhanced):
        # Green/orange association semantics may differ, but tag evidence
        # and independent coordinates must stay unchanged.
        for key in ("tag_x","tag_y","tag_source_frame","tag_input","tag_score","tag_appearance"):
            if a[key] != b[key]:
                raise RuntimeError(f"Unexpected tag evidence change: frame {a['frame']}, {key}")
        box_a,box_b=export.bbox(a),export.bbox(b)
        if box_a is None and box_b is None: continue
        d = math.dist(export.center(box_a),export.center(box_b)) if box_a and box_b else None
        status = "reid_only" if box_a is None else "baseline_only" if box_b is None else "different_location" if d>10 else "similar_location"
        if status != "similar_location":
            differences.append(dict(frame=a["frame"],timestamp=a["timestamp"],change=status,center_distance_px=d,
                                    baseline_box=box_a,reid_box=box_b,reid_similarity=b.get("reid_similarity","")))
    write_csv(out/"changed_frames.csv",differences,["frame","timestamp","change","center_distance_px","baseline_box","reid_box","reid_similarity"])
    comparison=dict(mode="fixed_sample_tags_body_tracking_ab", baseline=old,reid=new,
                    changed_frames=len(differences),reid_only=sum(x["change"]=="reid_only" for x in differences),
                    baseline_only=sum(x["change"]=="baseline_only" for x in differences),
                    different_location=sum(x["change"]=="different_location" for x in differences),
                    caution="Counts are predictions, not accuracy. Review changed frames.")
    write_json(out/"comparison.json",comparison)
    print(json.dumps(comparison,indent=2),flush=True)
    return comparison
