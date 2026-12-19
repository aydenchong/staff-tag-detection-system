"""Default parameters from the selected adaptive CV/YOLO tracking experiment."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class TrackingConfig:
    templates: Path = ROOT / 'assets' / 'templates'
    template_scale: float = 1.0
    fusion_model: Path = ROOT / 'models' / 'yolo11n.pt'
    weights: Path = ROOT / 'models' / 'Yolo_v11_n.pt'
    device: str = 'cpu'
    threads: int = 4
    # Sampling
    window: tuple[float, float] | None = None
    fixed_interval: float = 0.20
    slow_interval: float = 0.50
    medium_interval: float = 0.20
    fast_interval: float = 0.12
    medium_motion: float = 0.16
    high_motion: float = 0.30
    pixel_delta: float = 18.0
    ema_alpha: float = 0.5
    # General COCO person support for tag ranking
    fusion_imgsz: int = 960
    fusion_conf: float = 0.20
    margin: float = 0.35
    person_weight: float = 0.25
    static_rescue: float = 0.50
    seed_top: int = 5
    top_candidates: int = 5
    refine_radius: int = 16
    # Specialized overhead detector and ROI search
    imgsz: int = 960
    person_conf: float = 0.03
    roi_size: int = 384
    roi_imgsz: int = 640
    roi_conf: float = 0.03
    # Optional deep appearance matching; CPU-only. Disabled by default.
    reid: bool = False
    reid_model: Path = ROOT / "models" / "reid" / "person-reidentification-retail-0288.xml"
    reid_min_similarity: float = 0.70
    reid_strong_similarity: float = 0.88
    reid_grace_seconds: float = 0.24
    # Body continuation
    recheck_seconds: float = 0.12
    max_tag_gap: float = 1.50
    tentative_gap: float = 0.40
    min_body_appearance: float = 0.63
    ambiguity_margin: float = 0.075
    max_speed: float = 50.0
    require_two: bool = False
    strong_tag_score: float = 0.85
    strong_tag_appearance: float = 0.85
    strong_person_conf: float = 0.15
    strong_inset: float = 0.05


@dataclass
class FlorenceConfig:
    model: str = 'florence-community/Florence-2-base-ft'
    device: str = 'cpu'
    threads: int = 4
    offline: bool = False
    task: str = 'ovd'
    query: str = 'person'
    roi_size: int = 384
    max_tokens: int = 96
    beams: int = 1
    min_inset: float = 0.015
    max_calls: int = 8
    max_bridge_frames: int = 6
