"""Optional, within-clip person appearance matching (OpenVINO OSNet).

Embeddings are held only in RAM for a tag-anchored trajectory. They are
never used for face recognition, cross-video identity, or tag detection.
"""
from pathlib import Path
import time
import numpy as np
from .geometry import clip_box

def normalize(vector):
    if vector is None:
        return None
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    length = float(np.linalg.norm(vector))
    if not length > 1e-8 or not np.isfinite(length) or not np.all(np.isfinite(vector)):
        return None
    return vector / length

def gallery_similarity(gallery, vector):
    """Best cosine among bounded references from actual tag-linked bodies."""
    if vector is None or not gallery:
        return None
    v = normalize(vector)
    if v is None:
        return None
    return max(float(np.clip(np.dot(ref, v), -1., 1.)) for ref in gallery)

def add_anchor(gallery, vector, limit=3):
    """Only direct tag observations can update the gallery."""
    v = normalize(vector)
    if v is None:
        return list(gallery)
    return [*gallery, v][-limit:]

def blend_score(histogram, cosine, motion, overlap):
    base = .55 * histogram + .30 * motion + .15 * overlap
    if cosine is None:
        return base
    return .55 * base + .45 * max(0., cosine)

class ReIDEncoder:
    def __init__(self, xml: Path, threads=4):
        try:
            import openvino as ov
            import cv2
        except ImportError as exc:
            raise RuntimeError("Install requirements-reid.txt before enabling ReID.") from exc
        if not xml.is_file() or not xml.with_suffix(".bin").is_file():
            raise FileNotFoundError("ReID weights missing. Run python scripts/download_reid.py")
        self.cv2 = cv2
        self.core = ov.Core()
        model = self.core.read_model(str(xml))
        self.compiled = self.core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": threads})
        if tuple(self.compiled.input(0).shape) != (1, 3, 256, 128):
            raise ValueError("Expected person-reidentification-retail-0288 input shape")
        self.input_dtype = (np.uint8 if self.compiled.input(0).get_element_type() == ov.Type.u8 else np.float32)
        self.request = self.compiled.create_infer_request()
        self.calls = 0
        self.seconds = 0.
        self.frame = None
        self.cache = {}

    def encode(self, frame, box):
        if self.frame is not frame:
            self.frame = frame
            self.cache.clear()
        h, w = frame.shape[:2]
        clipped = clip_box(box, w, h)
        if clipped is None:
            return None
        x1,y1,x2,y2 = (int(round(v)) for v in clipped)
        if min(x2-x1,y2-y1) < 12:
            return None
        key = x1,y1,x2,y2
        if key in self.cache:
            return self.cache[key]
        # OMZ model expects BGR pixels in NCHW, whole person crop.
        crop = frame[y1:y2, x1:x2]
        resize = self.cv2.resize(crop, (128,256), interpolation=self.cv2.INTER_LINEAR)
        data = np.ascontiguousarray(resize.transpose(2,0,1)[None], dtype=self.input_dtype)
        t = time.perf_counter()
        self.request.infer({0:data})
        result = self.request.get_output_tensor(0).data
        self.seconds += time.perf_counter()-t
        self.calls += 1
        if result.size != 256:
            raise ValueError("Unexpected ReID embedding dimension")
        vector = normalize(result)
        self.cache[key] = vector
        return vector
