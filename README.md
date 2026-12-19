# Staff Tag Tracking System

A hybrid computer vision system for detecting staff presence and estimating staff locations in top-view video.

Built with Python, OpenCV, YOLO11, and OpenVINO, the system combines visual staff-tag detection with person re-identification (ReID) and temporal tracking. It processes videos locally on a CPU and exports frame-level predictions, staff presence intervals, and annotated video with XY coordinates.

## Features

- **Multi-template tag detection** — coarse-to-fine matching across rotation, scale, aspect ratio, and perspective variations.
- **Adaptive frame sampling** — increases sampling frequency during rapid motion and reduces unnecessary inference in static scenes.
- **Person detection** — combines general YOLO11n with a specialized top-view YOLO11n model and local region-of-interest (ROI) detection.
- **Tag-to-person association** — identifies the staff candidate using tag evidence, person detections, and spatial consistency.
- **Temporal tracking** — combines optical flow, motion prediction, appearance matching, and person re-identification to maintain the staff trajectory across short detection gaps.
- **Optional body reacquisition** — local Florence-2 for difficult person detection cases.
- **Structured output** — exports one prediction per source frame, presence intervals, person bounding boxes, tag locations, and annotated video.

## Architecture

```mermaid
flowchart TD
    A["Input video + tag templates"] --> B["Motion-adaptive sampling"]
    B --> C["OpenCV coarse-to-fine template matching"]
    C --> D["General YOLO11n person support"]
    D --> E["Tag candidate ranking and acceptance"]
    E --> F["Top-view YOLO11n + ROI person detection"]
    F --> G["Tag-to-person association"]
    E --> H["Independent tag optical flow"]
    G --> I["ROI tracking + motion and appearance matching"]
    H --> I
    I --> J["OSNet ReID identity verification"]
    J --> K["Short-gap interpolation"]
    K --> L["Frame predictions + presence intervals + annotated video"]
```

### Core pipeline

| Stage | Implementation |
|---|---|
| Sampling | Frame differencing and motion scoring; adaptive intervals of 0.50, 0.20, and 0.12 seconds |
| Tag detection | OpenCV normalized template matching, transformed reference templates, motion-weighted candidate ranking |
| Person detection | General YOLO11n for candidate support; specialized top-view YOLO11n for body localization |
| Association | Tag position, person-box geometry, and ambiguity checks |
| Tag tracking | Lucas–Kanade optical flow with forward/backward consistency checks |
| Staff tracking | Motion prediction, ROI re-detection, color appearance matching, and short-gap interpolation |
| Re-identification | OpenVINO OSNet-based person embeddings and cosine similarity against directly tag-associated reference observations |
| Export | Frame-level CSV, presence intervals, original-image XY coordinates, annotated MP4, and run diagnostics |

The recommended pipeline uses ROI-based temporal tracking with ReID enabled and a minimum cosine similarity of **0.45**. Florence-2 is available as an optional body reacquisition stage.

## Project structure

```text
staff-tag-tracking-system/
├── main.py                     # Main command-line entry point
├── staff_tracker/
│   ├── __init__.py
│   ├── cli.py                  # Command-line arguments
│   ├── config.py               # Model paths and inference configuration
│   ├── pipeline.py             # End-to-end processing orchestration
│   ├── sampling.py             # Motion-adaptive frame sampling
│   ├── tag_detector.py         # Multi-template tag detection
│   ├── fusion.py               # Tag ranking with person support
│   ├── tag_flow.py             # Tag acceptance and optical flow
│   ├── person_detector.py       # Top-view and ROI person detection
│   ├── geometry.py              # Bounding-box and appearance utilities
│   ├── tracking.py             # ROI-based staff tracking
│   ├── reid.py                 # OpenVINO appearance embeddings
│   ├── florence.py             # Optional Florence-2 body reacquisition
│   ├── repair.py               # Short-gap repair
│   ├── export.py               # CSV and annotated video export
│   └── io_utils.py             # File I/O and checksum utilities
├── assets/templates/           # Reference staff-tag images
├── data/                       # Input videos (local)
├── models/                     # Downloaded model checkpoints (local)
├── scripts/download_reid.py    # ReID model downloader
├── reproduction/               # Sample replay and comparison data
├── tests/                      # Model-independent unit tests
├── requirements.txt
├── requirements-reid.txt
├── requirements-florence.txt
├── requirements-replay.txt
└── README.md
```

## Installation

### 1. Create a Python virtual environment

Open PowerShell in the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-reid.txt
```

### 2. Prepare model checkpoints

Place the following YOLO model checkpoints in the `models/` directory:

| Model | File | Purpose |
|---|---|---|
| [YOLO11n](https://docs.ultralytics.com/models/yolo11/) | `yolo11n.pt` | General person detection |
| [UPCT Top-View YOLO11n](https://zenodo.org/records/15731095) | `Yolo_v11_n.pt` | Overhead person detection |

Download the OpenVINO ReID model using the provided script:

```powershell
.\.venv\Scripts\python.exe scripts/download_reid.py
```

The script downloads and verifies the ReID checkpoint. The resulting model directory should contain:

```text
models/
├── yolo11n.pt
├── Yolo_v11_n.pt
└── reid/
    ├── person-reidentification-retail-0288.xml
    └── person-reidentification-retail-0288.bin
```

See [models/README.md](models/README.md) for model references.

FFmpeg is recommended for H.264 video export. OpenCV provides an MP4 fallback. No API key is required for local inference.

### 3. Prepare input data

- Place your input video in `data/`, or provide its path directly.
- Keep the reference tag images in `assets/templates/`, or provide a custom template directory containing tightly cropped tag images.

## Usage

### Recommended: staff detection and tracking with ReID

```powershell
.\.venv\Scripts\python.exe main.py run --video data/sample.mp4 --reid --reid-min-sim 0.45 --output outputs/staff_tracking
```

### Process a new video

```powershell
.\.venv\Scripts\python.exe main.py run --video data/test.mp4 --reid --reid-min-sim 0.45 --output outputs/test_run
```

The `run` command performs fresh detection, association, tracking, and export on the specified input video.

### Run with custom tag templates

```powershell
.\.venv\Scripts\python.exe main.py run --video data/test.mp4 --templates assets/custom_templates --reid --reid-min-sim 0.45 --output outputs/custom_run
```

### Common options

| Argument | Description |
|---|---|
| `--video PATH` | Input video path |
| `--output PATH` | Output directory |
| `--reid` | Enable person re-identification |
| `--reid-min-sim 0.45` | Recommended minimum ReID cosine similarity |
| `--device cpu` | Run detection on CPU (default) |
| `--threads 4` | CPU thread configuration (default) |
| `--sampling fixed` | Use fixed 0.20-second sampling instead of adaptive sampling |
| `--templates PATH` | Custom reference template directory |
| `--template-scale 1.0` | Adjust template sizes for different projected tag dimensions |
| `--no-video` | Export numerical results without rendering video |

View all available arguments:

```powershell
.\.venv\Scripts\python.exe main.py run --help
```

## Outputs

Each fresh run generates an output directory similar to:

```text
outputs/staff_tracking/
├── staff_tracking_final.mp4
├── staff_frame_predictions.csv
├── staff_presence_intervals.csv
├── frame_states.csv
├── summary.json
└── diagnostics/
    ├── sampling_schedule.csv
    ├── tag_candidates.csv
    └── run_config.json
```

| Output | Description |
|---|---|
| `staff_frame_predictions.csv` | Frame-level staff presence prediction, person bounding box, XY coordinates, and evidence type |
| `staff_presence_intervals.csv` | Consecutive positive frame predictions grouped into time intervals |
| `staff_tracking_final.mp4` | Annotated video at the original frame rate |
| `frame_states.csv` | Intermediate detection and tracking states |
| `summary.json` | Input metadata, candidate frame count, duration, and processing time |
| `diagnostics/` | Sampling, detection, configuration, and tracking diagnostics |

### Coordinate system

The `staff_x_px` and `staff_y_px` columns represent the center of the visible person bounding box in original image pixels:

```text
x = (x1 + x2) / 2
y = (y1 + y2) / 2
```

The origin is the top-left corner of the source image. The x-axis increases rightward and the y-axis increases downward. Tag coordinates (`tag_x_px`, `tag_y_px`) are exported independently.

Frame indices are zero-based. A presence prediction of `1` indicates a staff-body candidate; `0` indicates no positive prediction. Presence intervals use inclusive start/end frame indices and exclusive end timestamps.

### Video annotations

| Annotation | Meaning |
|---|---|
| Purple rectangle | Staff body candidate |
| Purple square | Staff bounding-box center (XY) |
| Green/orange ring | Direct tag candidate evidence |
| Blue ring | Optical-flow tag estimate |
| Dashed body box | Interpolated body location |

## Optional experiments

### Florence-2 body reacquisition

Uses a local vision-language model to recover difficult person candidates near directly observed tags.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-florence.txt
.\.venv\Scripts\python.exe main.py run --video data/test.mp4 --reid --reid-min-sim 0.45 --florence --output outputs/florence_run
```

The default policy processes up to eight eligible misses. Use `--florence-max-calls 0` to evaluate all eligible misses, or `--florence-offline` to use cached model files only.

### Original sample comparison and replay

When the original assessment clip and recorded reproduction data are available, the project supports a controlled comparison using the same tag evidence.

Compare the original ROI tracker with and without ReID:

```powershell
.\.venv\Scripts\python.exe main.py reid-test --video data/sample.mp4 --reid-min-sim 0.45 --output outputs/reid_ab
```

Re-render the recorded sample outputs without running model inference:

```powershell
.\.venv\Scripts\python.exe main.py replay --video data/sample.mp4 --output outputs/replay
```

The comparison and replay commands require the original sample; use `run` for new videos.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The test suite covers adaptive sampling, tag acceptance, person association, ReID matching, ambiguity handling, interpolation, and sample reproduction.

## Development approach

The system evolved through several experimental directions:

| Approach | Engineering decision |
|---|---|
| YOLOE visual-prompt detection | Replaced due to inconsistent detection of very small tags |
| Image enhancement and tiled inference | Explored to improve small-object detection; repeated inference was computationally expensive |
| Traditional computer vision | Adopted multi-template matching and motion-weighted search for tag localization |
| General and overhead person detection | Combined the tag detector with YOLO-based body localization and ROI search |
| Temporal tracking | Added optical flow, motion-adaptive sampling, and short-gap interpolation |
| Vision-language models | Explored Gemini and local Florence-2 for difficult body localization; retained Florence-2 as an optional stage |
| Person re-identification | Integrated local OpenVINO appearance embeddings to strengthen identity consistency during ROI tracking |

The published implementation focuses on the selected ROI-based ReID pipeline.

## Technologies

- **Computer vision:** Python, OpenCV, NumPy
- **Object detection:** Ultralytics YOLO11 and UPCT top-view YOLO11
- **Person re-identification:** OpenVINO, OSNet-based person-reidentification-retail-0288
- **Vision-language model:** Florence-2 (optional)
- **Video processing and rendering:** FFmpeg, OpenCV, Pillow

## Model references

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [UPCT Top-View Detection Models](https://zenodo.org/records/15731095)
- [Open Model Zoo: person-reidentification-retail-0288](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/intel/person-reidentification-retail-0288)
- [Florence-2 Base FT](https://huggingface.co/florence-community/Florence-2-base-ft)
- [OpenCV](https://opencv.org/)

Model checkpoints, virtual environments, input videos, and generated outputs are local assets. The default reference templates were derived from the development clip. Third-party models remain subject to their respective licenses.
