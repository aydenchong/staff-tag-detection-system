# Reference tag templates

`tag_view_01.png` (19 × 13 pixels) and `tag_view_02.png` (19 × 10 pixels) are the two native grayscale badge patches frozen during development on the provided clip (frames 815 and 425, respectively). Rotation, size, vertical compression and mild perspective distortions are generated in memory. They are examples of the target appearance, not a list of expected tag coordinates or frames for inference.

Because both templates were derived from the provided sample, the submitted sample is development data, not an independent holdout test. On a new camera or resolution, supply a tightly cropped tag-only reference image via `--templates PATH` (directory of small image files), or adjust `--template-scale`. The default scale of 1.0 preserves the submitted pipeline's template sizes. Matching may fail for substantial changes in angle, illumination, or projected size.
