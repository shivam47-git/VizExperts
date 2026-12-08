# CAD vs photo part presence

A CPU-only CLI for classifying each stencil as `PRESENT`, `ABSENT`, or `NOT_VERIFIABLE`. Problem 2 covers position and dimension checks in [the architecture document](docs/problem2_architecture.md).

## Setup and run

Use Python 3.10–3.13. Preserve the supplied filenames and keep each CAD, mask, JSON, and its real photos together.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --data /path/to/cases --out ./outputs
```

The scanner supports `<case>_Real.jpeg`, `<case>_CAD.png`, `<case>_Mask.png`, and `<case>_PartNamesToPixelMap.json`. It also supports `BG_*`, `FG_*`, `Mask_*`, and a JSON table grouped by folder or by shared upload prefix. Sibling `TestImage` variants get separate results and use the uniquely matched base photo where available. To disable that behavior, use `--no-auto-reference`. Use `--reference <image>` for a batch of closely framed images sharing a known-good view. Use `--config <yaml>` to switch configurations and `--debug` for detailed registration diagnostics. All images are read and evaluated locally.

Each per-image output folder contains `overlay_cad.png`, `overlay_real.png`, `absent_only.png`, a side-by-side `summary_*.png`, `report_*.json`, `report_*.csv`, and a `debug/` folder with the mask, registration preview, ROI/ring and cue maps. The batch summary lists successes and failures. Exit code 1 means some cases failed and the pipeline continued.

## Method and limits

Integer stencil labels are audited, cleaned for JPEG noise, and moved from the CAD frame into the real frame with nearest-neighbor sampling. Alignment tests identity against the photo edges, then tries ECC on silhouette or edge maps and ORB/RANSAC. The per-part search measures a projected contour against real edges, plus texture and Lab contrast between the part and its immediate surroundings. When a stencil covers the local background, a dominant larger supporting surface provides the local contrast sample and is identified in the report. A validated same-view reference adds pixel-change evidence and checks how much reference edge structure remains. Large surfaces skip local translation for runtime and use the global projection. Weak alignment, out-of-frame projections, hidden stencils and inconclusive scores carry separate reasons. Confidence values are heuristic, and the placement proxy is a translated-template comparison.

Lossy masks with adjacent IDs can make some pixel labels ambiguous even after cleaning. Similar textures, strong reflections, changes to a known-good reference, repeated patterns and different face depths can mislead a local cue. A single global homography approximates the projection when camera viewpoints are close. Under larger viewpoint changes, inspect the alignment preview and use the 3D pose approach in Problem 2. Pixel change in an edited image can include paint, a moved part, or occlusion. Annotate ambiguous edits separately when making an accuracy table. DINO is optional in the brief and the `--use-dino` option currently falls back to the classical CPU baseline.

## Tests and calibration

```sh
python -m unittest discover -s tests -v
PARTCHECK_SAMPLE_DATA=/path/to/cases python -m unittest discover -s tests -v
```

The first command checks mask cleanup, discovery, batch continuation and complete reports for a generated assembly. The environment variable adds an end-to-end run over a supplied data root.

Create a truth CSV with `case,stencil_value,expected` from reviewed photo observations. For test variants, inspect the reference difference and label only stencils whose visibility and expected class can be supported. Keep views of the same physical assembly in the same split. Fit on calibration reports, run the CLI again with the fitted configuration, and evaluate separately labeled cases with a fresh output directory.

```sh
python evaluate.py --reports ./outputs --truth calibration.csv --fit calibrated.yaml
python run.py --data /path/to/evaluation --out ./evaluation_outputs --config calibrated.yaml
python evaluate.py --reports ./evaluation_outputs --truth evaluation.csv
```

The fitting tool selects a pair of fused-score thresholds on a fixed grid using balanced present/absent accuracy. It requires labeled examples of each status and prints calibration results as in-sample. The checked-in thresholds are provisional until labeled real inputs can be evaluated.

| Verification input | Present | Absent | Not verifiable |
| --- | ---: | ---: | ---: |
| Generated baseline fixture | 2 | 0 | 1 |
| Generated fixture with one part removed | 1 | 1 | 1 |

The fixture results above validate the pipeline and output formats. The supplied back-view BMP audit found a 2,902 × 2,176 raster with stencils encoded in the red channel. Of 32 listed IDs, 22 had visible pixels. The displayed back photo shows empty holes at the expected locations of stencils 30 and 31 and visible bolts at 28 and 29. These are manual observations from the chat preview and stencil centroids. Dataset calibration and real-case screenshots require the original photo and CAD files in the workspace.
