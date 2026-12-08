# Problem 2 · Position and dimension verification

For each visible component, compare geometry measured from the photo with geometry projected from the registered 3D CAD model. An inspection job needs calibrated camera intrinsics, assembly geometry with stable part IDs, a photo or synchronized views, and inspection tolerances for the part features being measured.

```mermaid
flowchart LR
    A["Real image or synchronized views"] --> B["Undistort and normalize"]
    C["3D CAD, part IDs, and tolerances"] --> D["Global CAD-to-camera pose"]
    B --> D
    D --> E["Render expected part geometry"]
    E --> F["Detect and match observed instances"]
    B --> F
    E --> G["Measure position, size, and orientation"]
    F --> G
    C --> H["Tolerances and uncertainty"]
    G --> H
    H --> I["Verdicts, overlays, and operator review"]
```

## Pipeline and components

1. **Preprocess.** Undistort with the camera calibration and preserve a mapping back to the original pixels. Normalize lighting where helpful, associate frames with camera and rig calibration, and ingest depth when the inspection uses it.
2. **Estimate pose.** Match stable box corners, fiducials, or known fixed mounting features to their 3D CAD coordinates and solve PnP with RANSAC. Prefer anchors independent of the parts under inspection. Refine against rendered edges or silhouettes, then estimate pose and registration uncertainty from reprojection residuals and resampled or repeated observations. A synthetic-trained pose network can propose hypotheses when anchors are hard to identify.
3. **Render expected geometry.** Use the camera intrinsics and pose to rasterize visible per-part masks and compute projected centroids, bounding boxes, fitted ellipse axes, and feature landmarks. Preserve depth ordering to estimate occlusion and clipping. For measurement, use the CAD feature that corresponds to the specification, such as a bolt head’s across-flats dimension or a slot centerline.
4. **Localize actual parts.** Fine-tune Mask2Former or prompt a SAM-based detector with a sufficiently wide projected search region. Use an independent image segmentation or edge fit to estimate observed geometry. Assign repeated instances to expected slots using Hungarian matching with position, appearance, visibility, and a cost for leaving matches unassigned. Retain ambiguous assignments for review and check relative neighbor layout to catch swaps and global pose errors.
5. **Measure.** Report centroid displacement in pixels and relative to expected part size, visible-mask IoU, observed-to-expected size and area ratios, and orientation error modulo the part’s symmetry. For example, hex-head orientation repeats every 60 degrees. Compare relative spacing as a secondary check. Convert image points to millimeters on a calibrated plane using a fiducial or a separately known dimension such as across-flats of a reference bolt. Single-view metric checks require the features to lie on a known plane. Use stereo, depth or multi-view triangulation for height, out-of-plane offsets and full 3D dimensions.
6. **Apply tolerances.** Read per-feature position in mm, size in mm or percentage, and orientation in degrees from configuration or CAD GD&T metadata. Propagate camera, pose, segmentation, and scale error into the measured interval. Assign `OK` when the interval lies inside the tolerance, `MISPLACED` or `WRONG_SIZE` when it lies outside, and `UNCERTAIN` when the interval overlaps the boundary or visibility is inadequate. Use `MISSING` when absence evidence is strong at an observable slot. Keep individual feature errors visible when multiple defects apply.
7. **Report.** Store expected and observed masks, measured errors and units, tolerances, uncertainty, and the reason for review. Show both outlines and optional centroid vectors in the overlay.

## Data, training, and evaluation

Generate labeled CAD renders with randomized camera pose, backgrounds, illumination, material roughness, and motion blur. Inject single and combined missing, shifted, rotated, and wrong-size instances. Add real images that cover manufacturing variation with independently measured displacement and size, plus negative examples with reflective surfaces and partial occlusion. Split by physical assembly and capture session before augmentation, then validate camera-level reproducibility. Track precision, recall, and abstention coverage per defect, instance-match accuracy, localization error and size error in mm, and tolerance false-pass and false-fail rates.

## Failure modes

| Cause | Mitigation |
| --- | --- |
| Occlusion or clipped geometry | Use visible-fraction estimates, another view, or operator review. |
| Reflective metal or lighting drift | Use diffuse fixed lighting, exposure checks, polarization where practical, and geometry cues. |
| Textured backgrounds or color differences | Limit matching to the assembly, use fiducials, and align on edges and silhouettes. |
| Repeated identical parts | Match one-to-one, retain unmatched slots, and check relative layout. |
| Pose or calibration drift | Verify reprojection residuals and fiducial scale, propagate uncertainty, and re-calibrate the rig. |

## Deployment

Mount the camera and lighting in a fixed rig and record calibration versions. Put jobs behind a local batch API, retain the source IDs and reports, and present overlays in an operator dashboard. Store reviewed corrections with the camera, model and calibration versions for validation and model updates.

## Included placement proxy

Problem 1 saves the local refinement displacement and the IoU between the projected stencil before and after the shift under `placement_proxy`. These scores quantify how far the evidence search moved a template. Comparing independently segmented observed geometry with the CAD projection is the next measurement step.
