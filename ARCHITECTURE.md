# Automatic License Plate Recognition (ALPR) — Architecture & Component Guide

This document describes the end-to-end architecture, data flow, and all components of the ALPR pipeline that runs when you execute `main.py`, plus the ML/Computer Vision models used and how they are (or can be) trained.

---

## 1. Architecture Flow Diagram

High-level flow from video input to CSV output:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                              AUTOMATIC LICENSE PLATE RECOGNITION PIPELINE                      │
└─────────────────────────────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐
  │ Video Input  │  highway-video.mp4
  │ cv2.VideoCap │
  └──────┬───────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────────────────────────────┐
  │  FRAME LOOP (main.py, lines 26–66)                                                        │
  │  for each frame: ret, frame = cap.read()                                                   │
  └──────────────────────────────────────────────────────────────────────────────────────────┘
         │
         ├─────────────────────────────────────────────────────────────────────────────────────┐
         │                                                                                     │
         ▼                                                                                     ▼
  ┌─────────────────────────┐                                                    ┌─────────────────────────────┐
  │ 1. VEHICLE DETECTION    │                                                    │ 3. LICENSE PLATE DETECTION  │
  │    YOLO('yolov8n.pt')   │                                                    │    YOLO('license_plate_      │
  │    coco_model(frame)[0] │                                                    │    detector.pt')             │
  │    → filter by vehicles │                                                    │    license_plate_detector()  │
  │    [2,3,5,7]            │                                                    │    → boxes per frame         │
  └───────────┬─────────────┘                                                    └──────────────┬──────────────┘
              │                                                                                  │
              ▼                                                                                  │
  ┌─────────────────────────┐                                                                    │
  │ 2. VEHICLE TRACKING     │                                                                    │
  │    SORT tracker         │◄───────────────────────────────────────────────────────────────────┤
  │    mot_tracker.update() │     (assign LP to car via get_car)                                 │
  │    → track_ids per box  │                                                                    │
  └───────────┬─────────────┘                                                                    │
              │                                                                                  │
              │     ┌─────────────────────────────────────────────────────────────────────────┐  │
              └────►│ 4. ASSIGN LP TO CAR  →  5. CROP LP  →  6. PREPROCESS  →  7. OCR (EasyOCR) │◄─┘
                   │    get_car()             frame[y1:y2,   gray + thresh    read_license_plate()
                   │                          x1:x2]                         (util.py)
                   └─────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
                   ┌─────────────────────────────────────────────────────────────────────────┐
                   │ 8. STORE RESULTS                                                        │
                   │    results[frame_nmr][car_id] = { car bbox, license_plate bbox, text }  │
                   └─────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
                   ┌─────────────────────────────────────────────────────────────────────────┐
                   │ 9. EXPORT CSV                                                           │
                   │    write_csv(results, './test.csv')  [util.write_csv]                   │
                   └─────────────────────────────────────────────────────────────────────────┘
```

**Mermaid version** (for renderers that support it):

```mermaid
flowchart TB
    subgraph Input
        A[Video: highway-video.mp4]
    end

    subgraph "Per-Frame Pipeline"
        B[Read Frame]
        C[Vehicle Detection - YOLOv8n]
        D[Filter vehicles 2,3,5,7]
        E[SORT Tracker - track_ids]
        F[License Plate Detection - license_plate_detector.pt]
        G[get_car - Assign LP to vehicle]
        H[Crop LP region]
        I[Preprocess: Gray + Threshold]
        J[EasyOCR - read_license_plate]
        K[Store in results dict]
    end

    subgraph Output
        L[write_csv - test.csv]
    end

    A --> B --> C --> D --> E
    B --> F --> G
    E --> G
    G --> H --> I --> J --> K
    K --> L
```

---

## 2. Component-by-Component Walkthrough (Start to Finish)

Execution starts in **`main.py`**. The following sections map each step to the actual code and functions.

### 2.1 Initialization (main.py, lines 1–21)

| Step | Code location | Description |
|------|----------------|-------------|
| Imports | `main.py` 1–6 | `ultralytics.YOLO`, `cv2`, `util` (get_car, read_license_plate, write_csv), `sort.sort.*` (SORT tracker). |
| Results storage | `main.py` 9 | `results = {}` — per-frame, per-car_id storage for final CSV. |
| Tracker | `main.py` 11–12 | `mot_tracker = Sort()` — SORT instance from [sort/sort.py](../sort/sort.py). |
| Vehicle model | `main.py` 14–15 | `coco_model = YOLO('yolov8n.pt')` — COCO-pretrained YOLOv8 nano for object detection. |
| LP model | `main.py` 15 | `license_plate_detector = YOLO('license_plate_detector.pt')` — custom YOLOv8 for license plate bounding boxes. |
| Video | `main.py` 18 | `cap = cv2.VideoCapture('highway-video.mp4')` — input video. |
| Vehicle classes | `main.py` 21 | `vehicles = [2, 3, 5, 7]` — COCO IDs: car(2), motorcycle(3), bus(5), truck(7). |

### 2.2 Frame loop (main.py, lines 24–66)

Each iteration:

1. **Read frame**  
   - `frame_nmr += 1`; `ret, frame = cap.read()`.  
   - If `not ret`, loop exits.  
   - `results[frame_nmr] = {}`.

2. **Vehicle detection**  
   - **Function/usage:** `coco_model(frame)[0]` (Ultralytics YOLO inference).  
   - **Output:** Detection object with `boxes.data.tolist()` → each row `[x1, y1, x2, y2, score, class_id]`.  
   - **Filter:** Keep only `class_id in vehicles` → `detections_` as `[x1, y1, x2, y2, score]`.

3. **Vehicle tracking**  
   - **Function:** [sort/sort.py — `Sort.update()`](../sort/sort.py) (line 212).  
   - **Call:** `track_ids = mot_tracker.update(np.asarray(detections_))`.  
   - **Output:** Array of `[xcar1, ycar1, xcar2, ycar2, car_id]` for each tracked vehicle.  
   - **Internal behavior:** Kalman prediction, IoU-based association ([`associate_detections_to_trackers`](../sort/sort.py)), creation/update of [`KalmanBoxTracker`](../sort/sort.py) instances.

4. **License plate detection**  
   - **Function/usage:** `license_plate_detector(frame)[0]` (same YOLO API).  
   - **Output:** `license_plates.boxes.data.tolist()` → each LP as `[x1, y1, x2, y2, score, class_id]`.

5. **Assign license plate to car**  
   - **Function:** [util.get_car()](util.py) (lines 134–162).  
   - **Call:** `xcar1, ycar1, xcar2, ycar2, car_id = get_car(license_plate, track_ids)`.  
   - **Logic:** Finds a vehicle box in `track_ids` that **contains** the LP box (LP inside vehicle bbox). Returns that vehicle’s coordinates and `car_id`, or `-1` for all if none found.

6. **Crop license plate**  
   - **Code:** `license_plate_crop = frame[int(y1):int(y2), int(x1):int(x2), :]` (main.py).  
   - **Input to next step:** RGB crop of the LP region.

7. **Preprocess for OCR**  
   - **Code (main.py):**  
     - `license_plate_crop_gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)`  
     - `_, license_plate_crop_thresh = cv2.threshold(license_plate_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)`  
   - **Output:** Binary (inverted) image passed to OCR.

8. **Read license plate text (OCR)**  
   - **Function:** [util.read_license_plate()](util.py) (lines 109–132).  
   - **Call:** `license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop_thresh)`.  
   - **Internal:** Uses EasyOCR `reader.readtext(license_plate_crop)`; normalizes text (upper, no spaces); validates with [util.license_complies_format()](util.py) (7-char format); converts with [util.format_license()](util.py) (character mappings). Returns `(text, score)` or `(None, None)`.

9. **Store results**  
   - **Code (main.py):** If `license_plate_text is not None`,  
     `results[frame_nmr][car_id] = { 'car': { bbox }, 'license_plate': { bbox, text, bbox_score, text_score } }`.

### 2.3 Export (main.py, line 69)

- **Function:** [util.write_csv()](util.py) (lines 23–56).  
- **Call:** `write_csv(results, './test.csv')`.  
- **Behavior:** Writes header then one row per `(frame_nmr, car_id)` with: frame_nmr, car_id, car_bbox, license_plate_bbox, license_plate_bbox_score, license_number, license_number_score.

---

## 3. Function Reference (Links to Code)

| Function | File | Purpose |
|----------|------|---------|
| `get_car(license_plate, vehicle_track_ids)` | [util.py L134–162](util.py) | Assigns an LP bbox to a vehicle track by containment. |
| `read_license_plate(license_plate_crop)` | [util.py L109–132](util.py) | EasyOCR + format check + character mapping; returns (text, score). |
| `license_complies_format(text)` | [util.py L60–82](util.py) | Validates 7-char plate format (e.g. 2 letters + 2 digits + 3 letters). |
| `format_license(text)` | [util.py L85–105](util.py) | Applies dict_char_to_int / dict_int_to_char for digit/letter correction. |
| `write_csv(results, output_path)` | [util.py L23–56](util.py) | Writes results dictionary to CSV. |
| `Sort.update(dets)` | [sort/sort.py L212–256](../sort/sort.py) | SORT update: predict, associate, update/create trackers; returns tracked boxes with IDs. |
| `associate_detections_to_trackers()` | [sort/sort.py L156–199](../sort/sort.py) | IoU-based matching between detections and tracker states. |
| `KalmanBoxTracker` | [sort/sort.py L94–154](../sort/sort.py) | Single-object Kalman state (bbox as center, scale, ratio); predict/update. |

---

## 4. ML and Computer Vision Models Used

### 4.1 Overview

| Model / component | Type | Role in pipeline |
|-------------------|------|------------------|
| **YOLOv8n (yolov8n.pt)** | Object detection (classification + bbox) | Detects vehicles (car, motorcycle, bus, truck). |
| **License plate detector (license_plate_detector.pt)** | Object detection (bbox only) | Detects license plate bounding boxes. |
| **EasyOCR** | OCR (text recognition) | Reads text from cropped, preprocessed LP image. |
| **SORT** | Multi-object tracking | Assigns stable IDs to vehicles across frames (not a neural network). |

### 4.2 How they are trained (or used)

- **YOLOv8n (yolov8n.pt)**  
  - **Pre-trained** by Ultralytics on **COCO**.  
  - This project **does not train** it; it is only loaded and used for inference.  
  - Training (if you wanted to do it) would be with Ultralytics’ `model.train(data=..., epochs=...)` on a dataset in YOLO format.

- **License plate detector (license_plate_detector.pt)**  
  - **Custom-trained** with YOLOv8 (e.g. Ultralytics) on a license-plate dataset.  
  - README references a dataset on [Roboflow](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/4).  
  - Typical process: annotate LP bboxes → export in YOLO format → train with `YOLO('yolov8n.pt').train(data='dataset.yaml', ...)` → save best weights as `license_plate_detector.pt`.  
  - This repo **only runs inference** with the provided `.pt` file; no training script is in the repo.

- **EasyOCR**  
  - **Pre-trained** model; the project uses `easyocr.Reader(['en'], gpu=False)` and never trains it.  
  - Used only for `reader.readtext(...)` in [util.read_license_plate()](util.py).

- **SORT**  
  - **Not ML:** it uses Kalman filters and IoU association. No training; only tuned by parameters (`max_age`, `min_hits`, `iou_threshold`).

---

## 5. Model Files: yolov8n.pt and license_plate_detector.pt

### 5.1 yolov8n.pt

- **What it is:** Pre-trained **YOLOv8 nano** weights from Ultralytics.  
- **Architecture:** YOLOv8 object detection (backbone + neck + detection head); “n” = nano (smallest, fastest).  
- **Training:** Trained on **COCO** (80 classes). This project uses only classes **2, 3, 5, 7** (car, motorcycle, bus, truck).  
- **Loading:** `YOLO('yolov8n.pt')` — Ultralytics downloads it from their hub if not present.  
- **Usage in code:** `coco_model(frame)[0]` → get first image’s results; then `boxes.data.tolist()` and filter by `vehicles`.

### 5.2 license_plate_detector.pt

- **What it is:** A **custom YOLOv8** model trained to detect **license plate bounding boxes** (typically one class: “license_plate”).  
- **Training (as per README):** Trained with YOLOv8 on a license plate dataset (e.g. [Roboflow LP dataset](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/4)); model file linked in README (Google Drive).  
- **Loading:** `YOLO('license_plate_detector.pt')` — expects the file in the project directory (or path you pass).  
- **Usage in code:** `license_plate_detector(frame)[0]` → one set of detections per frame; each detection is one LP bbox (`x1, y1, x2, y2, score, class_id`).  
- **Role:** Provides the regions that are then cropped, preprocessed, and passed to EasyOCR in [util.read_license_plate()](util.py).

---

## 6. Optional Post-Processing Scripts (Not in main.py)

These run **after** `main.py` and are not part of the “currently executed” pipeline from start to finish when you only run `main.py`:

- **add_missing_data.py**  
  - Reads `test.csv`, interpolates car and license_plate bboxes for missing frame numbers per car_id, writes `test_interpolated.csv`.  
  - Uses [scipy.interpolate.interp1d](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html) for linear interpolation.

- **visualize.py**  
  - Reads `test_interpolated.csv` and the same video, draws car borders, LP rectangles, and overlays best license crop + text per car; writes a new video (e.g. `out.mp4`).

Including them in the diagram or “start to finish” is optional; the core execution path is: **Video → main.py (detect → track → assign → crop → preprocess → OCR → store) → write_csv → test.csv**.

---

## 7. Summary

- **Entry point:** [main.py](main.py) — loads two YOLO models and SORT, then runs a per-frame pipeline: vehicle detection → SORT tracking → license plate detection → assignment to car ([get_car](util.py)) → crop → grayscale + threshold → OCR ([read_license_plate](util.py)) → store → [write_csv](util.py) to `test.csv`.  
- **Models:** **yolov8n.pt** = COCO-pretrained vehicles; **license_plate_detector.pt** = custom YOLOv8 for LP bboxes; **EasyOCR** = pre-trained OCR; **SORT** = non-ML tracker.  
- **Training:** Only the license plate detector is custom-trained (outside this repo); YOLOv8n and EasyOCR are used as pre-trained; SORT is parameter-driven, not trained.

All links above point to the actual functions and line ranges in the repository.
