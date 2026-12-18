# ADAS object detection on BDD100K: YOLOv11m vs Faster R-CNN

Comparison of a single-stage detector (**YOLOv11m**, Ultralytics) and a two-stage detector
(**Faster R-CNN ResNet50-FPN**, Detectron2) for the perception stack of an Advanced Driver
Assistance System, trained and evaluated on the **BDD100K** driving dataset.

The question is the one an ADAS designer has to answer: how much accuracy does each detector
give on urban road users (cars, pedestrians, traffic lights, traffic signs, ...) and at what
latency, given that functions such as Autonomous Emergency Braking need a decision within a
few tens of milliseconds.

Authors: **Lorenzo Faoro** and **Enrico Gennari**, University of Parma (UniPR) / MUNER.

The full write-up is in [`docs/technical_report.pdf`](docs/technical_report.pdf).

## Repository layout

```
.
├── docs/
│   └── technical_report.pdf          # 3-page technical report
├── notebooks/
│   ├── yolov11m_phase1_baseline_640.ipynb   # YOLOv11m, phase 1 (Colab, A100)
│   ├── yolov11m_phase2_finetune_1280.ipynb  # YOLOv11m, phase 2
│   ├── yolov11m_phase3_augmentation.ipynb   # YOLOv11m, phase 3
│   └── faster_rcnn_r50_fpn_detectron2.ipynb # Faster R-CNN (Kaggle, P100)
├── scripts/
│   └── bdd100k_to_yolo.py            # BDD100K JSON labels -> YOLO .txt labels
├── results/
│   └── figures/                      # benchmark and comparison plots
├── requirements.txt
└── LICENSE
```

The YOLO notebooks are written for Google Colab, the Faster R-CNN one for Kaggle (text and
comments in Italian). Outputs have been
cleared: they mixed several runs and showed dataset images, which are not redistributed.

## Method

**Classes (10):** bicycle, bus, car, motorcycle, pedestrian, rider, traffic light,
traffic sign, train, truck. Both detectors use the same subset of BDD100K in YOLO format
(one `.txt` per image, `class x_center y_center width height`, normalised): 20 000 training
and 2 000 validation images, taken from a YOLO-format copy of BDD100K published on Kaggle
(see [Dataset](#dataset)). [`scripts/bdd100k_to_yolo.py`](scripts/bdd100k_to_yolo.py) builds
the same format from the official BDD100K labels.

> **Class IDs.** The YOLO labels of this project number the classes in **alphabetical
> order**, which is *not* the order of the official BDD100K detection categories. Any label
> file, `data.yaml` or evaluation code used with these models must follow the left column.
>
> | ID | This project (alphabetical) | Official BDD100K order |
> |---|---|---|
> | 0 | bicycle | pedestrian (person) |
> | 1 | bus | rider |
> | 2 | car | car |
> | 3 | motorcycle | truck |
> | 4 | pedestrian | bus |
> | 5 | rider | train |
> | 6 | traffic light | motorcycle (motor) |
> | 7 | traffic sign | bicycle (bike) |
> | 8 | train | traffic light |
> | 9 | truck | traffic sign |
>
> The per-class instance counts of the validation set confirm the alphabetical order
> (e.g. ID 8 has 3 instances, ID 6 has 5 368).

**YOLOv11m: three-phase pipeline**

| Phase | Input size | What changes | Notebook |
|---|---|---|---|
| 1. Baseline | 640 | From COCO-pretrained `yolo11m.pt`, AdamW `lr0` 0.001, batch 32, 20 epochs, strong augmentation (copy-paste 0.2, mixup 0.1) | [`yolov11m_phase1_baseline_640.ipynb`](notebooks/yolov11m_phase1_baseline_640.ipynb) |
| 2. High-resolution fine-tuning | 1280 | From phase 1 `best.pt` at double resolution, to keep small and distant objects; AdamW `lr0` 0.0005, batch 16, 20 epochs, `box` 10 / `cls` 1.0 | [`yolov11m_phase2_finetune_1280.ipynb`](notebooks/yolov11m_phase2_finetune_1280.ipynb) |
| 3. Targeted augmentation | 1280 | 5 epochs from phase 2 with stronger HSV jitter, less mosaic, copy-paste, NMS IoU 0.5 | [`yolov11m_phase3_augmentation.ipynb`](notebooks/yolov11m_phase3_augmentation.ipynb) |

Phase 3 hyper-parameters:

| Parameter | Phase 2 | Phase 3 | Why |
|---|---|---|---|
| `lrf` | 0.01 | 0.001 | stronger final decay |
| `weight_decay` | 0.0005 | 0.001 | fewer duplicate car detections |
| `hsv_v` / `hsv_s` | 0.4 / 0.7 | 0.6 / 0.8 | more lighting variation, night scenes |
| `mosaic` | 1.0 | 0.7 | do not fragment small objects |
| `copy_paste` | 0.0 | 0.3 | more instances of rare classes |
| `iou` (NMS) | default | 0.5 | fewer duplicate boxes |

Optimizer AdamW, `lr0` 0.0005, batch 16 on an NVIDIA A100 40 GB.

**Faster R-CNN** ([`faster_rcnn_r50_fpn_detectron2.ipynb`](notebooks/faster_rcnn_r50_fpn_detectron2.ipynb)):
Detectron2 `faster_rcnn_R_50_FPN_3x` (ResNet-50 + FPN, region proposal network, then
classification and box refinement), COCO-pretrained. The YOLO labels are converted to COCO
format; 8 epochs (20 000 iterations), batch 8, SGD with base LR 0.001 and decay at 14 000 and
18 000 iterations, multi-scale training (short side 640-800 px), test at 800 px, Kaggle
Tesla P100 16 GB (about 7 hours). This notebook is the first, shorter training run; the
notebook of the final run reported in the technical report is no longer available.

## Results

Results on the 2 000-image validation split:

| Metric | YOLOv11m phase 2 (1280 px) | YOLOv11m phase 3 (1280 px) | Faster R-CNN R50-FPN, final run ¹ | Faster R-CNN R50-FPN, 8-epoch run ² |
|---|---|---|---|---|
| mAP@50 | **59.03 %** | 52.60 % | 52.59 % | 48.26 % |
| mAP@50-95 | **33.11 %** | 27.68 % | 28.26 % | 25.73 % |
| Precision | | 59.0 % | 60.9 % | |
| Recall | | 49.9 % | **78.1 %** | |
| Latency, batch 1 | **20.8 ms** (A100) | | 50.1 ms | 88.2 ms (P100) |
| Speed | **48 FPS** (A100) | | 20 FPS | 11.3 FPS (P100) |
| Model size | **38.7 MB** | 38.7 MB | 176 MB | |

¹ Values from the technical report. The notebook and logs of this run are no longer available,
so they cannot be reproduced from this repository.
² Run of [`faster_rcnn_r50_fpn_detectron2.ipynb`](notebooks/faster_rcnn_r50_fpn_detectron2.ipynb),
the first and shorter Faster R-CNN training (also AP75 23.2 %, AP small / medium / large
11.9 / 32.7 / 51.7 %).

YOLOv11m values come from the notebooks. The phase 2 model is the best YOLOv11m: the short
phase 3 fine-tuning (5 epochs) with stronger augmentation lowered mAP in the notebook run.
Latencies were measured on different GPUs, so they are indicative.

![Comparison with reference detectors](results/figures/sota_comparison.png)

![Accuracy vs speed](results/figures/tradeoff_accuracy_speed.png)

The reference detectors in the plots (YOLOv9, YOLOv8x, YOLOv7, Faster R-CNN R101-FPN) use
values reported in the literature, not runs of this project.

**Per class** (AP@50-95, %; YOLOv11m phase 3 from Ultralytics validation, Faster R-CNN
8-epoch run from COCOEvaluator):

| Class | Val instances | YOLOv11m phase 3 | Faster R-CNN (8 epochs) |
|---|---|---|---|
| car | 20 540 | **49.0** | 43.6 |
| traffic sign | 7 036 | **37.7** | 31.0 |
| traffic light | 5 368 | **24.9** | 21.1 |
| pedestrian | 2 607 | **32.9** | 30.8 |
| truck | 847 | **38.6** | 32.6 |
| bus | 305 | **38.9** | 35.8 |
| rider | 116 | 19.5 | **21.9** |
| bicycle | 208 | 18.0 | **21.1** |
| motorcycle | 82 | 17.3 | **19.5** |
| train | 3 | 0 | 0 |

YOLOv11m is better on the frequent classes; Faster R-CNN is slightly better on the rare
ones (rider, bicycle, motorcycle). *Train* has only three validation instances, so its score
is not meaningful.

> In the original notebook outputs the per-class tables printed the classes in the official
> BDD100K order, so the names were shifted (e.g. *train* appeared as "traffic light" with 0 %).
> The tables above use the correct alphabetical order, and the notebooks have been fixed.

## ADAS reading of the results

At 130 km/h (36.1 m/s) the car travels about 0.75 m during a 20.8 ms YOLOv11m inference and
about 1.8 m during a 50 ms Faster R-CNN inference. For on-board, real-time perception
(e.g. on an NVIDIA Jetson) the single-stage YOLOv11m is the better choice: smaller, faster
and more accurate. Faster R-CNN, with its higher recall, fits offline uses where latency does
not matter, such as fleet analytics and automatic pre-labelling.

## How to run

1. Request access to BDD100K and download the 100K images and detection labels from the
   official site, <https://bdd-data.berkeley.edu/>.
2. Convert the labels to YOLO format, with the images copied next to the labels:

   ```bash
   python scripts/bdd100k_to_yolo.py --labels bdd100k/labels/det_20/det_train.json \
       --images bdd100k/images/100k/train --out BDD100K/train --copy-images --limit 20000
   python scripts/bdd100k_to_yolo.py --labels bdd100k/labels/det_20/det_val.json \
       --images bdd100k/images/100k/val --out BDD100K/val --copy-images --limit 2000 --yaml BDD100K
   ```

   The script reads both the 2018 (`bdd100k_labels_images_*.json`) and the 2020
   (`det_20/det_*.json`) label files, keeps only the 10 classes above, and writes the IDs in the
   project's alphabetical order. Upload the `BDD100K/` folder to Google Drive.

   The experiments used a ready-made YOLO-format copy from Kaggle instead (see
   [Dataset](#dataset)), so the exact subset of images may differ.
3. YOLOv11m: open the notebooks in Colab with an A100 runtime, set the Google Drive paths in
   STEP 3 and run phases 1, 2 and 3 in order (each starts from the `best.pt` of the previous).
4. Faster R-CNN: open the notebook on Kaggle with a GPU and Internet enabled, set
   `DATASET_PATH` in CELL 2 and run the cells in order.

## Dataset

[BDD100K](https://bdd-data.berkeley.edu/) (Yu et al., *BDD100K: A Diverse Driving Dataset
for Heterogeneous Multitask Learning*, CVPR 2020). The experiments used the YOLO-format
subset (20 000 train / 2 000 val images, alphabetical class IDs) of the Kaggle dataset
[`aayusmaanjain/bdd100k-for-self-driving-cars`](https://www.kaggle.com/datasets/aayusmaanjain/bdd100k-for-self-driving-cars).
BDD100K is distributed under its own license: no images, labels or derived data are included
in this repository.

## License

Code released under the [MIT License](LICENSE). BDD100K is subject to its own terms.
