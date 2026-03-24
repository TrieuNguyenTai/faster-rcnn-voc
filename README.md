# 🔍 Faster RCNN - PASCAL VOC 2012 Object Detection
> Object detection using Faster RCNN (MobileNetV3 backbone) trained on PASCAL VOC 2012

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)
![TorchVision](https://img.shields.io/badge/TorchVision-0.15-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Overview

Fine-tune **Faster RCNN MobileNetV3** pretrained on COCO on the **PASCAL VOC 2012** dataset to detect 20 object categories. Supports both image and video inference.

### Model Results (Epoch 10)
| Metric | Value |
|--------|-------|
| mAP | 0.2343 |
| mAP50 | 0.5270 |
| mAP75 | 0.1695 |
| Classes | 20 |
| Training samples | 5,717 |
| Val samples | 5,823 |

---

## 🗂️ Project Structure

```
.
├── assets/
│   ├── tensorboard.jpg
│   ├── test_result.jpg
│   └── inference.gif
├── dataset.py
├── train.py
├── test.py
├── inference.py
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Model | Faster RCNN + MobileNetV3 backbone |
| Dataset | PASCAL VOC 2012 |
| Framework | PyTorch + TorchVision |
| Metrics | torchmetrics (mAP, mAP50, mAP75) |
| Logging | TensorBoard |
| Language | Python 3.10 |

---

## 🎯 Categories (20 classes)

`Aeroplane` `Bicycle` `Bird` `Boat` `Bottle` `Bus` `Car` `Cat` `Chair` `Cow` `Diningtable` `Dog` `Horse` `Motorbike` `Person` `Pottedplant` `Sheep` `Sofa` `Train` `TVmonitor`

---

## 🚀 How to Run

### 1. Clone repo
```bash
git clone https://github.com/TrieuNguyenTai/faster-rcnn-voc.git
cd faster-rcnn-voc
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download dataset
Download VOC2012 dataset and place in `data/`:
- [PASCAL VOC 2012](https://dataset.bj.bcebos.com/voc/VOCtrainval_11-May-2012.tar)

Or set `download=True` in `dataset.py` to auto-download.

### 4. Train
```bash
python train.py
```

### 5. Test on image
```bash
python test.py
```

### 6. Inference on video
```bash
python inference.py
```

### 7. Or run with Docker
```bash
docker build -t faster-rcnn-voc .
docker run faster-rcnn-voc
```

---

## 📊 TensorBoard
![TensorBoard](assets/tensorboard.jpg)

---

## 📷 Demo

### Image Detection
![Test Result](assets/test_result.jpg)

### Video Inference
![Inference](assets/inference.gif)

---

## 👤 Author

**Trieu Nguyen Tai** — Hanoi University of Mining and Geology, Faculty of IT