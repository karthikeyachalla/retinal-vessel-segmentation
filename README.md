# 🩺 Retinal Vessel Segmentation with Deep Learning

[![GitHub License](https://img.shields.io/github/license/karthikeyachalla/retinal-vessel-segmentation?style=flat-square)](https://github.com/karthikeyachalla/retinal-vessel-segmentation/blob/main/LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.8+-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)

An end-to-end computer vision pipeline for the precise segmentation of blood vessels in retinal fundus images. This project leverages advanced image processing and deep learning techniques to assist in the early detection of diabetic retinopathy and other vascular conditions.

---

## 📂 Repository Structure

```text
.
├── assets/
│   └── report_images/          # Visualization of model results and processing steps
├── docs/
│   └── reports/                # Technical documentation and final project reports
├── src/
│   ├── notebooks/              # Comprehensive Jupyter Notebook (Exploration & Training)
│   │   └── ACV_PROJECT.ipynb
│   └── scripts/                # Modular Python scripts for weekly milestones
│       ├── retinal_vessel_ALL_WEEKS.py
│       ├── retinal_vessel_segmentation_week1.py
│       ├── retinal_vessel_segmentation_week2.py
│       └── retinal_vessel_segmentation_week3.py
├── .gitignore                  # Optimized ignore rules for ML projects
├── LICENSE                     # MIT License
├── README.md                   # Professional project documentation
└── requirements.txt            # Reproducible environment configuration
```

---

## 🚀 Key Features

- **Multi-Stage Processing**: Week-by-week implementation of preprocessing, feature extraction, and segmentation.
- **Deep Learning Integration**: PyTorch-based models for high-accuracy vessel detection.
- **Visual Analytics**: Automated plotting of results for clinical review.
- **Modular Design**: Clean separation between research notebooks and production-ready scripts.

---

## 🖼️ Results Preview

| Preprocessing | Segmentation | Clinical View |
| :---: | :---: | :---: |
| ![Plot 1](assets/report_images/plot_26_1.png) | ![Plot 2](assets/report_images/plot_30_2.png) | ![Plot 3](assets/report_images/plot_58_5.png) |

---

## 🛠️ Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.8+** installed.

### 2. Clone the Repository
```bash
git clone https://github.com/karthikeyachalla/retinal-vessel-segmentation.git
cd retinal-vessel-segmentation
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 📖 Usage

### Research & Development
Explore the full pipeline and training process in the Jupyter environment:
```bash
jupyter notebook src/notebooks/ACV_PROJECT.ipynb
```

### Script Execution
Run modular components directly:
```bash
python src/scripts/retinal_vessel_ALL_WEEKS.py
```

---

## 📜 License
Distributed under the **MIT License**. See `LICENSE` for more information.

## ✉️ Contact
**Karthikeya Challa** - [GitHub Profile](https://github.com/karthikeyachalla)

*Developed for the Advanced Computer Vision course at Woxsen University.*
