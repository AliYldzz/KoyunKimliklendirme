<div align="center">

# 🐑 Sheep Face Identification via Multi-Model Deep Learning & Ensemble Learning

**Non-invasive individual sheep biometric identification benchmarking 16 CNN architectures, two-stage fine-tuning, and Stacked Ensemble learning — accompanied by a PyQt5 desktop inference application.**

[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.aanat.2026.152805-0284C7?style=for-the-badge&logo=doi&logoColor=white)](https://doi.org/10.1016/j.aanat.2026.152805)
[![ScienceDirect](https://img.shields.io/badge/ScienceDirect-Annals_of_Anatomy-FF6C00?style=for-the-badge&logo=elsevier&logoColor=white)](https://www.sciencedirect.com/science/article/abs/pii/S0940960226000269)
[![PubMed](https://img.shields.io/badge/PubMed-PMID_41698442-1E3A8A?style=for-the-badge&logo=pubmed&logoColor=white)](https://pubmed.ncbi.nlm.nih.gov/41698442/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

</div>

---

## Overview

Accurate individual identification of sheep is essential for precision livestock farming, health tracking, and herd management. Traditional methods such as ear tags, physical markings, and RFID suffer from tag loss, stress, and handling overhead.

This repository contains the experimental pipeline and desktop inference interface for our peer-reviewed study published in ***Annals of Anatomy – Anatomischer Anzeiger* (2026)**:

- **Dataset reconstruction & augmentation:** 1,680 cleaned facial images across **172 unique sheep**, expanded to **14,810 images** using a 10× Albumentations pipeline.
- **Systematic multi-model benchmark:** **16 CNN architectures** evaluated under both baseline transfer learning and two-stage fine-tuning.
- **Ensemble learning:** Three ensemble strategies (**Soft**, **Weighted**, and **Stacked**) built on the top-3 fine-tuned backbones (**EfficientNetB1**, **EfficientNetB2**, **DenseNet201**), reaching **93.7% identification accuracy**.
- **Practical deployment:** A multi-threaded **PyQt5** desktop GUI (`webDeneme.py`) for fast single-image sheep identification with confidence scores and dark/light theme support.

---

## Publication & Citation

> **Sheep face identification using multi-model deep learning evaluation and ensemble learning**
>
> **Authors:** Pınar Cihan, Zeynep Banu Ozger, **Ali Yıldız**
>
> **Journal:** *Annals of Anatomy – Anatomischer Anzeiger*, Volume 265, Article 152805 (2026)
>
> **Links:** [DOI](https://doi.org/10.1016/j.aanat.2026.152805) · [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0940960226000269) · [PubMed (PMID: 41698442)](https://pubmed.ncbi.nlm.nih.gov/41698442/)

If you use this codebase or reference our findings in academic work, please cite:

```bibtex
@article{cihan2026sheepface,
  title   = {Sheep face identification using multi-model deep learning evaluation and ensemble learning},
  author  = {Cihan, P{\i}nar and Ozger, Zeynep Banu and Y{\i}ld{\i}z, Ali},
  journal = {Annals of Anatomy - Anatomischer Anzeiger},
  volume  = {265},
  pages   = {152805},
  year    = {2026},
  doi     = {10.1016/j.aanat.2026.152805}
}
```

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Cleaned Dataset\n1,680 images · 172 sheep"] --> B["Class-Aware Split\n80% Train / 20% Val"]
    B --> C["Albumentations 10×\n14,810 total images"]
    C --> D["Two-Stage Training\n16 CNN Backbones"]
    D --> E["Top-3 Fine-Tuned Models\nEffNetB1 · EffNetB2 · DenseNet201"]
    E --> F["Ensemble Learning\nSoft · Weighted · Stacked"]
    F --> G["PyQt5 Desktop GUI\nReal-Time Identification"]
```

---

## Dataset

The dataset was reconstructed from an existing sheep breed classification repository and curated specifically for **individual sheep face identification**.

| Property | Detail |
| :--- | :--- |
| **Unique Identities (Classes)** | **172** individual sheep (`koyun1` – `koyun172`, see [`kimlik_gorsel_sayilari.csv`](./kimlik_gorsel_sayilari.csv)) |
| **Cleaned Core Images** | **1,680** facial images |
| **Augmented Dataset Size** | **14,810** images |
| **Split Strategy (`dataBölme.py`)** | 80% train / 20% validation for classes with ≥3 images; 1–2 image classes retained in train to preserve class coverage, logged to `split_report.xlsx` |
| **Augmentation (`veriArtırma.py`)** | **5 single** + **5 combined** Albumentations transforms per training image (vertical/horizontal flips, brightness/contrast, Gaussian noise, motion blur, HSV shift, ±20° rotation, perspective & optical distortion, random shadow), resized to `224×224` |

> **Note on data availability:** Raw sheep images and trained model weights (`.h5`, `.pkl`) are not stored in this repository due to file size limits. The class distribution is provided in [`kimlik_gorsel_sayilari.csv`](./kimlik_gorsel_sayilari.csv).

---

## Model Architecture & Ensemble Design

### 1. Two-Stage Transfer Learning (`trainModels.py`)
Sixteen ImageNet-pretrained CNN architectures were systematically benchmarked under identical training and evaluation protocols:
- **EfficientNet family:** `EfficientNetB0`, `EfficientNetB1`, `EfficientNetB2`, `EfficientNetB3`, `EfficientNetB5`
- **DenseNet family:** `DenseNet121`, `DenseNet169`, `DenseNet201`
- **MobileNet family:** `MobileNetV2`, `MobileNetV3Small`, `MobileNetV3Large`
- **Other CNN backbones:** `ResNet50`, `InceptionV3`, `NASNetMobile`, `Xception`, `VGG16` *(plus `NASNetLarge` supported in `trainModels.py`)*

Each architecture uses a unified classification head (`GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(num_classes, softmax)`) trained in two stages:
1. **Baseline Stage:** Backbone frozen, `Adam(lr=1e-4)`, up to 50 epochs with `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` and `ModelCheckpoint`.
2. **Fine-Tuning Stage:** Top 50 backbone layers unfrozen, `Adam(lr=1e-5)`, up to 20 epochs.

### 2. Ensemble Strategies (`ensembleAll.py`, `sadeceStacked.py`)
The top-3 fine-tuned backbones—**EfficientNetB1** (`240×240`), **EfficientNetB2** (`260×260`), and **DenseNet201** (`224×224`)—were combined using three ensemble methods:
- **Soft Ensemble:** Unweighted average of predicted class probability vectors across all three models.
- **Weighted Ensemble:** Weighted probability fusion (`0.5` DenseNet201, `0.3` EfficientNetB1, `0.2` EfficientNetB2).
- **Stacked Ensemble:** Concatenated outputs/features from the three backbones passed to a multinomial **Logistic Regression** meta-learner (`max_iter=2000`).

---

## Results & Performance

All reported accuracies are from the published evaluation in *Annals of Anatomy* (Vol. 265, 152805, 2026):

| Model / Ensemble | Strategy | Baseline Acc. | Fine-Tuned / Final Acc. | Gain |
| :--- | :--- | :---: | :---: | :---: |
| **EfficientNetB1** | Single CNN (240×240) | 85.0% | **91.3%** | +6.3% |
| **EfficientNetB2** | Single CNN (260×260) | 84.5% | **91.0%** | +6.5% |
| **DenseNet201** | Single CNN (224×224) | 87.7% | **90.7%** | +3.0% |
| **Soft Ensemble** | Equal Probability Averaging (Top-3) | — | **92.4%** | +1.1% over best single |
| **Weighted Ensemble** | Weighted Fusion `0.5 / 0.3 / 0.2` (Top-3) | — | **92.6%** | +1.3% over best single |
| **Stacked Ensemble** | **Logistic Regression Meta-Learner (Top-3)** | — | **93.7%** | **+2.4% over best single** |

**Additional exported diagnostics:** The training and ensemble scripts automatically generate confusion matrices, training/validation loss & accuracy curves, Excel reports (`hamModelSonuclar.xlsx`, `fineTuningSonuc.xlsx`, `results.xlsx`), Macro/Weighted F1-Score, PPV (Macro Precision), Macro NPV, model footprint (MB), and inference timing.

---

## Desktop Demo (PyQt5 GUI)

The repository includes a standalone desktop identification interface ([`webDeneme.py`](./webDeneme.py)) designed for practical on-farm verification:

- **Non-blocking inference:** Runs feature extraction (`EfficientNetB1 + EfficientNetB2 + DenseNet201`) and Stacked Ensemble prediction inside a background `QThread` with a live progress indicator.
- **User workflow:** Load any sheep face image (`.jpg`, `.jpeg`, `.png`) → view resized preview → inspect predicted sheep identity and confidence score.
- **Interface:** Includes a built-in Light / Dark theme toggle.

> **Demo Note:** This project runs locally as a PyQt5 desktop application (no hosted web URL). To run the GUI locally, place the trained `stacked_pipeline.pkl` and `class_names.pkl` artifacts inside a `final/` folder (generated by `sadeceStacked.py`) and launch `python webDeneme.py`.

---

## Repository Structure

| File | Role in Pipeline |
| :--- | :--- |
| [`kimlik_gorsel_sayilari.csv`](./kimlik_gorsel_sayilari.csv) | Per-sheep image counts across all 172 identities |
| [`veriseti_düzenleme.py`](./veriseti_düzenleme.py), [`rename.py`](./rename.py), [`bosKlasor.py`](./bosKlasor.py) | Dataset cleaning, filename standardization, and empty-folder checks |
| [`klasörResimSayısı.py`](./klasörResimSayısı.py), [`sayıBulma.py`](./sayıBulma.py) | Dataset auditing and per-class image counting utilities |
| [`dataBölme.py`](./dataBölme.py) | Class-aware 80/20 train-validation split + `split_report.xlsx` export |
| [`veriArtırma.py`](./veriArtırma.py) | 10× Albumentations data augmentation (5 single + 5 combined transforms) |
| [`trainModels.py`](./trainModels.py) | Two-stage transfer learning & fine-tuning benchmark across CNN architectures |
| [`ensembleAll.py`](./ensembleAll.py) | Evaluates Soft, Weighted, and Stacked Ensembles on validation data |
| [`yeniStackedSüreli.py`](./yeniStackedSüreli.py) | Ensemble evaluation extended with training and inference timing metrics |
| [`sadeceStacked.py`](./sadeceStacked.py) | Trains and exports the production Stacked Ensemble (`final/stacked_pipeline.pkl`) |
| [`webDeneme.py`](./webDeneme.py) | Multi-threaded PyQt5 desktop GUI for interactive sheep face identification |
| [`config.json`](./config.json) | Default directory configuration (`datasets/`, `models/`, `results/`) |

---

## Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/AliYldzz/KoyunKimliklendirme.git
cd KoyunKimliklendirme
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install tensorflow scikit-learn numpy pandas matplotlib seaborn opencv-python albumentations openpyxl joblib pillow PyQt5
```

### 3. Configure Dataset Paths
Before running the scripts, update the local dataset directory variables (`src_dir`, `dst_dir`, `data_dir`, `DATA_DIR`) at the top of the relevant scripts to point to your local dataset folder organized in standard class-per-directory format:

```text
dataset/
├── train/
│   ├── koyun1/
│   ├── koyun2/
│   └── ...
└── val/
    ├── koyun1/
    ├── koyun2/
    └── ...
```

### 4. Run the Pipeline
```bash
# 1. Split cleaned dataset into train/val (80/20)
python dataBölme.py

# 2. Generate 10× augmented training set
python veriArtırma.py

# 3. Train & fine-tune a CNN architecture (select model_name inside trainModels.py)
python trainModels.py

# 4. Evaluate Soft, Weighted, and Stacked Ensembles
python ensembleAll.py

# 5. Export final Stacked Ensemble artifacts for the GUI (writes to final/)
python sadeceStacked.py

# 6. Launch the PyQt5 desktop identification GUI
python webDeneme.py
```

---

## Contact

- **Ali Yıldız** — [GitHub](https://github.com/AliYldzz) · [LinkedIn](https://www.linkedin.com/in/ali-yildiz-dev/)
