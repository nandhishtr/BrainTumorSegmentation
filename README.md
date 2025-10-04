# 3D U-Net for BraTS Brain Tumor Segmentation (PyTorch)

## Project Overview
This project implements a **3D U-Net** deep learning model for the **multi-class semantic segmentation** of gliomas (brain tumors) from multimodal MRI data, following the standards of the **BraTS (Brain Tumor Segmentation) challenge**.

The solution is built on **PyTorch** and leverages the **MONAI (Medical Open Network for AI)** framework for robust and efficient handling of 3D medical images, including specialized data loading, preprocessing, and augmentation techniques.

The model segments **three clinically relevant tumor sub-regions** from the four input modalities (**FLAIR, T1, T1CE, T2**):

- **WT (Whole Tumor):** Necrotic Core + Edema + Enhancing Tumor  
- **TC (Tumor Core):** Necrotic Core + Enhancing Tumor  
- **ET (Enhancing Tumor):** Active tumor tissue  

---

## Results Visualization

Representative axial slice visualization showing input modality, ground truth segmentation, and model prediction.

<img src="output/BraTS20_Training_054_visualization.png" alt="FLAIR image slice" width="100%">

<img src="output/BraTS20_Training_116_visualization.png" alt="FLAIR image slice" width="100%">

**Legend:**
- Green → Edema  
- Red → Necrotic Core  
- Blue → Enhancing Tumor  

---

## Technical Details

### Model Architecture (`model.py`)
- Standard **3D U-Net with skip connections**
- **Input:** 4-channel volume (FLAIR, T1, T1CE, T2)  
- **Layers:** 3D Convolutions, BatchNorm, ReLU, MaxPool  
- **Output:** 4 channels → Background + 3 tumor classes (Necrotic, Edema, Enhancing)  

### Data Pipeline (`data_processing.py`)
Built using **MONAI dictionary-based transforms**:
- **Normalization:** `ScaleIntensityRangePercentilesd` + `NormalizeIntensityd`  
- **Orientation:** RAS alignment via `Orientationd`  
- **Patch Sampling:** `RandCropByPosNegLabeld` (128×128×128 patches, tumor-balanced)  
- **Augmentation:** `RandFlipd`, `RandRotate90d`, `RandScaleIntensityd`, `RandShiftIntensityd`  

### Training & Loss (`train.py`)
- **Loss:** Custom `DiceCELoss` = Cross-Entropy + Dice Loss  
  - Cross-Entropy → dynamically weighted for class imbalance  
  - Dice Loss → applied to tumor classes only (excl. background)  
- **Optimizer:** Adam  
- **Scheduler:** ReduceLROnPlateau (based on validation Dice)  
- **AMP:** Automatic Mixed Precision (`torch.amp`) for faster training  
- **Metrics:** Dice Similarity Coefficient (DSC) for WT, TC, ET  

---


### Prerequisites
- Python 3.8+  
- A **dedicated GPU** (recommended for 3D convs)
- PyTorch

### Installation
```bash
# Clone repository
git clone https://github.com/nandhishtr/BrainTumorSegmentation.git
cd BrainTumorSegmentation

