# Brain Tumor MRI Classification with CNN

A deep learning project in Python using TensorFlow/Keras to classify brain MRI slices into three tumor types using the Figshare brain tumor dataset.

## Project Overview

Developed as the final project for the **Digital Image Processing (DIP)** course (Winter 1402 / February 2024) under the supervision of **Dr. Maliheh Sabeti**, implemented by **Zhiwar Karimi**, **Maede Norouzi**, and **Reza Faraji**. In addition to the CNN implementation, the project reviews and summarizes Ghafoori and Shalbaf (2022) on predicting MCI-to-AD conversion using 3D-CNN and multimodal data.

## Dataset Information

- **Dataset:** Figshare T1-weighted contrast-enhanced brain MRI dataset (`cjdata` structure inside `.mat` files).
- **Scale & Classes:** 3,064 MRI slices from 233 patients across three classes:
  - Meningioma (708 slices)
  - Glioma (1,426 slices)
  - Pituitary tumor (930 slices)
- **Fields in `.mat` files:** `cjdata.image`, `cjdata.label`, `cjdata.PID`, `cjdata.tumorBorder`, and `cjdata.tumorMask`.
- **Note:** Raw `.mat` dataset files are excluded from this repository via `.gitignore`. Provide your local or Google Drive `.mat` directory path when running the training scripts.

## Preprocessing & Methodology

1. **Data Loading:** Reads `.mat` files via `mat73` and extracts `cjdata.image` and `cjdata.label` (mapped to 0-based class indices).
2. **Image Preparation:** Resizes each slice to `128x128`, normalizes pixel values to `[0, 1]`, and adds a channel dimension `(128, 128, 1)`.
3. **Label Encoding & Split:** Encodes labels with `to_categorical` and splits the dataset into training and test subsets (80% train / 20% test).
4. **Baseline CNN Architecture (`Sequential`):**
   - `Conv2D(32, kernel_size=3, activation='relu', input_shape=(128, 128, 1))` + `MaxPooling2D((2, 2))`
   - `Conv2D(64, kernel_size=3, activation='relu')` + `MaxPooling2D((2, 2))`
   - `Flatten()` -> `Dense(128, activation='relu')` -> `Dropout(0.5)` -> `Dense(3, activation='softmax')`
5. **Training & Evaluation:** Compiled with `Adam` and `categorical_crossentropy`, tracking `accuracy`, `precision`, and `recall`, alongside training/test accuracy and loss curves.

## Results

In the 15-epoch baseline run (`80/20` train/test split) reported in the course documentation:

- **Test Loss:** `~0.1326`
- **Test Accuracy:** `~95.92%`
- **Test Precision:** `~95.92%`
- **Test Recall:** `~95.92%`

An exploratory script (`src/train_augmented_cnn.py`) incorporating `BatchNormalization`, `L2` regularization, `ImageDataGenerator` augmentations, `EarlyStopping`, and `ModelCheckpoint` is also included for comparison.

## Project Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── train_cnn.py
│   └── train_augmented_cnn.py
├── assets/
│   └── DIP_Presentation.pptx
└── docs/
    └── DIP_Report.pdf
```

## Installation & Requirements

```bash
pip install -r requirements.txt
```

## Usage

```bash
python src/train_cnn.py --data-dir /path/to/figshare_dataset/data --epochs 15
```

## Limitations & Future Improvements

- Standard random train/test splitting is used in the baseline script; subject-grouped or stratified k-fold cross-validation can further prevent patient overlap across splits.
- Future extensions can explore pre-trained CNN backbones, tumor mask (`tumorMask`) integration, and multi-modal clinical/imaging pipelines.
- Setting explicit random seeds and pinned dependency versions improves reproducibility across runs.[cite: 27, 29, 30, 40, 42, 43, 44]