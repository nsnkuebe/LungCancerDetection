# DeepLung: Detection and Classification of Lung Cancer using Deep Learning

A project proposal for a Convolutional Neural Network (CNN) decision-support system to classify chest CT slices as **Normal**, **Benign** or **Malignant**, explain predictions with **Grad-CAM** heatmaps, and present results through a secure web interface for medical professionals.

> **Project status (9 December 2026):** The data pipeline and candidate-group split have been run, and checkpoints exist for the baseline CNN and both ResNet50 stages. The notebooks also contain validation results, a test-set evaluation of the fine-tuned ResNet50, PCA/t-SNE plots, and a Grad-CAM example. See [Results](#results) for the model-selection caveat. A working prototype interface is not present in the repository.

> **Medical disclaimer:** This is an academic research prototype. It is **not** a certified medical device and must not be used for real clinical diagnosis or treatment decisions.

---

## Table of Contents

- [Background](#background)
- [Aim and Objectives](#aim-and-objectives)
- [Planned Features](#planned-features)
- [Dataset](#dataset)
- [Initial Data Inspection](#initial-data-inspection)
- [Exploring Data Characteristics](#exploring-data-characteristics)
- [Performing Data Transformation](#performing-data-transformation)
- [Candidate Slice Grouping](#candidate-slice-grouping)
- [Planned Methodology](#planned-methodology)
- [Proposed System Architecture](#proposed-system-architecture)
- [Proposed Tech Stack](#proposed-tech-stack)
- [Repository Contents](#repository-contents)
- [Running the Project](#running-the-project)
- [Planned Evaluation](#planned-evaluation)
- [Deliverables and Timeline](#deliverables-and-timeline)
- [Results](#results)
- [Scope and Limitations](#scope-and-limitations)
- [Team](#team)
- [Acknowledgements](#acknowledgements)

---

## Background

Lung cancer is one of the leading causes of cancer-related deaths worldwide. CT imaging is the primary tool for spotting pulmonary nodules, but manual review of high-resolution scans is slow and subject to inter-observer variability. In resource-limited referral hospitals in Lesotho, where specialist radiologists and working CT scanners are scarce, long waiting times can lead to late-stage diagnosis and lower survival rates.

DeepLung aims to provide a fast, objective and explainable second opinion for clinicians, in line with Lesotho's National Digital Transformation Strategy and Digital Health Strategy.

## Aim and Objectives

**Aim:** To develop and evaluate deep learning models for classifying lung CT scans as Normal, Benign or Malignant using the IQ-OTH/NCCD dataset, and to deploy the best-performing model in a web-based application for use by medical professionals.

1. To prepare the IQ-OTH/NCCD lung CT dataset for model training through preprocessing, augmentation and splitting into training, validation and test sets.
2. To develop and train Convolutional Neural Network (CNN) and a pre-trained ResNet50 fine-tuned through transfer learning.
3. To evaluate and compare the two models using accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices, and select the best-performing model.
4. To deploy the selected model in a web-based application that allows medical professionals to upload a CT scan and receive a classification result.


## Planned Features

The proposal describes the following features for a future implementation:

- Classify CT slices as Normal, Benign, or Malignant and return a confidence score.
- Generate Grad-CAM overlays and display them beside the original scan and prediction.
- Accept PNG/JPEG images and DICOM uploads, converting DICOM data for inference.
- Remove identifying DICOM metadata before processing or storage.
- Provide authenticated clinician access, role-based permissions, and encrypted data handling.
- Log predictions and model versions, collect clinician feedback, and show model performance to administrators.

## Dataset

This project uses the **IQ-OTH/NCCD lung cancer dataset**, collected in fall 2019 at the Iraq-Oncology Teaching Hospital / National Center for Cancer Diseases. CT scans were acquired on a Siemens SOMATOM scanner (120 kV, 1 mm slice thickness), annotated by oncologists and radiologists, and de-identified before release. It is publicly available on Kaggle.

| Class | Slices (JPEG) |
|-----------|------:|
| Malignant | 547 |
| Normal | 405 |
| Benign | 102 |
| **Total after deduplication** | **1,054** |

The slices come from 110 patient cases (40 malignant, 15 benign, 55 normal). The largest-to-smallest class ratio after deduplication is about 5.36 : 1, so imbalance is handled explicitly (see below).

The working dataset is under `Dataset/The IQ-OTHNCCD lung cancer dataset/`; its supplied class folder is spelled `Bengin cases`. It contains 1,054 images after excluding 43 exact duplicates. The dataset description reports 1,190 images, so the included source snapshot of 1,097 images is also 93 images fewer than that description. A separate preserved copy is available under `Dataset/The IQ-OTHNCCD lung cancer dataset (original, not changed)/` with normalized `Normal`, `Benign`, and `Malignant` folder names. Its image files are unchanged; Windows does not permit the slash in the originally suggested folder name, so the path uses a comma instead. The cleaner writes manifests and duplicate-review records without deleting or changing source images.

The proposal cites the [IQ-OTH/NCCD dataset on Mendeley Data](https://doi.org/10.17632/bhmdr45bh2.2). Use and redistribute the images only in accordance with the dataset's own terms; the repository's MIT license does not apply to the dataset.

## Initial Data Inspection

The class folders were inspected by enumerating and decoding the JPEGs. After removing 43 exact duplicate files, 1,054 images remain:

| Class folder | Images | Image dimensions |
|---|---:|---|
| `Bengin cases` (Benign) | 102 | 512 × 512 |
| `Malignant cases` | 547 | 512 × 512 (487), 801 × 512 (28), 623 × 512 (31), 511 × 404 (1) |
| `Normal cases` | 405 | 512 × 512 (404), 506 × 331 (1) |
| **Total** | **1,054** | |

These are image observations, not rows in a tabular file, so the dataset has no conventional table columns or missing-value fields to count. The images decode as 24-bit RGB JPEGs; the class folder supplies the image-level label. Removing exact duplicate files leaves gaps in the numbered filenames, which do not identify patients.

The accompanying dataset description reports 1,190 images, compared with 1,097 images before duplicate removal and 1,054 afterward. The source discrepancy and the varying image dimensions should be resolved or accounted for before preprocessing and modeling. The numbered filenames do not establish patient identity, and successful JPEG decoding does not verify clinical correctness or image labels.

## Exploring Data Characteristics

The EDA report recommends removing exact duplicates, then analyzing grayscale pixel intensities on the 0–255 scale. I verified that the red, green, and blue channels are identical in all 1,054 remaining images, so converting these images to grayscale does not change their pixel values.

The statistics below follow the equations in the EDA report. The class mean is the average of the per-image means; the median and mode are calculated from all pixel values pooled within the class. The population standard deviation uses the pooled second moment and the class mean, as shown in the report. Since image dimensions vary, the mean gives each image equal weight, while the median, mode and second moment give larger images more weight.

| Class | Images | Mean | Median | Mode | Standard deviation |
|---|---:|---:|---:|---:|---:|
| Benign | 102 | 101.04 | 52 | 38 | 77.33 |
| Malignant | 547 | 105.97 | 59 | 43 | 79.01 |
| Normal | 405 | 103.73 | 58 | 38 | 76.51 |

The distributions are broad: the middle half of pixel values spans roughly 42–199, and the mean is higher than the median in each class. This indicates that a single average intensity is not representative of a typical pixel. The class means and standard deviations are similar, so these whole-image pixel summaries alone do not distinguish the classes.

As a simple image-level outlier check, I applied the 1.5 × IQR rule to each image's mean grayscale intensity within its class. It flagged 8 Benign images, 1 Normal image, and no Malignant images. These are brightness outliers, not necessarily corrupt or clinically unusual scans; inspect them visually before taking action. Whole-image statistics include borders and other non-lung regions, so they should not be interpreted as disease measurements.

The image-level means used for outlier screening are also the values averaged in the class-mean formula.

## Performing Data Transformation

The EDA transformation preview is implemented in [`EDA code/data_transformation.py`](EDA%20code/data_transformation.py), with the model-ready path in [`src/data/preprocess.py`](src/data/preprocess.py). Both leave source files unchanged:

- Resize to 224 × 224 using bilinear interpolation, convert to grayscale, and replicate the grayscale values across three channels.
- Scale pixel values from 0–255 to [0, 1] for the baseline CNN.
- One-hot encode labels in the order Normal, Benign, Malignant. The source folder is spelled `Bengin cases`; the script maps that folder to the Benign position in this ordering.
- Do not apply logarithmic or square-root transforms: there is no evidence they are needed, and they could alter useful CT contrast.
- Do not feed whole-image brightness statistics or original dimensions to the model as engineered features; they can reflect borders, resizing and acquisition artifacts rather than pathology.
- Group by the existing class folders for summaries. Patient-level aggregation is not possible from filenames because they do not contain verified patient IDs. Apply augmentation only to training data after the data split.

The model preprocessing module also supports DICOM slices when they include `WindowCenter` and `WindowWidth` metadata; it raises an error rather than guessing a window when those tags are absent. Run the lightweight preview from the repository root:

```powershell
.\venv\Scripts\python.exe "EDA code\data_transformation.py"
```

Install the declared dependencies before running the notebooks or model pipeline. The simple EDA preview remains usable with Pillow; model preprocessing and training use NumPy, OpenCV, TensorFlow/Keras, and the other packages in `requirements.txt`.

## Candidate Slice Grouping

The JPEGs do not include verified patient IDs. [`EDA code/adjacent_slice_groups.py`](EDA%20code/adjacent_slice_groups.py) therefore creates **candidate** groups: within each class folder, it sorts the available images by filename number, resizes each grayscale image to 32 × 32, and links neighboring available images when their Pearson correlation is at least 0.90. The CSV records each link's correlation and filename-index gap. Because duplicate removal left gaps in the numbering, neighboring available files are not always consecutive original indices.

Run the script from the repository root; it writes `Dataset/artifacts/candidate_case_groups.csv` by default:

```powershell
.\venv\Scripts\python.exe "EDA code\adjacent_slice_groups.py"
```

The selected 0.90 threshold is a correlation coefficient, not a percent of pixels that match. Groups are formed by chaining qualifying adjacent pairs, so a group does not guarantee every pair of images in it has correlation ≥ 0.90. On the current 1,054 working images it yields 29 Benign, 67 Malignant, and 70 Normal candidate groups (largest group sizes: 9, 35, and 27 respectively). These remain similarity-based estimates, not verified cases. The split utility requires explicit opt-in to use them and labels the resulting split as candidate-group-based; do not report it as patient-level without verified case identifiers.

## Planned Methodology

The project follows an experiment-driven pipeline: data exploration, preprocessing, splitting and augmentation, training, classification, Grad-CAM explanation, evaluation, and web integration.

**Preprocessing**
- Images read with OpenCV; uploaded DICOM files read with Pydicom and converted to PNG
- Resized to 224 × 224, converted to grayscale, then replicated across 3 channels
- ResNet50 `preprocess_input` for the transfer model; scaling to [0, 1] for the baseline CNN
- Optional Gaussian/median denoising (tested, avoiding heavy blur to preserve nodule edges)
- Removal of patient-identifying DICOM tags before storage

**Data handling**
- Approximate 70 / 15 / 15 group-aware train / validation / test split, keeping candidate groups intact; proportions and class counts may vary because groups cannot be divided.
- Candidate grouping only: the dataset has no patient IDs. Similarity-based groups can help identify possible neighboring slices, but they are not verified patient groups and must not be described as a patient-level split without source identifiers.
- Augmentation on the training set only: small rotations (±10°), translations (up to 10%) and zoom (±10%)
- Class-weighted categorical cross-entropy for imbalance
- Test set evaluated once, after model selection is final

**Models**

| Model | Description |
|---|---|
| Baseline CNN | 4 conv blocks (3×3 conv, ReLU, batch norm, 2×2 max-pool; 32/64/128/256 filters), global average pooling, dropout 0.5, 3-way softmax. Trained from scratch with Adam (~1e-3). |
| ResNet50 (transfer learning) | ImageNet weights, new head (GAP, dense + ReLU, dropout 0.5, 3-way softmax). Stage 1: frozen base, head trained at ~1e-3. Stage 2: last conv block fine-tuned at ~1e-5 with batch norm frozen. |

Training uses batch sizes of 16 to 32, 30 to 50 epochs, early stopping on validation loss with best-weight restoration, and learning-rate reduction on plateau. Feature vectors are also projected with PCA and t-SNE for visual analysis of class separability.

**Explainability**

Grad-CAM uses the spatial feature map at the output of the ResNet50 convolutional backbone with TensorFlow's `GradientTape`, then overlays the normalized heatmap on the scan. Heatmaps should be checked for correct and incorrect predictions; they are qualitative and do not establish clinical validity.

## Proposed System Architecture

The system has four layers:

- **Presentation:** clinician web app (login, upload, results view) and an administrator dashboard
- **Application:** preprocessing module, CNN inference engine, Grad-CAM module, logging and metrics service
- **Data:** PostgreSQL database (credentials, de-identified metadata, prediction logs, feedback) and versioned model storage
- **Security:** authentication, role-based access control and encryption, enforcing OSI security services across the other layers

## Proposed Tech Stack

| Area | Technology |
|---|---|
| Language | Python |
| Deep learning | TensorFlow / Keras |
| Image and DICOM handling | OpenCV, Pydicom |
| Backend | FastAPI |
| Database | PostgreSQL |
| Frontend | HTML, CSS, JavaScript |

## Repository Contents

```text
Dataset/
├── The IQ-OTHNCCD lung cancer dataset (original, not changed)/
│   ├── Normal/
│   ├── Benign/
│   └── Malignant/
├── The IQ-OTHNCCD lung cancer dataset/       # existing 1,054-image working set
└── artifacts/
    ├── candidate_case_groups.csv
    ├── deduplicated_manifest.csv
    ├── duplicate_review.csv
    └── split_manifest.csv
notebooks/
├── 01_dataset_inspection.ipynb
├── 02_data_cleaning.ipynb
├── 03_data_preprocessing.ipynb
├── 04_data_visualization.ipynb
├── 05_baseline_cnn.ipynb
├── 06_resnet50.ipynb
├── 07_model_evaluation.ipynb
├── 08_feature_visualization.ipynb
└── 09_gradcam.ipynb
src/
├── data/                 # loading, cleaning, splitting, preprocessing
├── models/               # baseline CNN and ResNet50
├── training/
├── evaluation/
├── feature_visualization/
└── explainability/
saved_models/             # locally generated model checkpoints
results/                  # no standalone result files yet; outputs are in notebooks
EDA code/
docs/
requirements.txt
README.md
```

`Dataset/artifacts/` contains the generated cleaning, candidate-group, and split manifests for this pipeline.

## Running the Project

Create an environment and install the dependencies from the repository root:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install --upgrade -r requirements.txt
.\venv\Scripts\python.exe -m jupyter notebook
```

### Run the pipeline (Windows PowerShell)

Run these commands from the repository root. Dependencies should already be
installed in `venv`. The candidate groups are similarity-based estimates, not
verified patient IDs; review them before opting into a split.

```powershell
# 1. Create duplicate-review and cleaned image manifests
.\venv\Scripts\python.exe -m src.data.clean_dataset

# 2. Create candidate slice groups
.\venv\Scripts\python.exe "EDA code\adjacent_slice_groups.py" --threshold 0.90 --output Dataset\artifacts\candidate_case_groups.csv

# 3. Create the train/validation/test manifest
.\venv\Scripts\python.exe -m src.data.split_dataset --allow-inferred-groups

# 4. Train a baseline CNN
.\venv\Scripts\python.exe -m src.training.train --split-manifest Dataset\artifacts\split_manifest.csv --model cnn --output saved_models\baseline_cnn.keras

# 5. Train ResNet50, then fine-tune its final convolutional block
.\venv\Scripts\python.exe -m src.training.train --split-manifest Dataset\artifacts\split_manifest.csv --model resnet50 --stage head --output saved_models\resnet50_stage1.keras
.\venv\Scripts\python.exe -m src.training.train --split-manifest Dataset\artifacts\split_manifest.csv --model resnet50 --stage fine-tune --initial-model saved_models\resnet50_stage1.keras --output saved_models\resnet50_finetuned.keras

# 6. Open Jupyter for evaluation and visualizations
.\venv\Scripts\python.exe -m jupyter notebook
```

Run notebooks `01`–`04` for exploration, `05`–`06` for training, and `07`–`09`
for evaluation and visualizations. Training can take a long time. These
similarity-based splits are not verified patient-level splits. Checkpoints are
generated under `saved_models/`; current metric outputs are recorded in the
notebooks rather than standalone result files. The proposed web application is
not implemented.

## Planned Evaluation

The proposal plans to evaluate the selected models on a held-out test set using:

- Accuracy; per-class precision, recall (sensitivity), F1-score and specificity; macro and weighted averages
- One-vs-rest ROC-AUC per class and the confusion matrix
- **Malignant recall is the priority metric**, since a missed cancer is the costliest error
- 95% confidence intervals via bootstrap resampling (1,000 resamples)
- Comparisons: baseline CNN vs ResNet50, with and without denoising and class weighting
- Robustness: patient-grouped k-fold cross-validation
- Error analysis of misclassified slices using Grad-CAM, plus inference time per slice and functional/user acceptance testing

## Deliverables and Timeline

### Deliverables by 15 January 2027

- A documented preprocessing, candidate-group splitting, adjacent-slice checking, and augmentation pipeline. The dataset does not provide verified patient IDs, so the current split is not patient-level.
- A trained and evaluated baseline CNN, and a trained and evaluated ResNet50 using a frozen-base stage followed by fine-tuning.
- Grad-CAM heatmaps generated and reviewed for both correct and incorrect predictions.
- One final held-out test-set evaluation, including accuracy, per-class precision, recall, F1-score and specificity, ROC-AUC, a confusion matrix, and bootstrap 95% confidence intervals. Compare the baseline CNN with ResNet50.
- A pipeline report explaining the design choices and their rationale so that each team member can explain the complete pipeline.
- A high-fidelity prototype using the selected model. A user uploads a CT slice and sees the original scan, predicted class with confidence, and Grad-CAM heatmap side by side.

### Work Plan

| Period | Focus | Deliverable |
|---|---|---|
| 14 to 1 Nov | Exploratory Data Analysis (EDA), preprocessing pipeline, patient-level split, augmentation | Documented EDA and data pipeline |
| 2 Nov to 15 Nov | Baseline CNN training, class-weighting and denoising comparisons on the validation set | Baseline selection frozen by 15 Nov |
| 16 Nov to end of exams | Reduced workload (exams and other coursework). Documentation of completed work (data and baseline sections), reading, designing the prototype screens. No new experiments | Data and baseline report sections, prototype screen designs |
| After exams to 10 Dec | ResNet50 stage 1 (frozen base) and stage 2 (fine-tuning) | Best model selected on validation results by 10 Dec |
| 11 Dec to 5 Jan | Grad-CAM, PCA/t-SNE, single final test-set evaluation, bootstrap CIs, error analysis. From about 20 Dec, connect the prototype interface to the selected model | Final evaluation results, Grad-CAM heatmaps, working prototype |
| 6 to 15 Jan | Finish the pipeline report, polish the prototype, fix gaps | Complete report and prototype. This period is also the buffer if any stage runs late. |

## Results

### Training and validation

The notebook logs report the following best validation-loss epochs. Validation accuracy is the accuracy at that same epoch, not the maximum accuracy observed during training.

| Model/checkpoint | Best epoch | Validation loss | Validation accuracy |
|---|---:|---:|---:|
| Baseline CNN | 3 | 0.7415 | 0.6970 |
| ResNet50 stage 1 (frozen base) | 6 | 0.3307 | 0.8485 |
| ResNet50 stage 2 (fine-tuned) | 2 | 0.5049 | 0.7636 |

Using minimum validation loss as the selection rule, ResNet50 stage 1 is the current validation winner. Fine-tuning did not improve the recorded validation loss or accuracy. The fine-tuned checkpoint should therefore not be described as the selected model without a separately justified selection rule.

### Test-set evaluation currently recorded

Notebook `07_model_evaluation.ipynb` evaluates `resnet50_finetuned.keras`, not the validation-winning stage 1 checkpoint. Its test set contains 150 slices (61 Normal, 15 Benign, and 74 Malignant).

| Metric | Recorded value |
|---|---:|
| Accuracy | 0.7400 |
| Macro F1 | 0.5812 |
| Normal recall | 1.0000 (61/61) |
| Benign recall | 0.1333 (2/15) |
| Malignant recall | 0.6486 (48/74) |
| Malignant recall 95% bootstrap CI | 0.5405–0.7568 |

Confusion matrix (rows are true labels; columns are predicted labels, ordered Normal, Benign, Malignant):

```text
[[61,  0,  0],
 [13,  2,  0],
 [14, 12, 48]]
```

This is the test result for the fine-tuned checkpoint only; it is not a test result for the validation-winning stage 1 checkpoint or the baseline CNN. The test set has already been evaluated, so do not use these results to choose or tune a model. If additional test-set comparisons are made, report that the test data had already been inspected and treat them as post-hoc. The bootstrap interval resamples positive test slices, not verified patients; because patient IDs are unavailable, it does not measure patient-level uncertainty.

The feature-visualization notebook contains PCA/t-SNE plots, and the Grad-CAM notebook contains an example for a held-out slice. These are exploratory visualizations, not performance or clinical-validity evidence. The Grad-CAM example is misclassified (Benign predicted as Normal), so it can support error analysis but should not be presented as a correct diagnosis.

## Scope and Limitations

**Proposed scope:** 2D slice-level classification, Grad-CAM overlays, metadata de-identification, a web prototype with upload, prediction and heatmap display, and model evaluation.

**Out of scope:** 3D volumetric CT analysis, and clinical deployment or hospital PACS integration.

**Known limitations:**
- The proposal describes a dataset of 110 cases from one region and scanner type, so generalisation to other populations and equipment is unproven. The supplied dataset description and included image count also differ; see [Dataset](#dataset).
- Benign cases are scarce, which makes the Benign class the hardest to learn reliably.
- Grad-CAM heatmaps are coarse and show where the model looked, not why; they can create false confidence.

## Team

- **Tumelo Leubane**
- **Nkuebe Nkuebe**
- **Supervisor:** Lekuba Ntoane

Department of Mathematics and Computer Science, Faculty of Science and Technology, National University of Lesotho.

## Acknowledgements

- The creators of the IQ-OTH/NCCD lung cancer dataset and the Iraq-Oncology Teaching Hospital / National Center for Cancer Diseases
- Our supervisor for guidance throughout the project
