# Heart Murmur Classification Using Deep Learning

**Machine Learning II (CC3043)**

Faculty of Sciences, University of Porto (FCUP)  
Academic Year 2026/2027

**GitHub Repository:** [https://github.com/Elbro1234/HeartMurmur](https://github.com/Elbro1234/HeartMurmur)

The repository is publicly accessible and does not require authentication or a collaborator invitation.

---

## 1. Project Overview

This project investigates the application of deep learning to automatic patient-level heart murmur classification using phonocardiogram (PCG) recordings from the CirCor DigiScope dataset.

The objective is to classify patients into three categories:

- **Absent:** No heart murmur detected.
- **Present:** Heart murmur detected.
- **Unknown:** Murmur status could not be reliably determined.

Two principal deep learning approaches were implemented, optimized, and comparatively evaluated:

- Multilayer Perceptron (MLP).
- Convolutional Neural Network (CNN).

The complete implementation, experimental analysis, visualizations, and discussion are provided in the Jupyter notebook `Heart_Murmur_Classification.ipynb`.

## 2. Dataset

The project uses the CirCor DigiScope Phonocardiogram Dataset, version 1.0.3.

| Dataset Characteristic | Value |
|---|---:|
| Total patients | 942 |
| Total recordings | 3,163 |
| Sampling frequency | 4,000 Hz |
| Training patients | 659 |
| Validation patients | 141 |
| Independent test patients | 142 |
| Extracted audio segments | 15,062 |

Stratified patient-level partitioning was performed using a fixed random seed of 42. Recordings belonging to the same patient were assigned exclusively to a single partition to prevent information leakage.

The original dataset is available at:

https://physionet.org/content/circor-heart-sound/1.0.3/

The original and hidden competition datasets are not included in this repository.

## 3. Methodology

The implemented machine learning pipeline consists of:

1. Dataset exploration and integrity verification.
2. Stratified patient-level dataset partitioning.
3. Audio segmentation into five-second windows.
4. Extraction of 64-band log-mel spectrograms.
5. Training-only feature normalization.
6. Patient-aware class-balanced sampling.
7. MLP and CNN architecture development.
8. Training-only spectrogram augmentation.
9. Validation-based model selection and early stopping.
10. Patient-level probability aggregation.
11. Four-fold cross-validation.
12. Independent held-out test evaluation.
13. Hidden competition inference.

Segment-level class probabilities are averaged within each recording and subsequently across recordings belonging to the same patient.

The weighted accuracy metric assigns class weights of 5, 3, and 1 to Present, Unknown, and Absent, respectively.

## 4. Model Development

### Multilayer Perceptron (MLP)

Three MLP configurations were investigated:

- Original MLP architecture.
- Reduced-capacity MLP architecture.
- MLP with location-aware training sampling.

The selected MLP uses the original network architecture combined with location-aware sampling during training. Recording location is not supplied as an explicit model input.

### Convolutional Neural Network (CNN)

Three CNN configurations were investigated:

- **CNN v1:** Initial convolutional architecture.
- **CNN v2:** Residual multi-scale convolutional architecture incorporating Group Normalization and attention pooling.
- **CNN v3:** CNN v2 architecture combined with training-only SpecAugment regularization.

CNN v3 was selected for final evaluation and hidden competition inference based on validation weighted accuracy.

### Validation Performance

| Model | Weighted Accuracy |
|---|---:|
| Original MLP | 58.36% |
| Reduced-capacity MLP | 56.13% |
| Location-aware MLP | 59.11% |
| CNN v1 | 68.40% |
| CNN v2 | 77.32% |
| CNN v3 | **78.81%** |

## 5. Final Experimental Results

Both selected classifiers were evaluated on the same independent test partition containing 142 patients.

| Metric | Selected MLP | Selected CNN |
|---|---:|---:|
| Standard accuracy | 76.06% | **84.51%** |
| Weighted accuracy | 66.67% | **77.04%** |
| Macro F1-score | 47.79% | **63.95%** |
| Model parameters | 2,605,827 | **610,788** |

The selected CNN improved weighted accuracy by 10.37 percentage points while reducing the number of model parameters by approximately 76.56%.

### Class-Specific Recall

| Class | Selected MLP | Selected CNN |
|---|---:|---:|
| Absent | 85.71% | 92.38% |
| Present | 66.67% | 77.78% |
| Unknown | 0.00% | 20.00% |

### Independent Test Confusion Matrices

Rows represent true labels and columns represent predicted labels.

**Selected MLP**

| True / Predicted | Absent | Present | Unknown |
|---|---:|---:|---:|
| Absent | 90 | 14 | 1 |
| Present | 9 | 18 | 0 |
| Unknown | 7 | 3 | 0 |

**Selected CNN**

| True / Predicted | Absent | Present | Unknown |
|---|---:|---:|---:|
| Absent | 97 | 6 | 2 |
| Present | 5 | 21 | 1 |
| Unknown | 5 | 3 | 2 |

### Four-Fold Cross-Validation

Four-fold patient-level cross-validation of the selected CNN training approach was conducted within the original training partition.

| Metric | Mean ± Standard Deviation |
|---|---:|
| Standard accuracy | 78.45% ± 5.01% |
| Weighted accuracy | 78.32% ± 5.23% |

Feature normalization and model training were performed independently within each fold.

### Baseline Comparison

| Metric | Majority-Class Baseline | CNN v3 |
|---|---:|---:|
| Standard accuracy | 73.94% | 84.51% |
| Weighted accuracy | 38.89% | 77.04% |
| Macro F1-score | 28.34% | 63.95% |

The selected CNN substantially outperformed the majority-class baseline, particularly under the weighted accuracy metric.

Detailed classification reports, confusion matrices, and architecture comparisons are available in the results directory.

## 6. Repository Structure

| File or Directory | Description |
|---|---|
| `Heart_Murmur_Classification.ipynb` | Complete implementation, experimental analysis, visualizations, and discussion |
| `requirements.txt` | Recorded Python dependency versions |
| `checkpoints/` | Selected MLP and CNN model checkpoints |
| `results/` | Experimental metrics, classification reports, confusion matrices, and structured summaries |
| `README.md` | Project documentation and execution instructions |
| `.gitignore` | Repository exclusion rules |

Original dataset files, hidden competition dataset files, virtual environments, and the standalone competition submission CSV are excluded from version control.

## 7. Installation and Execution

### 7.1. Software Environment

The project was developed using Python 3.12.12 in a dedicated virtual environment.

The main dependencies are:

- NumPy
- Pandas
- SciPy
- Librosa
- SoundFile
- Scikit-learn
- PyTorch
- Matplotlib
- Seaborn
- IPykernel

The original experiments were executed on an Apple Silicon MacBook Pro using Metal Performance Shaders (MPS) acceleration.

The notebook includes automatic computational device selection between MPS, CUDA, and CPU.

### 7.2. Clone the Repository

Open a terminal and execute:

    git clone https://github.com/Elbro1234/HeartMurmur.git
    cd HeartMurmur

Alternatively, download the repository directly from GitHub using the **Code → Download ZIP** option.

### 7.3. Create a Virtual Environment

    python3.12 -m venv .venv

Activate the environment on macOS or Linux:

    source .venv/bin/activate

On Windows:

    .venv\Scripts\activate

### 7.4. Install Dependencies

    python -m pip install -r requirements.txt

### 7.5. Prepare the Dataset

Download the original CirCor DigiScope dataset, version 1.0.3, and extract it into the project directory.

The expected directory structure is:

    HeartMurmur/
        Heart_Murmur_Classification.ipynb
        README.md
        requirements.txt
        checkpoints/
        results/
        the-circor-digiscope-phonocardiogram-dataset-1.0.3/
            training_data/

For hidden competition inference, the separately supplied `CirCor_test_students` directory must also be placed inside the project directory.

### 7.6. Execute the Notebook

1. Open the project directory in Visual Studio Code.
2. Ensure that the Python and Jupyter extensions are installed.
3. Open `Heart_Murmur_Classification.ipynb`.
4. Select the Python kernel associated with the virtual environment.
5. Verify that the project and dataset paths correspond to the local environment.
6. Execute the notebook sequentially from the beginning.

The complete execution includes multiple training experiments and four-fold cross-validation. Execution time depends on the available hardware.

If the hidden competition dataset is unavailable, skip the competition inference section and any subsequent operations that depend on its generated variables or files.

Saved notebook outputs and exported experimental results can be inspected without repeating the training process.

## 8. Saved Model Checkpoints

The repository includes both selected model checkpoints:

| Checkpoint | Size |
|---|---:|
| `checkpoints/final_cnn_v3.pt` | 2.41 MB |
| `checkpoints/final_location_aware_mlp.pt` | 10.01 MB |

The checkpoints preserve the selected model parameters and associated preprocessing information.

## 9. Experimental Results

The following experimental artifacts are provided inside the `results` directory:

- `final_architecture_comparison.csv`
- `final_class_recall_comparison.csv`
- `final_baseline_comparison.csv`
- `mlp_test_classification_report.csv`
- `cnn_test_classification_report.csv`
- `mlp_test_confusion_matrix.csv`
- `cnn_test_confusion_matrix.csv`
- `final_project_summary.json`

These files provide direct access to the principal experimental results without requiring the complete notebook execution.

## 10. Reproducibility

The project incorporates several measures to improve experimental reproducibility:

- Fixed random seed of 42.
- Stratified patient-level data partitioning.
- Training-only feature normalization.
- Patient-aware class-balanced sampling.
- Validation-based model selection.
- Independent held-out test evaluation.
- Saved model checkpoints.
- Recorded software dependency versions.
- Exported experimental results.

The independent test partition was not used for model selection or subsequent optimization.

Exact numerical reproducibility across different hardware platforms and software environments is not guaranteed. Complete execution on an alternative computing environment has not been independently verified.

## 11. Limitations and Future Work

The principal limitation of the developed classifiers is the recognition of the Unknown murmur class.

Although cross-validation demonstrated that the selected CNN can learn useful patterns associated with this class, its performance remained variable across patient partitions.

Additional limitations include:

- Dataset class imbalance.
- Limited availability of Unknown-class patients.
- Potential differences in recording quality between patient partitions.
- Potential optimism in cross-validation estimates due to checkpoint selection using the corresponding fold validation data.
- Absence of independent external clinical validation.
- Absence of formal probability calibration.

Future research could investigate quality-aware probability aggregation, self-supervised audio representations, explicit recording-location information, probability calibration, and more extensive independent validation.

This project was developed exclusively for academic research purposes and is not intended for clinical diagnosis.

## 12. Conclusion

The experimental results demonstrate that convolutional neural networks provide a more effective and parameter-efficient approach to patient-level heart murmur classification than the investigated multilayer perceptron architectures.

The selected CNN achieved an independent test weighted accuracy of 77.04%, outperforming both the selected MLP and the majority-class baseline.

Nevertheless, reliable recognition of the Unknown murmur class remains an important challenge requiring further investigation.

---

**Machine Learning II — CC3043**

Faculty of Sciences, University of Porto (FCUP)

Academic Year 2026/2027

**Project Repository:** https://github.com/Elbro1234/HeartMurmur