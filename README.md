# Unsupervised Domain Adaptation: MNIST → USPS (DANN & CORAL)

PyTorch implementation comparing **Source-Only**, **Domain-Adversarial Neural Network (DANN)**, and **Deep CORAL** for unsupervised domain adaptation from **MNIST** (source, labeled) to **USPS** (target, unlabeled).

---

## Results

All models share the same convolutional backbone and are trained for **20 epochs** (`batch_size=128`, `seed=42`). Both DANN and CORAL are warm-started from the Source-Only weights (`F_src`, `C_src`) for training stability.

| Method | Source Test Acc (MNIST) | Target Test Acc (USPS) | Target Gain vs. Source-Only |
| :--- | :---: | :---: | :---: |
| **Source-Only** (baseline) | 99.22% | 73.84% | — |
| **Deep CORAL** ($\lambda_{\text{coral}} = 0.02$) | **99.35%** | 75.24% | +1.40% |
| **DANN** ($\lambda_{\text{domain}} = 0.2$) | 98.96% | **88.94%** | **+15.10%** |

### Sample Inputs

| Source Domain (MNIST) | Target Domain (USPS) |
| :---: | :---: |
| ![Sample MNIST digits](assets/sample_mnist.png) | ![Sample USPS digits](assets/sample_usps.png) |

### Training Dynamics

#### DANN (Gradient Reversal)
![DANN Training Losses and Test Accuracy](assets/dann_curves.png)
![DANN Domain Classifier Accuracy and Lambda Schedule](assets/dann_lambda.png)

#### Deep CORAL (Covariance Alignment)
![CORAL Training Losses and Test Accuracy](assets/coral_curves.png)
![CORAL Weight Schedule](assets/coral_lambda.png)

---

## Architecture & Training Details

* **Feature Extractor (`FeatureExtractor`)**:
  `Conv2d(1 → 32, k=5)` → `ReLU` → `MaxPool2d(2)` → `Conv2d(32 → 48, k=5)` → `ReLU` → `MaxPool2d(2)` → `Flatten` (`768`-dim features)
* **Label Classifier (`LabelClassifier`)**:
  `Linear(768 → 100)` → `ReLU` → `Linear(100 → 10)` trained with `CrossEntropyLoss`
* **Domain Classifier (`DomainClassifier`)** *(DANN only)*:
  `Linear(768 → 100)` → `ReLU` → `Linear(100 → 1)` trained with `BCEWithLogitsLoss` behind a custom **Gradient Reversal Layer (`GRL`)**
* **Schedule & Stability**:
  * Logistic weight ramp: $\lambda_t = \lambda_{\max} \cdot \left(\frac{2}{1 + e^{-5p}} - 1\right)$ where $p = \frac{\text{epoch}}{N - 1}$
  * Gradient norm clipping (`max_norm = 5.0`)
  * Lower discriminator learning rate for DANN (`0.1 * lr` for `D_net`, `lr = 1e-3` for `F_net`/`C_net`)

---

## Repository Structure

```text
.
├── dann.ipynb          # Complete implementation, training loops, and plots
├── assets/             # Extracted visualizations from notebook runs
├── requirements.txt    # Python dependencies
└── .gitignore
```

---

## Getting Started

1. **Create and activate a virtual environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook**
   Open `dann.ipynb` in Jupyter or VS Code and run all cells. MNIST and USPS datasets will be downloaded automatically to `./data/` via `torchvision.datasets`.
