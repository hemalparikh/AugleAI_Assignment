# Augle AI Intern Assignment
## Automated Curation, Vision Training & LLM Data Auditing

**Track:** AI / ML Engineering  
**Project:** Industrial Robotic Arm Segmentation and Data Auditing  
**Frameworks:** Python, PyTorch, OpenCV, Playwright, TensorBoard, Gemini API  
**Repository:** [AugleAI_Assignment](https://github.com/hemalparikh/AugleAI_Assignment)

---

# 1. Project Overview

This project implements an end-to-end intelligent data pipeline that combines automated data collection, zero-shot annotation, custom deep-learning segmentation, and LLM-powered dataset auditing.

The system is designed to identify and segment industrial robotic arms from images while providing an intelligent auditing interface for analyzing annotation statistics and model-training metrics.

The project integrates three major components:

- **Automated Data Curation:** Collecting, filtering, and annotating robotic arm images.
- **Custom Vision Model Training:** Building and training a U-Net-style CNN from scratch using PyTorch.
- **Agentic RAG Data Auditor:** Using retrieval-augmented generation and Python tool calling to analyze annotation data and training metrics.

## Key Features

- Playwright-based automated image collection.
- Collection target of at least 150 high-resolution images.
- Image filtering and dataset curation.
- Foundation-model-assisted zero-shot annotation.
- COCO-format annotation generation and validation.
- OpenCV-based preprocessing and affine augmentation.
- Custom PyTorch Dataset and DataLoader.
- U-Net-style CNN architecture implemented from scratch.
- Manual training loop with custom BCE + Dice loss.
- Adam optimizer, learning-rate scheduling, and early stopping.
- TensorBoard experiment tracking.
- Dice Score and IoU-based evaluation.
- Gemini-powered RAG auditor with Python tool calling.
- Automated tests for RAG retrieval.

---

# 2. System Architecture

The pipeline consists of three major phases.

```text
                  PHASE 1: DATA COLLECTION
                           |
                           v
             Playwright Image Collection
                           |
                           v
                 Image Dataset Curation
                           |
                           v
            Foundation Model Auto-Annotation
                           |
                           v
                COCO JSON Annotation File
                           |
                           v
                 COCO Schema Validation
                           |
                           v
              OpenCV Preprocessing Pipeline
                           |
                           v
                  PHASE 2: MODEL TRAINING
                           |
                           v
              Custom PyTorch Dataset / Loader
                           |
                           v
               Custom U-Net Style CNN Model
                           |
                           v
                 Manual Training Loop
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
         BCE + Dice    LR Scheduler   Early Stopping
             |
             v
        TensorBoard Logging
             |
             v
        Model Evaluation
         Dice Score / IoU
             |
             v
               PHASE 3: RAG AUDITOR
                           |
             +-------------+-------------+
             |                           |
             v                           v
        COCO Annotations            Training Metrics
             |                           |
             +-------------+-------------+
                           |
                           v
                 Chunking and Indexing
                           |
                           v
                 TF-IDF Vectorization
                           |
                           v
                 Cosine Similarity
                      Retrieval
                           |
                           v
                  Gemini LLM Auditor
                           |
                           v
               Python Tool Calling
                           |
                           v
             Dataset and Model Insights
```

---

# 3. Phase 1 — Automated Collection and Zero-Shot Annotation

## 3.1 Image Collection

The target object category is:

`industrial_robotic_arm`

Playwright is used to automate browser-based image collection.

The collection pipeline is designed to retrieve high-resolution images of industrial robotic arms for segmentation and analysis.

Dataset statistics:

| Dataset Stage | Image Count |
|---|---:|
| Collected raw images | 150 |
| Manually curated filtered images | 52 |
| Images in COCO annotation dataset | 18 |
| Object annotations | 18 |

The collected images are filtered to remove unrelated images and improve dataset relevance.

## 3.2 Automatic Annotation

The annotation pipeline uses a foundation vision model to generate object annotations for the robotic arm category.

The generated annotations include object localization information and segmentation-related data used during training.

The annotation workflow produces:

- Image metadata.
- Object category information.
- Bounding-box coordinates.
- Segmentation annotations.
- COCO-compatible annotation records.

The annotations are stored in:

`data/annotations/instances.json`

## 3.3 COCO Dataset Format

The dataset is structured using the COCO JSON format.

The annotation file contains the standard components:

- `images`
- `annotations`
- `categories`

Each annotation is associated with an image and a category.

The category used in the project is:

```json
{
  "id": 1,
  "name": "industrial_robotic_arm"
}
```

The dataset is validated before proceeding to model training.

## 3.4 OpenCV Preprocessing

OpenCV is used for image preprocessing and geometric augmentation.

The preprocessing pipeline includes:

- Image resizing to 256 × 256.
- Pixel-value normalization to the range [0, 1].
- Binary mask generation.
- Affine transformations.
- Rotation, scaling, and translation augmentation.

The same affine transformation matrix is applied to the image and segmentation mask to maintain spatial alignment.

Interpolation methods:

| Data Type | Interpolation |
|---|---|
| RGB Image | Bilinear interpolation |
| Segmentation Mask | Nearest-neighbor interpolation |

Nearest-neighbor interpolation is used for masks to preserve discrete class labels and prevent invalid intermediate mask values.

Training samples use augmentation, while validation samples remain unaugmented.

---

# 4. Phase 2 — Custom PyTorch Model Training

## 4.1 Custom Dataset and DataLoader

The custom Dataset implementation is located in:

`src/dataset.py`

The Dataset class reads image metadata and annotations from the COCO JSON file and produces image-mask pairs for segmentation training.

The Dataset pipeline performs:

1. COCO JSON parsing.
2. Image loading.
3. Annotation-to-mask conversion.
4. Resizing and normalization.
5. Training-only affine augmentation.
6. Tensor conversion.

The DataLoader handles batching and sample iteration during training.

## 4.2 Model Architecture

The segmentation model is a custom U-Net-style encoder-decoder CNN implemented from scratch.

The architecture does not use a pretrained ResNet or other off-the-shelf backbone.

### Encoder

The encoder extracts hierarchical visual features using convolutional blocks.

| Block | Input Channels | Output Channels |
|---|---:|---:|
| Encoder Block 1 | 3 | 32 |
| Encoder Block 2 | 32 | 64 |
| Encoder Block 3 | 64 | 128 |

Each convolutional block consists of:

- Two 3 × 3 convolution layers.
- Batch Normalization.
- ReLU activation.

Max pooling with a 2 × 2 kernel reduces the spatial dimensions between encoder stages.

### Bottleneck

The bottleneck uses 256 channels to capture higher-level contextual information.

### Decoder

The decoder progressively upsamples the feature maps using transposed convolutions.

| Decoder Stage | Channel Transition |
|---|---|
| Decoder 1 | 256 → 128 |
| Decoder 2 | 128 → 64 |
| Decoder 3 | 64 → 32 |

Skip connections concatenate the corresponding encoder feature maps with decoder feature maps.

### Output Layer

A 1 × 1 convolution maps the final 32 channels to one output logit channel.

| Property | Value |
|---|---|
| Input Shape | `(3, 256, 256)` |
| Output Shape | `(1, 256, 256)` |
| Task | Binary Segmentation |
| Output | Robotic Arm Segmentation Mask |

## 4.3 Architectural Justification

The U-Net-style architecture was selected because segmentation requires both high-level object understanding and accurate spatial localization.

- **3 × 3 Convolutions:** Capture local spatial patterns while maintaining manageable computational complexity.
- **Progressive Channel Expansion:** Increases feature representation capacity as spatial resolution decreases.
- **Max Pooling:** Reduces computational cost while extracting increasingly abstract features.
- **Bottleneck:** Captures deeper contextual representations.
- **Skip Connections:** Preserve spatial details lost during downsampling and improve boundary reconstruction.
- **Transposed Convolutions:** Restore spatial resolution in the decoder.
- **1 × 1 Output Convolution:** Produces a single segmentation logit for binary mask prediction.

The model is trained from scratch, satisfying the assignment requirement for a custom CNN architecture.

## 4.4 Custom Training Loop

The training implementation is located in:

`src/train.py`

The project uses a manual PyTorch training loop without Trainer wrappers.

Training components:

| Component | Implementation |
|---|---|
| Model | Custom U-Net-style CNN |
| Loss Function | BCE + Dice Loss |
| Optimizer | Adam |
| Learning Rate Scheduler | ReduceLROnPlateau |
| Early Stopping | Implemented |
| Train/Validation Split | Deterministic |
| Random Seed | 42 |
| Experiment Tracking | TensorBoard |
| Checkpointing | Best validation model |

### Loss Function

The custom loss combines Binary Cross-Entropy and Dice Loss.

\[
L_{\text{total}} = L_{\text{BCE}} + L_{\text{Dice}}
\]

Dice Loss is defined as:

\[
L_{\text{Dice}} =
1 -
\frac{2\sum_i p_i y_i + \epsilon}
{\sum_i p_i + \sum_i y_i + \epsilon}
\]

Where:

- \(p_i\) represents predicted mask probabilities.
- \(y_i\) represents ground-truth mask values.
- \(\epsilon\) is a small constant for numerical stability.

The BCE component provides pixel-level classification supervision, while Dice Loss encourages overlap between predicted and ground-truth segmentation masks.

## 4.5 Training Results

Latest verified training run:

| Metric | Result |
|---|---:|
| Best Validation Loss | 0.6433 |
| Best Model Checkpoint | `outputs/checkpoints/best_model.pth` |

The best checkpoint is saved based on validation performance.

---

# 5. Model Evaluation

The trained segmentation model is evaluated using Dice Score and Intersection over Union (IoU).

## 5.1 Evaluation Metrics

### Dice Score

\[
Dice =
\frac{2|P \cap G|}
{|P| + |G|}
\]

### Intersection over Union

\[
IoU =
\frac{|P \cap G|}
{|P \cup G|}
\]

Where:

- \(P\) is the predicted segmentation mask.
- \(G\) is the ground-truth segmentation mask.

## 5.2 Latest Evaluation Results

| Metric | Score |
|---|---:|
| Validation Images | 3 |
| Mean Dice Score | 0.7583 |
| Mean IoU Score | 0.6215 |
| Overall Dice Score | 0.7186 |
| Overall IoU Score | 0.5608 |

These metrics indicate the overlap between the predicted robotic arm masks and the ground-truth masks.

Evaluation visualizations are saved in:

`outputs/visualizations/evaluation/`

Example files:

- `evaluation_1.png`
- `evaluation_2.png`
- `evaluation_3.png`

Visual inspection of the evaluation predictions was also performed.

---

# 6. TensorBoard Experiment Tracking

TensorBoard is integrated to monitor training progress and experiment behavior.

Tracked information includes:

- Training loss.
- Validation loss.
- Sample images and segmentation outputs.
- Training progress across epochs.

Launch TensorBoard:

```bash
tensorboard --logdir outputs/logs
```

Open the local URL displayed in the terminal to view the experiment dashboard.

---

# 7. Phase 3 — Agentic RAG Data Auditor

The RAG auditor is implemented in:

`src/llm_auditor.py`

The system combines retrieval-augmented generation with custom Python tools to analyze annotation data and training metrics.

## 7.1 Context Ingestion

The auditor ingests two primary sources:

1. COCO annotation JSON.
2. Training metrics CSV.

The documents are chunked and indexed using a TF-IDF vectorizer.

Retrieval uses cosine similarity to identify relevant chunks for a user's natural-language query.

The retrieved information is supplied to the Gemini model as contextual grounding.

## 7.2 RAG Pipeline

The workflow consists of:

1. Loading COCO annotations and training metrics.
2. Converting structured data into text chunks.
3. Building a TF-IDF vector representation.
4. Retrieving relevant chunks using cosine similarity.
5. Passing retrieved context to the Gemini model.
6. Using Python tool calling for numerical analysis.
7. Producing a data-grounded response.

## 7.3 Natural Language Query Interface

The auditor supports questions related to:

- Bounding-box statistics.
- Annotation areas.
- Dataset category distribution.
- Annotation quality.
- Training loss.
- Validation metrics.
- Dice Score and IoU.
- Dataset and model statistical health.

Example queries:

```text
Analyze the bounding-box statistics of the robotic arm dataset.

Identify suspiciously small bounding boxes.

What is the distribution of annotation categories?

Analyze the training and validation loss.

Summarize the validation Dice Score and IoU.

Evaluate the statistical health of the dataset.
```

## 7.4 Python Tool Calling

The Gemini model has access to custom Python analysis tools.

### Annotation Analysis Tool

`analyze_bbox_annotations()`

This tool parses the COCO annotation JSON and computes annotation statistics, including:

- Bounding-box area.
- Minimum bounding-box area.
- Maximum bounding-box area.
- Mean bounding-box area.
- Annotation counts.
- Category-level information.

### Training Metrics Analysis Tool

`analyze_training_metrics()`

This tool parses the training metrics CSV and computes information related to:

- Training loss.
- Validation loss.
- Epoch-wise metrics.
- Training performance trends.

These tools enable the LLM to perform numerical analysis using the underlying dataset and metrics instead of relying only on generated text.

## 7.5 Demonstration Scenarios

Two distinct tool-assisted scenarios are implemented.

### Demo 1 — Bounding-Box Annotation Analysis

Run:

```bash
python src/llm_auditor.py --demo 1
```

This scenario demonstrates:

- RAG ingestion of COCO annotation data.
- Retrieval of relevant annotation information.
- Python tool calling for bounding-box statistics.
- LLM-assisted interpretation of annotation statistics.

Verified annotation statistics from the project:

| Metric | Result |
|---|---:|
| Total Annotations | 18 |
| Minimum Bounding-Box Area | 33,744.89 |
| Maximum Bounding-Box Area | 1,115,021.20 |
| Mean Bounding-Box Area | 624,539.33 |

### Demo 2 — Training Metrics Analysis

Run:

```bash
python src/llm_auditor.py --demo 2
```

This scenario demonstrates:

- Retrieval from the training metrics CSV.
- Epoch-wise training and validation metric analysis.
- Python tool calling for metrics computation.
- LLM-assisted interpretation of training behavior.

The two scenarios demonstrate different tool-assisted workflows over separate data sources.

---

# 8. End-to-End Demonstration with Logged Outputs

This section documents the execution of the RAG-based Data Auditor using the COCO annotation dataset and training metrics CSV.

Both demonstration scenarios were executed successfully. The auditor ingested the dataset, retrieved relevant contextual information, invoked Python analysis tools, and generated data-grounded responses using Gemini.

## 8.1 RAG Ingestion

At the beginning of each demo execution, the RAG pipeline completed ingestion:

```text
RAG INGESTION COMPLETED
Annotation chunks: 18
Metrics chunks: 28
Total indexed documents: 46
```

## 8.2 Demo 1 — Bounding-Box Annotation Analysis

**Command:**

```bash
python src/llm_auditor.py --demo 1
```

**Captured execution output:**

```text
RAG INGESTION COMPLETED
Annotation chunks: 18
Metrics chunks: 28
Total indexed documents: 46

Running Demo Scenario 1...

AUDITOR RESPONSE
============================================================
### 1. Direct Answer

The dataset consists of a single category
(industrial_robotic_arm) with a total of 18 annotations
across the analyzed samples.

There are 0 suspiciously small bounding boxes identified
in the dataset.

Minimum area: 33,744.89 pixels
Maximum area: 1,115,021.20 pixels
Mean area: 624,539.33 pixels

### 2. Evidence from Retrieved Context

Total Annotations: 18
Valid BBoxes: 18
Suspicious Boxes (< threshold): 0

### 3. Data Quality Concerns

- Lack of category diversity.
- Small annotation sample size.
- No part-level annotation breakdown.

### 4. Actionable Recommendations

- Expand the dataset with varied lighting conditions,
  camera angles, and factory environments.
- Introduce multi-class annotations where applicable.
- Perform manual visual audits of segmentation masks.
- Improve data augmentation.
```

**Demo 1 Result:** The auditor retrieved annotation context and analyzed bounding-box statistics using the custom Python analysis tool.

## 8.3 Demo 2 — Training Metrics Analysis

**Command:**

```bash
python src/llm_auditor.py --demo 2
```

**Captured execution output:**

```text
RAG INGESTION COMPLETED
Annotation chunks: 18
Metrics chunks: 28
Total indexed documents: 46

Running Demo Scenario 2...

AUDITOR RESPONSE
============================================================
### 1. Direct Answer

Total Epochs: 28

Best Validation Dice: 0.7800 (Epoch 18)
Best Validation IoU: 0.6522 (Epoch 18)
Lowest Validation Loss: 0.6433 (Epoch 21)

Final Epoch (Epoch 28) Comparison:

Training Loss: 0.5659
Validation Loss: 0.7141
Loss Gap: 0.1482

Training Dice: 0.7805
Validation Dice: 0.7574
Dice Gap: 0.0231

Training IoU: 0.6516
Validation IoU: 0.6330
IoU Gap: 0.0186

Overfitting Determination:
possible_overfitting: false

### 2. Evidence from Retrieved Context

Best validation performance peaks around Epoch 18.

Lowest validation loss occurs at Epoch 21.

Final epoch metrics show stable convergence with
a learning rate reduced to 0.00025.

### 3. Data Quality Concerns

Validation instability was observed in selected early
and mid-training epochs.

### 4. Actionable Recommendations

- Consider learning-rate warmup or smoother scheduling.
- Investigate validation samples associated with
  high validation loss.
- Introduce robust spatial and intensity augmentations.
```

**Demo 2 Result:** The auditor retrieved training-metric context and used the custom Python analysis tool to evaluate epoch-wise performance, validation metrics, and possible overfitting.

## 8.4 End-to-End Demo Summary

| Component | Execution Result |
|---|---|
| RAG Ingestion | Completed |
| Annotation Context Indexing | 18 chunks |
| Training Metrics Indexing | 28 chunks |
| Total Indexed Documents | 46 |
| Demo 1 — Annotation Analysis | Successfully executed |
| Demo 2 — Training Metrics Analysis | Successfully executed |
| Python Analysis Tools | Used for numerical analysis |
| Gemini Auditor Responses | Generated |
| Dataset Recommendations | Generated |
| Training Recommendations | Generated |

The two demonstration scenarios validate the RAG auditor's ability to analyze structured annotation data and training metrics through retrieval-grounded LLM reasoning and Python tool calling.


# 9. Automated Testing

Automated tests are implemented in:

`tests/test_rag_retrieval.py`

Run the test suite:

```bash
python -m pytest tests/test_rag_retrieval.py -v
```

Latest recorded test result:

```text
3 passed in 5.26s
```

The tests validate retrieval behavior for:

- Bounding-box area-related queries.
- Training loss, validation Dice, and IoU queries.
- Annotation category distribution queries.

---

# 10. Installation and Setup

## Prerequisites

- Python.
- Git.
- pip.
- Gemini API key for the LLM auditor.

## Step 1 — Clone the Repository

```bash
git clone https://github.com/hemalparikh/AugleAI_Assignment.git
cd AugleAI_Assignment
```

## Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

## Step 3 — Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependencies are specified in `requirements.txt`.

## Step 4 — Configure the Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace the placeholder with your API key.

**Security:** Never commit the `.env` file or expose API credentials in the repository.

---

# 11. Running Individual Components

## Validate Annotations

```bash
python src/validate_annotations.py
```

## Train the Model

```bash
python src/train.py
```

## Evaluate the Model

```bash
python src/evaluate.py
```

## Run Annotation Analysis

```bash
python src/llm_auditor.py --demo 1
```

## Run Training Metrics Analysis

```bash
python src/llm_auditor.py --demo 2
```

## Run Automated Tests

```bash
python -m pytest tests/test_rag_retrieval.py -v
```

---

# 12. Project Structure

```text
AugleAI_Assignment/
│
├── data/
│   ├── annotations/
│   │   └── instances.json
│   ├── filtered_images/
│   └── raw/
│
├── models/
│
├── outputs/
│   ├── checkpoints/
│   ├── logs/
│   └── visualizations/
│       └── evaluation/
│
├── src/
│   ├── collect_and_annotate.py
│   ├── annotate_dataset.py
│   ├── auto_annotate.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── filter_dataset.py
│   ├── llm_auditor.py
│   ├── model.py
│   ├── train.py
│   └── validate_annotations.py
│
├── tests/
│   └── test_rag_retrieval.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

Generated outputs, local environment files, and large files may be excluded from version control through `.gitignore`.

---

# 13. Reproducibility and Security

The project incorporates the following reproducibility and security practices:

- Deterministic train/validation split using seed 42.
- Custom model architecture defined in source code.
- Manual training loop.
- Best-model checkpoint saving.
- TensorBoard experiment tracking.
- COCO-format annotation storage.
- Dependency version specification in `requirements.txt`.
- Automated retrieval tests.
- Environment variables for API key configuration.
- `.gitignore` rules for local environments, API credentials, and generated artifacts.

---

# 14. Limitations and Future Improvements

Potential improvements include:

- Increasing the number of manually verified annotations.
- Expanding the dataset to include robotic arms from different viewpoints and industrial environments.
- Improving segmentation performance through additional training data.
- Adding annotation-quality thresholds and automated anomaly detection.
- Evaluating the model on a larger independent test dataset.
- Integrating richer vector-store retrieval.
- Adding more LLM tool-calling scenarios for class imbalance and annotation anomaly detection.
- Providing a single automated orchestration script for the full pipeline.

The current model evaluation uses a small validation dataset, so the reported metrics should be interpreted accordingly.

---

# 15. Conclusion

This project demonstrates an integrated AI/ML engineering pipeline covering automated data collection, foundation-model-assisted annotation, COCO dataset processing, custom CNN segmentation, PyTorch model training, experiment tracking, and LLM-driven dataset auditing.

The implementation emphasizes:

- Data engineering and geometric consistency.
- Custom deep-learning architecture design.
- Manual training-loop implementation.
- Structured dataset validation.
- Retrieval-grounded LLM analysis.
- Python tool calling.
- Reproducibility and software engineering practices.

The resulting system connects computer vision training with intelligent dataset auditing, demonstrating an end-to-end approach to building and analyzing an AI pipeline.

---

**Developed as part of the AI Intern Assignment — AI / ML Engineering Track.**
