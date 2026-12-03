# Augle AI Intern Assignment — Automated Curation, Vision Training & LLM Data Auditing

## Project Overview

This project implements an end-to-end AI/ML pipeline for industrial robotic arm segmentation and dataset auditing.

The pipeline includes:
- Automated image collection using Playwright.
- Image curation and zero-shot annotation using a foundation vision model.
- COCO-format dataset validation.
- Custom PyTorch CNN for binary segmentation.
- OpenCV-based preprocessing and affine augmentation.
- Manual training loop with custom loss, learning-rate scheduling, and early stopping.
- TensorBoard experiment tracking.
- Gemini-powered Retrieval-Augmented Generation (RAG) auditor with Python tool calling.
- Automated tests for RAG retrieval.

## Project Pipeline

1. Collect high-resolution robotic arm images.
2. Filter irrelevant images and generate annotations.
3. Validate annotations in COCO JSON format.
4. Preprocess images and masks to 256 × 256.
5. Train a custom CNN segmentation model.
6. Evaluate segmentation metrics and visualize predictions.
7. Ingest annotation data and training metrics into the RAG auditor.
8. Query the auditor and run tool-assisted dataset/training analysis.

## Model Architecture

The segmentation model is a custom U-Net-style encoder-decoder CNN implemented from scratch. It does not use a pretrained ResNet or similar backbone.

### Encoder

The encoder extracts hierarchical features using three convolution blocks:
- Block 1: 3 → 32 channels
- Block 2: 32 → 64 channels
- Block 3: 64 → 128 channels

Each convolution block contains:
- Two 3 × 3 convolution layers
- Batch Normalization
- ReLU activation

Max pooling with a 2 × 2 kernel reduces spatial dimensions between encoder stages.

### Bottleneck

The bottleneck uses a convolution block with 256 channels to learn high-level representations.

### Decoder

The decoder uses transposed convolutions for upsampling and concatenates encoder features through skip connections.

Decoder channel stages:
- 256 → 128
- 128 → 64
- 64 → 32

Skip connections preserve spatial details that may be lost during downsampling and help recover object boundaries during segmentation.

### Output Layer

A 1 × 1 convolution maps the final 32 channels to one segmentation logit channel.

Input shape: `(3, 256, 256)`

Output shape: `(1, 256, 256)`

The output represents a binary segmentation mask for the robotic arm.

## Dataset and Annotation

The target object category is `industrial_robotic_arm`.

The collection workflow targets at least 150 high-resolution images. The manually curated filtered image directory contains 52 images, and the COCO annotation dataset used for training contains 18 annotated images with 18 object annotations.

Annotations are stored in COCO JSON format.

The dataset implementation:
- Reads image information and annotations from COCO JSON.
- Generates binary segmentation masks.
- Resizes images and masks to 256 × 256.
- Normalizes image values to the range [0, 1].
- Applies affine augmentation to training samples only.

Affine augmentation includes small rotations, scaling, and translations. The same transformation matrix is applied to the image and mask, using bilinear interpolation for images and nearest-neighbor interpolation for masks.

## Training

The model is trained using a custom PyTorch training loop.

Training features:
- Custom CNN architecture.
- Custom BCE + Dice loss.
- Adam optimizer.
- ReduceLROnPlateau learning-rate scheduler.
- Early stopping.
- Deterministic train/validation split using seed 42.
- TensorBoard scalar and sample-image logging.
- Best-model checkpoint saving.

The training dataset uses affine augmentation, while the validation dataset remains unaugmented.

### Training Result

Latest training run:

| Metric | Result |
|---|---:|
| Best Validation Loss | 0.6433 |
| Checkpoint | `outputs/checkpoints/best_model.pth` |

## Evaluation

Evaluation is performed on the validation set.

### Latest Evaluation Metrics

| Metric | Score |
|---|---:|
| Validation Images | 3 |
| Mean Dice Score | 0.7583 |
| Mean IoU Score | 0.6215 |
| Overall Dice Score | 0.7186 |
| Overall IoU Score | 0.5608 |

Evaluation visualizations are saved in:

`outputs/visualizations/evaluation/`

Example files:
- `evaluation_1.png`
- `evaluation_2.png`
- `evaluation_3.png`

Visual inspection of the first evaluation output indicated that the predicted segmentation was almost accurate.

## TensorBoard Experiment Tracking

TensorBoard is used to monitor training and validation metrics and sample images.

Launch TensorBoard:

```bash
tensorboard --logdir outputs/logs
```

Open the local TensorBoard URL shown in the terminal.

## Agentic RAG Data Auditor

The RAG auditor is implemented in `src/llm_auditor.py`.

### Context Ingestion

The auditor ingests:
- COCO annotation JSON.
- Training metrics CSV.

The data is chunked and indexed using a TF-IDF vectorizer and cosine similarity retrieval.

### Natural Language Queries

The auditor supports queries about:
- Robotic arm bounding-box statistics.
- Annotation information.
- Training and validation loss.
- Dice and IoU metrics.
- Dataset statistical health.

### Python Tool Calling

The Gemini model has access to custom Python analysis tools, including:
- `analyze_bbox_annotations()`
- `analyze_training_metrics()`

These tools compute statistics from the underlying annotation and training metrics data.

### Demo Scenarios

Run the annotation analysis demo:

```bash
python src/llm_auditor.py --demo 1
```

Run the training metrics analysis demo:

```bash
python src/llm_auditor.py --demo 2
```

The two scenarios demonstrate tool-assisted annotation analysis and training-metric analysis.

## Automated Testing

RAG retrieval tests are implemented in `tests/test_rag_retrieval.py`.

Run the tests:

```bash
python -m pytest tests/test_rag_retrieval.py -v
```

Latest test result:

```text
3 passed in 5.26s
```

The tests validate retrieval results for:
- Robotic arm bounding-box area.
- Training loss, validation Dice, and IoU.
- Dataset annotation category distribution.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-private-repository-url>
cd AugleAI_Assignment
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit the `.env` file or expose the API key publicly.

## Running the Project

### Validate COCO annotations

```bash
python src/validate_annotations.py
```

### Train the model

```bash
python src/train.py
```

### Evaluate the model

```bash
python src/evaluate.py
```

### Run RAG demo scenarios

```bash
python src/llm_auditor.py --demo 1
python src/llm_auditor.py --demo 2
```

### Run automated tests

```bash
python -m pytest tests/test_rag_retrieval.py -v
```

## Project Structure

```text
AugleAI_Assignment/
├── data/
│   ├── annotations/
│   │   └── instances.json
│   ├── filtered_images/
│   └── raw/
├── models/
├── outputs/
│   ├── checkpoints/
│   ├── logs/
│   └── visualizations/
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
├── tests/
│   └── test_rag_retrieval.py
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

## Reproducibility and Security

- Dependencies are pinned in `requirements.txt`.
- Training uses a deterministic split seed.
- The best model checkpoint is saved during training.
- `.env`, virtual environments, generated outputs, and large model weights are excluded from Git using `.gitignore`.
- The project should be submitted through a private GitHub repository.

## Conclusion

This project integrates automated data curation, custom deep-learning segmentation, experiment tracking, and an LLM-driven RAG auditor into one pipeline. It demonstrates the use of computer vision, PyTorch model training, structured annotation analysis, and tool-assisted LLM reasoning.