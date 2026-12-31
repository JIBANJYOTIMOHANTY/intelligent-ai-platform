# Document Intelligence

An AI-powered document classification service built with Python, PyTorch, Transformers, Scikit-learn, and FastAPI.

The project explores traditional machine learning, deep learning, and transformer-based NLP approaches for classifying news articles into predefined categories. It includes data preprocessing, model training, evaluation, inference benchmarking, model comparison, and REST API development.

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Model Performance](#model-performance)
4. [Dataset](#dataset)
5. [Project Architecture](#project-architecture)
6. [Technology Stack](#technology-stack)
7. [Installation and Setup](#installation-and-setup)
8. [Training Models](#training-models)
9. [Model Evaluation](#model-evaluation)
10. [Inference Benchmarking](#inference-benchmarking)
11. [Running the API](#running-the-api)
12. [API Endpoints](#api-endpoints)
13. [API Examples](#api-examples)
14. [Configuration](#configuration)
15. [Testing](#testing)
16. [Git LFS](#git-lfs)
17. [Current Project Status](#current-project-status)
18. [Future Improvements](#future-improvements)

---

## Overview

Document Intelligence is a machine learning and NLP project designed to classify text documents automatically.

The current implementation uses the BBC News dataset and supports five news categories:

- Business
- Entertainment
- Politics
- Sport
- Technology

The project implements and compares three different approaches:

1. Traditional Machine Learning — TF-IDF with Linear Support Vector Classification.
2. Deep Learning — Bidirectional LSTM (BiLSTM).
3. Transformer-based NLP — Fine-tuned DistilBERT.

The best-performing model is the fine-tuned DistilBERT transformer.

The project also provides a FastAPI application for document classification through REST endpoints.

## Features

### Machine Learning

- Text cleaning and preprocessing.
- TF-IDF feature extraction.
- Traditional machine learning classification.
- Model training and persistence.
- Hyperparameter tuning.
- Model evaluation and comparison.

### Deep Learning

- PyTorch-based BiLSTM classifier.
- Tokenization and vocabulary construction.
- Sequence padding and truncation.
- Training and validation pipelines.
- Model checkpointing.
- Confusion matrix evaluation.

### Transformer NLP

- DistilBERT fine-tuning.
- Hugging Face Transformers integration.
- Custom tokenizer and dataset handling.
- PyTorch DataLoader integration.
- Model evaluation and prediction.
- Confidence scores and class probabilities.
- Temperature calibration.
- Misclassification analysis.

### Model Evaluation

- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Weighted F1-score.
- Confusion matrices.
- Classification reports.
- Reliability analysis.
- Inference latency and throughput benchmarking.

### API Development

- FastAPI REST API.
- Traditional ML prediction endpoints.
- Transformer prediction endpoints.
- Batch document prediction.
- Model information endpoints.
- Request validation.
- Request ID tracking and logging.
- Centralized exception handling.
- Request size limits.
- CORS configuration.
- Swagger and ReDoc documentation.

---

## Model Performance

The models were evaluated using the same stratified train, validation, and test split for the final comparison.

### Dataset split

| Dataset | Samples |
|---|---:|
| Training | 1,557 |
| Validation | 334 |
| Testing | 334 |
| Total | 2,225 |

### Model comparison

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + LinearSVC | 96.71% | 96.58% |
| BiLSTM | 80.84% | 80.66% |
| Fine-tuned DistilBERT | **98.20%** | **98.19%** |

DistilBERT achieved the best classification performance among the evaluated models.

### DistilBERT evaluation results

| Metric | Result |
|---|---:|
| Accuracy | 98.20% |
| Macro Precision | 98.32% |
| Macro Recall | 98.08% |
| Macro F1-score | 98.19% |
| Weighted F1-score | 98.21% |
| Test Loss | 0.0696 |
| Correct Predictions | 328 / 334 |

### Model selection

- **DistilBERT:** Best classification performance and primary transformer model.
- **LinearSVC:** Lightweight alternative with strong classification performance.
- **BiLSTM:** Deep learning baseline for comparing recurrent neural networks with transformer architectures.

These results are based on the BBC News classification dataset and should not be interpreted as performance guarantees on arbitrary real-world documents.

---

## Dataset

The project uses the BBC News dataset.

### Dataset details

- Total records: 2,225.
- Number of categories: 5.
- Input: News article text.
- Target: News category.

### Dataset categories

| Category | Description |
|---|---|
| business | Business and financial news |
| entertainment | Entertainment and media |
| politics | Political news |
| sport | Sports news |
| tech | Technology news |

### Dataset location

```text
data/
├── raw/
│   └── bbc-text.csv
└── processed/
    └── bbc_cleaned.csv
```

The processed dataset is generated from the raw dataset after cleaning and duplicate handling.

The final evaluation uses a stratified split to preserve category distribution across training, validation, and testing datasets.

---

## Project Architecture

```text
document-intelligence/
│
├── artifacts/
│   ├── bilstm/
│   ├── model_comparison/
│   ├── model_comparison_equal_data/
│   ├── traditional_ml/
│   └── transformer/
│       └── distilbert_bbc_best/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_dataset_inspection.ipynb
│
├── reports/
│   └── transformer_evaluation.md
│
├── scripts/
│   ├── analyze_transformer_errors.py
│   ├── benchmark_transformer_inference.py
│   ├── calibrate_transformer.py
│   ├── compare_inference_devices.py
│   ├── compare_models.py
│   ├── evaluate_final_model.py
│   ├── evaluate_transformer.py
│   ├── inspect_transformer_data.py
│   ├── inspect_transformer_model.py
│   ├── plot_reliability_diagram.py
│   ├── predict_document.py
│   ├── run_traditional_ml.py
│   ├── train_transformer.py
│   ├── tune_svm_c.py
│   ├── tune_tfidf.py
│   └── tune_tfidf_features.py
│
├── src/
│   ├── api/
│   │   ├── core/
│   │   ├── middleware/
│   │   ├── routes/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── main.py
│   │
│   ├── data/
│   │   ├── data_module.py
│   │   ├── dataset_builder.py
│   │   ├── dataset_loader.py
│   │   ├── label_encoder.py
│   │   └── torch_dataset.py
│   │
│   ├── models/
│   │   └── bilstm_classifier.py
│   │
│   ├── preprocessing/
│   │   ├── pipeline.py
│   │   ├── sequence_builder.py
│   │   ├── text_cleaner.py
│   │   ├── tokenizer.py
│   │   └── vocabulary.py
│   │
│   ├── traditional_ml/
│   │   ├── model_evaluator.py
│   │   ├── model_persistance.py
│   │   ├── model_trainer.py
│   │   └── tfidf_vectorizer.py
│   │
│   └── transformer_nlp/
│       ├── data_loader.py
│       ├── dataset.py
│       ├── labels.py
│       ├── model.py
│       ├── predictor.py
│       ├── tokenizer.py
│       └── trainer.py
│
├── tests/
│   ├── api/
│   ├── models/
│   ├── transformer_nlp/
│   └── unit/
│       ├── api/
│       ├── data/
│       ├── preprocessing/
│       └── traditional_ml/
│
├── compare_models.py
├── compare_models_equal_data.py
├── evaluate_blistm.py
├── inspect_traditional_model.py
├── train_bilstm.py
└── pyproject.toml
```

**Note:** The architecture above represents the main source files and directories. Generated artifacts, cache directories, and individual test files may not all be listed.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| NLP | Hugging Face Transformers |
| Transformer Model | DistilBERT |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| API Framework | FastAPI |
| API Server | Uvicorn |
| Validation | Pydantic |
| Configuration | Pydantic Settings |
| Testing | Pytest |
| Model Persistence | Joblib, PyTorch, Safetensors |
| Version Control | Git, Git LFS |

---

## Installation and Setup

### Prerequisites

- Python 3.12 recommended.
- Conda or Python virtual environment.
- Git.
- Git LFS.
- Apple Silicon or CUDA-compatible GPU recommended for accelerated model training. CPU execution is also supported.

### 1. Clone the repository

```bash
git clone <repository-url>
cd intelligent-ai-platform
```

### 2. Create and activate the Conda environment

```bash
conda create -n ai-base python=3.12 -y
conda activate ai-base
```

### 3. Install dependencies

The project currently uses a shared dependency file for AI services.

```bash
pip install -r ai-services/requirements.txt
```

### 4. Configure Git LFS

The fine-tuned DistilBERT model weights are tracked using Git LFS.

```bash
git lfs install
git lfs pull
```

### 5. Navigate to Document Intelligence

```bash
cd ai-services/document-intelligence
```

### 6. Verify the installation

```bash
python --version
python -c "import torch; print(torch.__version__)"
python -c "import transformers; print(transformers.__version__)"
```

### 7. Run the test suite

```bash
pytest
```

**Dependency note:** The shared `ai-services/requirements.txt` currently contains a mixture of pinned and unpinned package versions. Exact environment reproducibility will require a future pinned dependency specification or Conda environment file.

---

## Training Models

Run commands from:

```text
ai-services/document-intelligence/
```

Activate the `ai-base` environment before executing the scripts.

### 1. Traditional Machine Learning

Train and evaluate the traditional machine learning models:

```bash
PYTHONPATH=src python scripts/run_traditional_ml.py
```

The implementation uses:

- Text preprocessing.
- TF-IDF feature extraction.
- Linear Support Vector Classification.
- Model evaluation.
- Model persistence.

The trained model is stored under:

```text
artifacts/traditional_ml/
```

### 2. BiLSTM Deep Learning Model

Train the BiLSTM baseline:

```bash
python train_bilstm.py
```

Evaluate the trained BiLSTM model:

```bash
python evaluate_blistm.py
```

The model and evaluation artifacts are stored under:

```text
artifacts/bilstm/
```

### 3. Transformer Model — DistilBERT

Train the transformer model:

```bash
PYTHONPATH=src python scripts/train_transformer.py
```

The training pipeline includes:

- Loading the BBC dataset.
- Tokenization using DistilBERT tokenizer.
- Dataset preparation.
- DataLoader creation.
- Model fine-tuning.
- Validation.
- Early stopping and best checkpoint selection.

The fine-tuned model is stored under:

```text
artifacts/transformer/distilbert_bbc_best/
```

---

## Model Evaluation

### Evaluate the final traditional ML model

```bash
PYTHONPATH=src python scripts/evaluate_final_model.py
```

### Evaluate DistilBERT

```bash
PYTHONPATH=src python scripts/evaluate_transformer.py
```

### Compare models

```bash
PYTHONPATH=src python scripts/compare_models.py
```

For the equal-data comparison:

```bash
python compare_models_equal_data.py
```

### Analyze transformer misclassifications

```bash
PYTHONPATH=src python scripts/analyze_transformer_errors.py
```

### Inspect transformer dataset

```bash
PYTHONPATH=src python scripts/inspect_transformer_data.py
```

### Inspect transformer model

```bash
PYTHONPATH=src python scripts/inspect_transformer_model.py
```

### Evaluate calibration

```bash
PYTHONPATH=src python scripts/calibrate_transformer.py
```

### Generate reliability diagram

```bash
PYTHONPATH=src python scripts/plot_reliability_diagram.py
```

Detailed transformer evaluation results are documented in:

```text
reports/transformer_evaluation.md
```

---

## Inference Benchmarking

The project includes inference benchmarking to compare CPU and Apple Silicon MPS execution.

### Benchmark transformer inference

```bash
PYTHONPATH=src python scripts/benchmark_transformer_inference.py
```

### Compare CPU and MPS

```bash
PYTHONPATH=src python scripts/compare_inference_devices.py
```

### Benchmark results

The recorded benchmark on an Apple MacBook Air M4 showed:

| Benchmark | CPU | MPS |
|---|---:|---:|
| Single prediction median latency | 27.17 ms | 15.10 ms |
| Batch throughput (24 articles) | 47.82 articles/sec | 88.96 articles/sec |

MPS provided approximately 1.8x faster median single-prediction latency in this benchmark.

These are local model inference measurements, not end-to-end production API throughput measurements. Actual performance depends on hardware, batch size, model loading, and request conditions.

---

## Running the API

The project provides a FastAPI application with both traditional ML and transformer-based prediction services.

### 1. Navigate to the project directory

```bash
cd ai-services/document-intelligence
```

### 2. Activate the environment

```bash
conda activate ai-base
```

### 3. Start the API server

```bash
uvicorn api.main:app --app-dir src --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### API documentation

| Documentation | URL |
|---|---|
| Swagger UI | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| OpenAPI JSON | http://127.0.0.1:8000/openapi.json |

The application loads both prediction services during startup. Ensure the required model artifacts are available before starting the server.

---

## API Endpoints

### General endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Application health |
| GET | `/ready` | Traditional ML readiness |
| GET | `/ready/transformer` | Transformer readiness |

### Traditional ML endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/predict` | Predict a document category |
| POST | `/api/v1/predict/batch` | Predict categories for multiple documents |
| GET | `/api/v1/model/info` | Retrieve traditional model information |
| POST | `/api/v1/predict/details` | Retrieve prediction with decision scores |

### Transformer endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/transformer/predict` | Predict using DistilBERT |
| POST | `/api/v1/transformer/predict/batch` | Batch prediction using DistilBERT |
| GET | `/api/v1/transformer/model/info` | Retrieve transformer model information |

### Request limits

- Maximum request body size: 2 MB.
- Maximum batch size: 20 documents.
- Maximum text length per document: 50,000 characters.
- Empty or whitespace-only documents are rejected.

---

## API Examples

### 1. Traditional ML prediction

**Request**

```http
POST /api/v1/predict
Content-Type: application/json
```

```json
{
  "text": "The company announced a significant increase in its quarterly revenue."
}
```

**Example response**

```json
{
  "predicted_category": "business"
}
```

### 2. Transformer prediction

**Request**

```http
POST /api/v1/transformer/predict
Content-Type: application/json
```

```json
{
  "text": "The football team secured an important victory in the championship."
}
```

**Example response**

```json
{
  "predicted_category": "sport",
  "confidence": 0.98,
  "probabilities": {
    "business": 0.005,
    "entertainment": 0.005,
    "politics": 0.002,
    "sport": 0.98,
    "tech": 0.008
  }
}
```

The numerical values above are illustrative. Actual results depend on the input text and model output.

### 3. Batch prediction

**Request**

```http
POST /api/v1/transformer/predict/batch
Content-Type: application/json
```

```json
{
  "texts": [
    "The company announced its annual financial results.",
    "The team won the international football tournament.",
    "The government introduced a new economic policy."
  ]
}
```

### 4. Retrieve transformer model information

```http
GET /api/v1/transformer/model/info
```

The response provides model information such as:

- Model name.
- Model type.
- Execution device.
- Maximum sequence length.
- Maximum batch size.
- Supported categories.
- Model loading status.

### 5. Retrieve traditional model information

```http
GET /api/v1/model/info
```

### 6. Health check

```http
GET /health
```

### 7. Readiness check

```http
GET /ready
```

```http
GET /ready/transformer
```

---

## Configuration

Application configuration is managed through Pydantic Settings.

The API supports configuration through environment variables and an optional `.env` file.

Relevant configuration includes:

- Application name.
- CORS allowed origins.
- Model artifact paths.
- Application settings.

The default CORS configuration supports the Angular development origin:

```text
http://localhost:4200
```

Check:

```text
src/api/core/config.py
```

for the actual configuration fields and defaults before overriding them.

Do not commit secrets or environment-specific credentials to version control.

---

## Testing

The project uses Pytest for unit tests and API tests.

### Run all tests

```bash
pytest
```

### Run API tests

```bash
pytest tests/api -v
```

### Run transformer tests

```bash
pytest tests/transformer_nlp -v
```

### Run unit tests

```bash
pytest tests/unit -v
```

### Run model tests

```bash
pytest tests/models -v
```

### Run a specific test

```bash
pytest tests/api/test_prediction_api.py -v
```

The test suite covers:

- Text preprocessing.
- Tokenization.
- Dataset preparation.
- Label encoding.
- Model training components.
- Transformer tokenizer and dataset.
- Prediction services.
- API schemas.
- API endpoints.
- Exception handling.
- Request size validation.
- CORS and request logging.
- OpenAPI documentation.

The project has reached 322 passing tests in the current development state. Re-run the test suite after changes to verify the latest result.

---

## Git LFS

The fine-tuned DistilBERT model weights are large and are tracked using Git Large File Storage.

The repository contains:

```text
.gitattributes
```

with the following tracking rule:

```gitattributes
artifacts/transformer/distilbert_bbc_best/model.safetensors filter=lfs diff=lfs merge=lfs -text
```

Install Git LFS:

```bash
git lfs install
```

Pull model files:

```bash
git lfs pull
```

Verify tracked files:

```bash
git lfs ls-files
```

---

## Current Project Status

| Component | Status |
|---|---|
| Dataset inspection and preprocessing | Completed |
| Traditional ML pipeline | Completed |
| BiLSTM implementation | Completed |
| DistilBERT fine-tuning | Completed |
| Transformer evaluation | Completed |
| Model comparison | Completed |
| Calibration analysis | Completed |
| Inference benchmarking | Completed |
| Error analysis | Completed |
| FastAPI application | Implemented |
| API validation and exception handling | Implemented |
| API test suite | Implemented |
| Detailed evaluation report | Completed |
| Angular frontend integration | Planned |
| Spring Boot backend integration | Planned |
| Docker deployment | Planned |

---

## Future Improvements

Potential future development areas include:

- Angular frontend for document submission and prediction visualization.
- Spring Boot backend integration.
- Docker-based application packaging.
- CI/CD pipeline.
- Model versioning and experiment tracking.
- Production monitoring and observability.
- Authentication and authorization.
- Database integration for prediction history.
- Additional document formats and classification datasets.
- LLM-based document understanding.
- Retrieval-Augmented Generation (RAG).
- Agentic AI workflows.

These are future roadmap items and are not part of the current implemented functionality.

---

## Documentation

Detailed transformer evaluation and experiment results:

```text
reports/transformer_evaluation.md
```

Main platform documentation:

```text
../../README.MD
```

---

## License

Add the appropriate license information before distributing this project publicly.

---

**Document Intelligence** — An end-to-end exploration of traditional machine learning, deep learning, transformer-based NLP, model evaluation, and API development for intelligent document classification.