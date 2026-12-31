# DistilBERT – BBC News Classification Evaluation

## 1. Project Overview

This project implements a multi-class news classification system using DistilBERT, a lightweight Transformer-based language model.

The objective is to classify BBC News articles into five categories:

- Business
- Entertainment
- Politics
- Sport
- Tech

The Transformer model is compared against two previously implemented approaches:

- TF-IDF with Linear Support Vector Classification (LinearSVC)
- Bidirectional LSTM (BiLSTM)

The evaluation focuses on classification performance, generalization, prediction errors, confidence scores, calibration, and inference performance.

## 2. Dataset

**Dataset:** BBC News

| Dataset split | Number of records |
|---|---:|
| Training | 1,557 |
| Validation | 334 |
| Test | 334 |
| **Total** | **2,225** |

The dataset was split using stratified sampling with `random_state=42`.

Stratification preserves the approximate class distribution across training, validation, and test datasets.

The test dataset was kept separate from model training and validation.

### Classification labels

| Label | Class ID |
|---|---:|
| Business | 0 |
| Entertainment | 1 |
| Politics | 2 |
| Sport | 3 |
| Tech | 4 |

## 3. Model Architecture

**Model:** DistilBERT

**Pretrained checkpoint:** `distilbert-base-uncased`

**Task:** Sequence classification

**Number of output classes:** 5

DistilBERT provides contextual text representations using a Transformer architecture. A classification head maps these representations to the five BBC News categories.

### Tokenization configuration

| Parameter | Value |
|---|---|
| Tokenizer | DistilBERT tokenizer |
| Maximum sequence length | 256 |
| Padding | max_length |
| Truncation | Enabled |
| Attention mask | Enabled |

### Training configuration

| Parameter | Value |
|---|---|
| Batch size | 24 |
| Learning rate | 0.00002 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Maximum epochs | 3 |
| Early stopping patience | 2 |
| Gradient clipping | 1.0 |
| Random state | 42 |
| Training device | Apple Silicon MPS |

The best checkpoint was selected using validation macro F1.

### Training history

| Epoch | Training loss | Training accuracy | Validation loss | Validation accuracy | Validation macro F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.8577 | 81.76% | 0.2088 | 97.90% | 97.92% |
| 2 | 0.1097 | 98.39% | 0.0937 | 98.20% | 98.14% |
| 3 | 0.0450 | 99.04% | 0.0833 | 98.50% | 98.41% |

The best validation macro F1 was achieved at epoch 3.

## 4. Test Set Evaluation

The selected DistilBERT checkpoint was evaluated on the held-out test dataset containing 334 records.

### Overall performance

| Metric | Score |
|---|---:|
| Test loss | 0.0696 |
| Accuracy | 98.20% |
| Macro precision | 98.32% |
| Macro recall | 98.08% |
| Macro F1-score | 98.19% |
| Weighted F1-score | 98.21% |

The model correctly classified 328 out of 334 test samples.

### Class-wise performance

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Business | 0.96 | 0.99 | 0.97 | 77 |
| Entertainment | 1.00 | 0.98 | 0.99 | 58 |
| Politics | 1.00 | 0.97 | 0.98 | 62 |
| Sport | 0.99 | 1.00 | 0.99 | 77 |
| Tech | 0.97 | 0.97 | 0.97 | 60 |

The model performed consistently across all five categories.

Sport achieved perfect recall, while Entertainment and Politics achieved perfect precision in this test evaluation.

## 5. Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Business | Entertainment | Politics | Sport | Tech |
|---|---:|---:|---:|---:|---:|
| Business | 76 | 0 | 0 | 0 | 1 |
| Entertainment | 0 | 57 | 0 | 0 | 1 |
| Politics | 1 | 0 | 60 | 1 | 0 |
| Sport | 0 | 0 | 0 | 77 | 0 |
| Tech | 2 | 0 | 0 | 0 | 58 |

### Observations

- Sport articles were classified correctly in all 77 cases.
- Two Tech articles were predicted as Business.
- One Business article was predicted as Tech.
- One Entertainment article was predicted as Tech.
- One Politics article was predicted as Business.
- One Politics article was predicted as Sport.

Most classification errors occurred between categories with potentially overlapping subject matter.

## 6. Misclassification Analysis

The test evaluation produced:

| Result | Count |
|---|---:|
| Total predictions | 334 |
| Correct predictions | 328 |
| Incorrect predictions | 6 |

### Identified misclassifications

| Actual category | Predicted category | Confidence | Article topic |
|---|---|---:|---|
| Business | Tech | 98.35% | Card fraudsters targeting web |
| Tech | Business | 97.22% | China ripe for media explosion |
| Entertainment | Tech | 96.31% | Glastonbury fans to get ID cards |
| Politics | Sport | 85.37% | Jamieson issues warning to bigots |
| Tech | Business | 58.40% | Who do you think you are |
| Politics | Business | 51.27% | Minimum wage increased to £5.05 |

### Observations

Some classification errors involve articles discussing topics that could reasonably overlap across multiple categories.

Examples include:

- Digital payments and online fraud involving Business and Tech.
- Digital media developments involving Tech and Business.
- Electronic identification technology involving Entertainment and Tech.
- Policy discussions involving Politics and Business.

These are plausible explanations based on the article topics, rather than proof of which features caused individual predictions.

### Confidence analysis

| Prediction group | Average confidence |
|---|---:|
| Correct predictions | 98.41% |
| Incorrect predictions | 81.15% |

The model was generally more confident in correct predictions.

However, some incorrect predictions also received high confidence.

This demonstrates why confidence scores should not be treated as guarantees of prediction correctness.

## 7. Comparison Against Other Models

The following results compare the three implemented approaches on the same 1,557-training / 334-test split.

| Model | Accuracy | Macro F1 | Weighted F1 | Rank |
|---|---:|---:|---:|---:|
| DistilBERT | 98.20% | 98.19% | 98.21% | 1 |
| LinearSVC (TF-IDF) | 96.71% | 96.58% | 96.71% | 2 |
| BiLSTM | 80.84% | 80.66% | 80.95% | 3 |

### DistilBERT improvement

Compared with LinearSVC:

- Accuracy improvement: 1.49 percentage points.
- Macro F1 improvement: 1.61 percentage points.

Compared with BiLSTM:

- Accuracy improvement: 17.36 percentage points.
- Macro F1 improvement: 17.53 percentage points.

### Interpretation

DistilBERT achieved the best classification performance among the three evaluated models.

LinearSVC remains a competitive lightweight baseline. DistilBERT provides better classification performance at the cost of a larger model and greater computational requirements.

The comparison uses previously recorded baseline results. The comparison should be interpreted with the assumption that the same data split and evaluation protocol were used for all models.

## 8. Confidence Calibration

Temperature scaling was used to examine whether the model's predicted probabilities could be better calibrated.

The optimal temperature was estimated using the validation dataset.

| Parameter | Result |
|---|---:|
| Validation samples | 334 |
| Number of confidence bins | 10 |
| Optimal temperature | 0.9979 |

### Calibration results

| Metric | Before calibration | After calibration |
|---|---:|---:|
| Accuracy | 98.50% | 98.50% |
| Average confidence | 98.59% | 98.60% |
| Expected Calibration Error | 0.005596 | 0.005729 |
| Negative Log-Likelihood | 0.0833 | 0.0832 |

The temperature value is very close to 1.0, indicating that the original confidence scores were already well calibrated on the validation dataset.

Temperature scaling did not meaningfully improve calibration.

Therefore, the original model is retained without applying the calibrated temperature.

### Reliability bin analysis

| Confidence range | Samples | Average confidence | Actual accuracy |
|---|---:|---:|---:|
| 0.5–0.6 | 1 | 57.49% | 100% |
| 0.8–0.9 | 3 | 87.69% | 100% |
| 0.9–1.0 | 330 | 98.81% | 98.48% |

Most predictions fall in the 0.9–1.0 confidence range.

Only three of the ten configured bins contain predictions. Accuracy estimates in bins with very few samples are statistically unstable and should be interpreted cautiously.

The calibration metrics were calculated on the same validation set used to estimate the temperature. They should not be treated as an independent estimate of calibration performance on unseen data.

## 9. Generated Evaluation Artifacts

The following files are generated under `artifacts/transformer/`.

| File | Description |
|---|---|
| `distilbert_bbc_best/` | Best fine-tuned DistilBERT checkpoint and tokenizer |
| `training_history.json` | Training and validation metrics |
| `test_evaluation.json` | Test evaluation metrics and classification report |
| `confusion_matrix.csv` | Test-set confusion matrix |
| `test_predictions.csv` | Individual test predictions |
| `misclassified_predictions.csv` | Incorrect predictions |
| `model_comparison.csv` | Model performance comparison |
| `model_improvements.csv` | Performance improvements |
| `model_comparison.json` | Structured comparison results |
| `calibration_results.json` | Temperature scaling results |
| `reliability_diagram.png` | Reliability diagram |
| `reliability_bins.csv` | Confidence-bin statistics |
| `reliability_metrics.json` | Reliability metrics |
| `inference_benchmark_cpu.json` | CPU inference benchmark |
| `inference_benchmark_mps.json` | MPS inference benchmark |
| `inference_device_comparison.json` | Structured CPU vs MPS comparison |
| `inference_device_comparison.csv` | Tabular CPU vs MPS comparison |

## 10. Inference Performance Benchmark

### Benchmark environment

The fine-tuned DistilBERT model was benchmarked on an Apple Silicon MacBook Air M4 using two execution devices:

- **MPS:** Apple Metal Performance Shaders.
- **CPU:** Standard CPU execution.

Both benchmarks used the same fine-tuned DistilBERT checkpoint and tokenizer.

Benchmark configuration:

- Warm-up performed before measurements.
- 30 measurement runs per benchmark.
- Single-text and batch inference evaluated separately.
- Batch sizes: 1, 8, 16, and 24.
- Median and P95 latency recorded.
- Throughput measured in articles per second.

### CPU vs MPS performance

| Metric | CPU Median | MPS Median | MPS Speedup |
|---|---:|---:|---:|
| Single prediction | 27.17 ms | 15.10 ms | 1.80x |
| Batch 1 | 27.12 ms | 14.72 ms | 1.84x |
| Batch 8 | 172.79 ms | 91.67 ms | 1.88x |
| Batch 16 | 338.72 ms | 180.14 ms | 1.88x |
| Batch 24 | 501.91 ms | 269.77 ms | 1.86x |

### Batch inference throughput

| Batch Size | CPU (articles/sec) | MPS (articles/sec) |
|---:|---:|---:|
| 1 | 36.87 | 67.95 |
| 8 | 46.30 | 87.27 |
| 16 | 47.24 | 88.82 |
| 24 | 47.82 | 88.96 |

### Model loading performance

| Device | Model Loading Time |
|---|---:|
| CPU | 1.06 seconds |
| MPS | 1.49 seconds |

CPU loaded the model faster, while MPS delivered substantially better inference performance.

### Performance observations

1. MPS achieved approximately 1.8–1.9x faster inference than CPU across the tested batch sizes.
2. Single-text inference achieved a median latency of approximately 15.10 ms on MPS.
3. Batch size 24 achieved the highest measured MPS throughput at approximately 88.96 articles per second.
4. Throughput improvements became smaller beyond batch size 8, indicating diminishing returns from increasing batch size.
5. Model loading was faster on CPU, but this is a one-time startup cost when the model is loaded once and reused.

### Deployment considerations

- MPS is the preferred inference device in the tested Apple Silicon development environment.
- CPU remains a fallback when MPS is unavailable.
- The model should be loaded once during application startup rather than reloaded for every prediction.
- Batch inference can improve throughput for workloads involving multiple documents.
- These measurements represent local model inference performance, not end-to-end API latency under production traffic.

### Benchmark artifacts

- `artifacts/transformer/inference_benchmark_cpu.json`
- `artifacts/transformer/inference_benchmark_mps.json`
- `artifacts/transformer/inference_device_comparison.json`
- `artifacts/transformer/inference_device_comparison.csv`

The benchmark results demonstrate that the fine-tuned DistilBERT model supports efficient local inference, with Apple MPS providing a significant performance advantage over CPU execution in the tested environment.

## 11. Limitations and Future Improvements

Although DistilBERT achieved strong results, several limitations should be considered.

1. **Dataset size:** The dataset contains 2,225 records, which is relatively small for training and evaluating deep learning models.

2. **Dataset coverage:** The model was evaluated on BBC News categories and may not generalize equally well to news from other publishers, domains, or writing styles.

3. **Class overlap:** Some articles discuss multiple related topics, which can make a single-label classification task difficult.

4. **Confidence reliability:** A high confidence score does not guarantee a correct prediction. Some incorrect predictions had confidence above 95%.

5. **Calibration sample size:** The validation dataset contains 334 samples, and most predictions fall into one confidence bin. Larger and more diverse datasets would provide a more informative calibration assessment.

6. **Computational cost:** DistilBERT requires more memory and computation than the TF-IDF and LinearSVC approach.

7. **Hardware dependency:** The measured MPS performance is specific to the tested Apple Silicon environment. Inference performance may differ on other hardware and deployment platforms.

Potential future improvements include:

- Evaluation on an external news dataset.
- Testing on longer articles and different publishers.
- Further analysis of high-confidence incorrect predictions.
- Model inference optimization.
- Monitoring prediction confidence and classification errors after deployment.
- Benchmarking under concurrent requests and realistic API workloads.

## 12. Final Conclusion

DistilBERT achieved 98.20% accuracy and 98.19% macro F1-score on the held-out BBC News test dataset.

It outperformed both LinearSVC and BiLSTM in the recorded model comparison.

The model demonstrated strong performance across all five news categories, with only six incorrect predictions out of 334 test samples.

The calibration analysis also showed that the model's confidence scores were already well calibrated on the validation dataset, and temperature scaling provided no meaningful improvement.

Inference benchmarking demonstrated that Apple MPS delivered approximately 1.8–1.9x faster inference than CPU execution on the tested MacBook Air M4.

Based on the current experiments, DistilBERT is the selected model for the BBC News classification project, while LinearSVC remains a useful lightweight baseline.