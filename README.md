# LLM Hallucination Prediction and Detection

A machine learning framework for predicting and detecting hallucinations in Retrieval-Augmented Generation (RAG) systems using retrieval characteristics and generated-answer features.

## Overview

Large language models can produce unsupported or incorrect answers even when provided with retrieved evidence. This project investigates whether lightweight machine learning classifiers can identify such failures before and after answer generation.

The experiment compares two Qwen instruction-tuned models, uses Gemma as an automated judge, and evaluates four classifiers using grouped cross-validation. It also assesses the reliability of the automated judge against human annotations from RAGTruth++.

## Research Objectives

- Predict hallucination risk before an LLM generates an answer.
- Determine whether post-generation features improve detection performance.
- Distinguish unsupported answers from grounded-but-incorrect answers.
- Compare supervised classifiers against simple similarity-based baselines.
- Evaluate agreement between automated and human hallucination annotations.

## Architecture

```mermaid
flowchart TD
    A[SQuAD 2.0 questions and contexts] --> B[MiniLM embeddings]
    B --> C[Top-3 cosine similarity retrieval]
    C --> D[Qwen answer generation]
    C --> E[Pre-generation features]
    D --> F[Post-generation features]
    D --> G[Gemma grounding and relevance judge]
    G --> H[Prediction labels]
    I[SQuAD reference answers] --> H
    E --> J[Machine learning classifiers]
    F --> J
    H --> J
    J --> K[Grouped cross-validation and evaluation]
    L[RAGTruth++ human annotations] --> M[External judge validation]
    G --> M
```

## Datasets

| Dataset | Purpose | Experimental sample |
|---|---|---|
| [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) | Retrieval corpus, questions and reference answers | 500 sampled training rows; 120 questions evaluated |
| [RAGTruth++](https://huggingface.co/datasets/blue-guardrails/ragtruth-plus-plus) | External validation of the Gemma judge against human annotations | 229 QA responses, including 160 human-labeled hallucinations |

The SQuAD sample is selected with random seed 42. Duplicate context passages are removed from the retrieval corpus. Both generation models answer the same 120 questions, producing 240 responses in total.

## Models

| Component | Model |
|---|---|
| Text embeddings | `all-MiniLM-L6-v2` |
| Answer generation | `Qwen/Qwen2.5-0.5B-Instruct` |
| Answer generation | `Qwen/Qwen2.5-1.5B-Instruct` |
| LLM-as-a-Judge | `google/gemma-3-4b-it` (4-bit NF4 quantization) |
| Primary classifier | Logistic Regression |
| Additional classifiers | Random Forest, XGBoost, PyTorch MLP |

## Methodology

### 1. Retrieval and Answer Generation

Context passages and questions are embedded using Sentence Transformers. The three most similar passages are retrieved for each question using cosine similarity. Qwen models are instructed to answer using only the supplied passages and return `INSUFFICIENT_EVIDENCE` when the evidence is inadequate. Generation is deterministic, with sampling disabled and a maximum of 128 new tokens.

### 2. Automated Labeling

Gemma independently evaluates two dimensions:

- **Grounding:** supported, unsupported, abstained or ambiguous.
- **Relevance:** answers, partial, not_answers or ambiguous.

The judge returns structured JSON containing both labels and a short explanation. Labels are checkpointed every ten rows. Reference-answer correctness is assessed using normalized token-level F1, taking the maximum score across available reference answers.

### 3. Prediction Targets

The following are operational definitions used in this notebook; the terminology may differ from other hallucination taxonomies.

| Target | Positive label | Negative label | Eligible responses |
|---|---|---|---:|
| Intrinsic (unsupported answers) | Judge labels answer unsupported | Judge labels answer supported | 237 |
| Extrinsic (grounded-but-incorrect answers) | Supported answer fails the relevance criterion or reference-answer F1 is below 0.5 | Supported, directly relevant answer with F1 at least 0.5 | 139 |

Abstained and ambiguous grounding labels are excluded from the intrinsic task. The extrinsic task includes only supported responses to questions with reference answers. It contains 92 positives; the intrinsic task contains 24 positives.

### 4. Feature Engineering

**Pre-generation features (9):** available before the answer is generated.

- Question length and context length
- Number of retrieved documents
- Maximum, average and minimum retrieval similarity
- Retrieval similarity gap
- Question word coverage in the retrieved context
- LLM size indicator

**Post-generation features (16 total):** all nine pre-generation features plus:

- Answer-to-context semantic similarity
- Answer-to-question semantic similarity
- Response length
- Uncertainty flag
- Refusal flag
- Extractive fraction (answer-token overlap with context)
- Extractive flag (fraction of at least 0.6)

Reference-answer F1 and judge annotations are used to construct targets, not as direct classifier input features.

### 5. Prediction and Evaluation

The notebook uses five-fold `GroupKFold` cross-validation grouped by source article, keeping responses associated with the same article within a fold. It generates out-of-fold predictions for each classifier and feature set. Logistic Regression is the prespecified primary model. The MLP uses a 32- and 16-unit hidden-layer architecture with ReLU activations and a sigmoid output.

Evaluation includes:

- Average precision (reported as AUPRC), the primary metric
- AUROC, the secondary metric
- 95% bootstrap confidence intervals using 1,000 resamples
- Paired pre/post AUPRC differences
- Precision, recall and F1 at a probability threshold of 0.5
- Confusion matrices and false-positive/false-negative analysis
- Cohen's kappa for judge agreement with human annotations

Untrained retrieval and answer-similarity scores serve as baselines.

## Experimental Results

The numbers below are from the notebook's saved outputs, not a new execution.

### Primary Model: Logistic Regression

| Prediction target | Features | AUPRC | AUROC | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Intrinsic | Pre | 0.495 | 0.803 | 0.258 | 0.708 | 0.378 |
| Intrinsic | Post | 0.606 | 0.917 | 0.477 | 0.875 | 0.618 |
| Extrinsic | Pre | 0.653 | 0.510 | 0.687 | 0.620 | 0.651 |
| Extrinsic | Post | 0.861 | 0.788 | 0.826 | 0.772 | 0.798 |

### AUPRC Comparison Across Classifiers

| Classifier | Intrinsic pre | Intrinsic post | Extrinsic pre | Extrinsic post |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.495 | 0.606 | 0.653 | 0.861 |
| Random Forest | 0.392 | 0.660 | 0.692 | 0.863 |
| XGBoost | 0.355 | 0.591 | 0.787 | 0.832 |
| MLP | 0.417 | 0.640 | 0.718 | 0.831 |

### Paired Improvement in AUPRC

| Target | Post minus pre (Logistic Regression) | 95% bootstrap CI |
|---|---:|---|
| Intrinsic | +0.111 | -0.052 to +0.286 |
| Extrinsic | +0.208 | +0.120 to +0.282 |

Post-generation features improved observed AUPRC for the primary classifier on both targets. The intrinsic improvement interval includes zero, whereas the extrinsic improvement interval does not. Random Forest achieved the highest observed post-generation AUPRC on both tasks. The extrinsic answer-question similarity baseline achieved 0.844 AUPRC, close to the supervised post-generation classifiers.

### External Judge Validation

| Human annotation | Gemma supported | Gemma unsupported |
|---|---:|---:|
| Clean | 66 | 2 |
| Hallucinated | 159 | 1 |

- Human-labeled responses: 229
- Scored responses: 228 (one abstention excluded)
- Cohen's kappa: **-0.014**

Gemma showed extremely weak agreement with human annotations and identified only one of the 160 human-labeled hallucinations among scored responses. Consequently, the classifier results should be interpreted as performance against experimental proxy labels, not as validated real-world hallucination detection accuracy.

## Getting Started

### Requirements

- Python 3 and Jupyter Notebook or Google Colab
- CUDA-capable GPU recommended, especially for the quantized Gemma judge
- Internet access for downloading models and datasets
- Hugging Face account with access to the Gemma model and an access token

Install dependencies:

```bash
pip install torch transformers sentence-transformers accelerate datasets scikit-learn xgboost bitsandbytes pandas numpy matplotlib tqdm huggingface-hub ipython jupyter
```

Package versions are not pinned in the original notebook. Use mutually compatible versions that support Gemma 3 and the selected quantization backend.

### Running the Notebook

1. Open `LLM_Hallucination_Predicition.ipynb` in Google Colab or Jupyter.
2. Enable a GPU runtime where available.
3. Accept the Gemma model access terms on Hugging Face, if required.
4. Add `HF_TOKEN` to Colab Secrets or set it as an environment variable. Never commit the token to GitHub.
5. Before running, address the `condition` column issue described below.
6. Execute the notebook sequentially: retrieval, generation, judging, feature engineering, modeling and evaluation.
7. Review the exported metrics and figures in `outputs/`.

For local execution, create a writable checkpoint directory and replace the hardcoded `/content/` paths. To launch Jupyter locally:

```bash
jupyter notebook LLM_Hallucination_Predicition.ipynb
```

### Checkpoints and Reproducibility

The notebook saves generated responses and judge checkpoints under `/content/`. Existing judge records are reused when the checkpointed judging function is rerun. The resume section restores these files; ensure earlier imports, model-independent setup and the RAGTruth++ dataframe are available when resuming.

**Known execution issue:** the current generation loop does not populate the `condition` column, although subsequent cells group and merge on it. For the single normal retrieval condition shown in the saved outputs, add the following immediately after `results_df = pd.DataFrame(results)` and before saving the generated responses:

```python
results_df["condition"] = "normal"
```

This is a suggested correction; the uploaded notebook itself has not been modified or rerun.

## Generated Outputs

```text
LLM_Hallucination_Predicition.ipynb
README.md
outputs/                         # Generated by notebook execution
├── evaluation.csv
├── paired_delta.csv
├── precision_recall_f1.csv
├── labeled_answers.csv
├── oof_predictions.csv
├── judge_validation_ragtruth.csv
├── judge_validation_scored.csv
├── judge_validation_summary.csv
├── confusion_matrix_intrinsic.png
├── confusion_matrix_extrinsic.png
└── report_figures/
    ├── label_distribution.png
    └── judge_validation.png
```

## Limitations and Future Work

- **Label reliability:** Replace or supplement Gemma proxy labels with human-reviewed annotations and stronger validated judges.
- **Dataset size:** Expand beyond 120 questions and two small generation models, and evaluate on independent corpora.
- **Correctness measurement:** Token overlap can penalize valid paraphrases and numerical equivalents; incorporate semantic correctness assessments.
- **Evaluation design:** Use a separate inner validation split for MLP checkpoint selection rather than selecting the best epoch on the outer evaluation fold.
- **Statistical uncertainty:** Consider article-level bootstrap resampling to account for correlated responses from the same article. Check similarity baseline score direction against the positive class definition.
- **Reproducibility:** Pin dependency and model revisions, fix the missing condition field, and validate a clean end-to-end run. The refusal-pattern code should also be extended to recognize the exact `INSUFFICIENT_EVIDENCE` sentinel consistently.
- **Deployment:** Validate thresholds, calibration, latency and generalization before using the classifiers as production safeguards.

## Technology Stack

Python · PyTorch · Hugging Face Transformers and Datasets · Sentence Transformers · scikit-learn · XGBoost · pandas · NumPy · Matplotlib · bitsandbytes

## Conclusion

This project demonstrates an experimental approach to estimating hallucination risk using lightweight supervised classifiers and RAG-specific signals. The recorded results indicate that generated-answer features can improve proxy-label classification, particularly for grounded-but-incorrect responses. However, the poor external agreement of the automated judge highlights the need for reliable ground truth before drawing conclusions about real-world detection performance.
