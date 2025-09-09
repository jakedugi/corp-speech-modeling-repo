# Corpus Temporal CV Module

This module provides temporal cross-validation and model training functionality for the corporate speech risk dataset. It ensures leak-proof evaluation with proper temporal ordering and case-level integrity.

## Overview

The module takes QuoteFeatures and Outcomes as input and produces:
- Model artifacts (trained models)
- Out-of-fold (OOF) predictions and metrics
- Comprehensive evaluation reports

## Key Features

### Leakage Prevention
- **Temporal Integrity**: Rolling-origin CV with strict time ordering
- **Case-wise Splitting**: No data leakage between cases
- **Do-Not-Train Policy**: Keep potentially leaky features for EDA but exclude from training
- **Identity Suppression**: Court-based mean centering to prevent overfitting to court-specific patterns

### Model Support
- **PyTorch MLP**: Frozen LegalBERT embeddings with shallow MLP
- **Logistic Regression**: L1/L2 regularized with feature selection
- **CORAL Ordinal Regression**: For ordinal outcomes
- **Extensible Registry**: Easy to add new model types

### Evaluation Metrics
- **MCC (Matthews Correlation Coefficient)**: Primary selection metric
- **AUC/PR-AUC**: Probabilistic metrics
- **ECE (Expected Calibration Error)**: Calibration quality
- **Brier Score**: Probabilistic accuracy
- **Raw vs Suppressed**: Compare performance with/without identity suppression

## CLI Usage

### Run Temporal CV Training
```bash
# Run MLP training
python -m corpus_temporal_cv.cli.cv run \
    --feats data/quote_feats.v1.jsonl \
    --outcomes data/outcomes.jsonl \
    --config configs/cv.temporal.yaml \
    --output runs/experiment_001 \
    --model mlp \
    --fold 4

# Run Logistic Regression
python -m corpus_temporal_cv.cli.cv run \
    --feats data/quote_feats.v1.jsonl \
    --outcomes data/outcomes.jsonl \
    --model lr_l2 \
    --output runs/lr_experiment
```

### Generate Reports
```bash
# Generate markdown report
python -m corpus_temporal_cv.cli.cv report \
    --run runs/experiment_001 \
    --output runs/experiment_001/report.md

# Generate JSON report
python -m corpus_temporal_cv.cli.cv report \
    --run runs/experiment_001 \
    --output runs/experiment_001/report.json \
    --format json
```

### Create CV Splits
```bash
# Create temporal CV splits from dataset
python -m corpus_temporal_cv.cli.cv splits \
    --input data/dataset.jsonl \
    --output data/cv_splits \
    --k-folds 5 \
    --target final_judgement_real \
    --case-id case_id \
    --oof-ratio 0.15 \
    --seed 42
```

## Module Structure

```
corpus_temporal_cv/
├── __init__.py                    # Main module exports
├── cli/
│   └── cv.py                      # CLI interface
├── splits.py                      # Temporal CV splitting logic (moved from stratified_kfold_case_split.py)
├── temporal_cv.py                 # Temporal dev split logic (moved from fully_interpretable)
├── metrics.py                     # Evaluation metrics
├── registry.py                    # Model registry
├── trainers/
│   ├── frozen_mlp_trainer.py      # PyTorch MLP (moved from train_frozen_legalbert_mlp_FINAL.py)
│   ├── optimized_features_trainer.py  # LR models (moved from train_validated_features_with_embeddings_OPTIMIZED_FINAL.py)
│   ├── final_lr_trainer.py        # Final LR (moved from train_final_lr_l2_E_and_infer_FINAL.py)
│   ├── train_coral_model.py       # CORAL (moved from coral_ordinal)
│   └── coral_train.py             # CORAL train (moved from coral_ordinal)
└── tests/
    ├── test_metrics.py            # Metrics tests
    ├── test_registry.py           # Registry tests
    ├── test_temporal_cv.py        # Temporal CV tests
    └── __init__.py
```

## Model Registry

The module uses a registry system to manage different model types:

```python
from corpus_temporal_cv.registry import registry

# List available models
models = registry.list_models()
print(models)
# {'mlp': 'PyTorch MLP with frozen LegalBERT embeddings', ...}

# Get model configuration
config = registry.get_default_config('mlp')
print(config)
# {'hidden': 256, 'dropout': 0.2, 'lr': 0.001, ...}

# Check feature support
supports_scalars = registry.supports_feature('mlp', 'scalars')
print(supports_scalars)  # True
```

## Selection Criteria

Models are selected based on validation performance with these criteria:

1. **ΔMCC ≤ 0.02**: Raw vs suppressed MCC difference (leakage check)
2. **ECE ≤ 0.08**: Expected calibration error (calibration quality)
3. **MCC Maximization**: Primary selection metric on suppressed validation

## Data Flow

1. **Input**: QuoteFeatures JSONL + Outcomes JSONL
2. **Temporal Splitting**: Rolling-origin CV with case integrity
3. **Identity Suppression**: Court-based mean centering (train-only)
4. **Model Training**: Multiple model types with hyperparameter tuning
5. **Evaluation**: Raw vs suppressed metrics on validation
6. **Selection**: Best model by MCC with safety checks
7. **Output**: Trained model + OOF predictions + comprehensive report

## Safety Checks

The module includes several safety mechanisms:

- **Temporal Leakage**: Ensures no future information in training
- **Case Leakage**: Prevents quote-level leakage between cases
- **Identity Leakage**: Court-based suppression prevents overfitting
- **Feature Leakage**: DNT policy for potentially leaky metadata
- **Text Deduplication**: Removes duplicate text across splits

## Testing

Run tests with:
```bash
python -m pytest src/corp_speech_risk_dataset/corpus_temporal_cv/tests/
```

Tests include:
- **Metrics Tests**: Comprehensive evaluation metrics
- **Registry Tests**: Model configuration and validation
- **Temporal CV Tests**: Dev split logic and safety checks
- **Leakage Tests**: Sentinel tests for data leakage
- **Performance Tests**: Sub-60-second tiny runs for CI

## Integration

The module integrates with:
- **corpus-types**: Uses Quote/QuoteFeatures/Outcome schemas
- **corpus-features**: Consumes validated QuoteFeatures
- **corpus-extractors**: Uses Outcomes from quote extraction

This ensures a clean separation of concerns while maintaining data contract compliance.
