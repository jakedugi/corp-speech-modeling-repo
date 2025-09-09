# Corpus Aggregator Module

This module provides case-level aggregation from quote-level features and outcomes. It takes QuoteFeatures and Outcomes as input and produces CaseVector JSONL files with aggregated statistics and predictions.

## Overview

The module transforms granular quote-level data into case-level insights by:

1. **Feature Aggregation**: Computing statistical summaries (mean, quantiles, density)
2. **Position Analysis**: Incorporating positional information within cases
3. **Threshold-based Processing**: Applying different cutoff strategies
4. **Model Training**: Training case-level prediction models
5. **Evaluation**: Comprehensive assessment of case-level predictions

## Key Features

### Aggregation Strategies

**Statistical Aggregation:**
- Mean probabilities and confidence scores
- Quantiles (25th, 50th, 75th, 90th percentiles)
- Standard deviations and ranges
- Density statistics (proportions above thresholds)

**Positional Features:**
- Token-based and docket-based positioning
- Early vs late case analysis
- Threshold-based cutoffs (first N tokens, first half, etc.)

**Threshold Types:**
- `token_budget`: Fixed number of tokens (e.g., 2500)
- `token_fraction`: Fraction of total case tokens (e.g., 0.5)
- `docket_fraction`: Fraction of docket documents
- `complete_case`: Entire case (no cutoff)

### Model Training

**Supported Models:**
- Logistic Regression (L1/L2 regularization)
- Random Forest
- XGBoost
- Ensemble methods

**Evaluation Metrics:**
- AUC and PR-AUC for probabilistic predictions
- MCC (Matthews Correlation Coefficient) - primary metric
- Precision, Recall, F1-Score
- Confusion Matrix analysis
- Calibration assessment

### CLI Interface

#### Case Aggregation
```bash
# Basic aggregation with default settings
python -m corpus_aggregator.cli.aggregate cases \
    --feats data/quote_feats.v1.jsonl \
    --outcomes data/outcomes.jsonl \
    --out data/case_vectors.jsonl

# Advanced aggregation with custom thresholds
python -m corpus_aggregator.cli.aggregate cases \
    --feats data/quote_feats.v1.jsonl \
    --outcomes data/outcomes.jsonl \
    --out data/case_vectors.jsonl \
    --thresholds "token_2500,token_half,docket_third" \
    --features "all" \
    --config configs/aggregation.yaml
```

#### Case Prediction
```bash
# Make predictions on case vectors
python -m corpus_aggregator.cli.aggregate predict \
    --cases data/case_vectors.jsonl \
    --out data/case_predictions.jsonl \
    --model lr \
    --config configs/model.yaml
```

#### Evaluation
```bash
# Evaluate predictions against true outcomes
python -m corpus_aggregator.cli.aggregate evaluate \
    --preds data/case_predictions.jsonl \
    --outcomes data/true_outcomes.jsonl \
    --out results/evaluation/ \
    --metrics "auc,mcc,precision,recall,f1"
```

#### Specialized Workflows
```bash
# Minimal KISS prediction workflow
python -m corpus_aggregator.cli.aggregate minimal \
    --mirror results/mirror_with_predictions/ \
    --out results/minimal_case_predictions/ \
    --fold 4

# Prediction with existing infrastructure
python -m corpus_aggregator.cli.aggregate infra \
    --mirror results/mirror_with_predictions/ \
    --out results/infra_case_predictions/ \
    --thresholds "token_2500,token_half"
```

## Module Structure

```
corpus_aggregator/
├── __init__.py                    # Main module exports
├── cli/
│   └── aggregate.py              # CLI interface
├── modeling/
│   ├── __init__.py
│   ├── dataset.py                # Data loading and threshold handling
│   ├── models.py                 # Model training and evaluation
│   ├── reporting.py              # Result reporting and visualization
│   └── utils.py                  # Modeling utilities
├── position_features/
│   ├── __init__.py
│   ├── positional_features.py    # Position-based feature extraction
│   ├── thresholds.py             # Threshold computation logic
│   ├── utils.py                  # Position utilities
│   ├── cli.py                    # Position CLI
│   └── batch_cli.py              # Batch processing CLI
├── aggregation/
│   ├── run_minimal_case_prediction_from_mirror.py  # Minimal workflow
│   ├── run_case_prediction_with_existing_infra.py   # Infra workflow
│   ├── run_case_modeling_academic.sh              # Academic analysis
│   ├── run_case_aggregation_experiments           # Experiment runner
│   ├── run_case_prediction_suite.sh              # Prediction suite
│   └── run_case_modeling_academic.sh             # Academic modeling
├── reporting.py                  # General reporting utilities
├── tests/
│   ├── test_aggregation.py       # Aggregation logic tests
│   ├── test_cli.py               # CLI interface tests
│   └── __init__.py
└── README.md                     # This documentation
```

## Data Flow

1. **Input Processing**: Load QuoteFeatures and Outcomes JSONL files
2. **Threshold Application**: Apply specified thresholds to create case subsets
3. **Feature Aggregation**: Compute statistical aggregations per case
4. **Position Features**: Add positional information and context
5. **Model Training**: Train case-level prediction models
6. **Evaluation**: Assess model performance with comprehensive metrics
7. **Output Generation**: Produce CaseVector and CasePrediction JSONL files

## Configuration

### Feature Configuration
```python
from corpus_aggregator.modeling.dataset import FeatureConfig

config = FeatureConfig(
    include_counts=True,           # Density features
    include_mean_probabilities=True,  # Mean risk scores
    include_confidence=True,       # Confidence measures
    include_pred_class=True,       # Class predictions
    include_scores=False,          # Skip scores for simplicity
    include_position_stats=True,   # Positional statistics
    include_model_threshold=True,  # Threshold information
)
```

### Threshold Specification
```python
from corpus_aggregator.modeling.dataset import ThresholdSpec

threshold = ThresholdSpec(
    name="token_2500",
    kind="token_budget",    # token_budget, token_fraction, docket_fraction
    value=2500.0           # Threshold value
)
```

## Key Aggregation Features

### Statistical Features
- **Density**: Proportion of quotes above probability thresholds (80%, 90%, 95%)
- **Central Tendency**: Mean, median, quantiles of probabilities
- **Dispersion**: Standard deviation, range, interquartile range
- **Shape**: Skewness, kurtosis of probability distributions

### Positional Features
- **Token Position**: Normalized position within case (0-1)
- **Docket Position**: Position within docket sequence
- **Early/Late Analysis**: Separate statistics for early vs late quotes
- **Threshold Impact**: How predictions change with different cutoffs

### Case-Level Features
- **Quote Count**: Number of quotes per case
- **Class Balance**: Distribution of predicted classes
- **Confidence Distribution**: Confidence scores across quotes
- **Temporal Patterns**: Changes in predictions over case progression

## Testing

Run tests with:
```bash
python -m pytest src/corp_speech_risk_dataset/corpus_aggregator/tests/
```

Test coverage includes:
- **Aggregation Tests**: Statistical computation and feature generation
- **CLI Tests**: Command interface and argument parsing
- **Integration Tests**: End-to-end workflows
- **Edge Case Tests**: Handling of missing data, single quotes, etc.

## Integration

The module integrates with:
- **corpus-types**: Uses Quote/QuoteFeatures/Outcome/CaseVector schemas
- **corpus-features**: Consumes validated QuoteFeatures
- **corpus-temporal-cv**: Provides case-level features for evaluation
- **corpus-extractors**: Uses Outcomes for supervised learning

## Performance Considerations

- **Memory Usage**: Large cases may require chunked processing
- **Computation Time**: Aggregation scales linearly with quote count
- **Disk I/O**: JSONL format enables streaming for large datasets
- **Parallelization**: Individual cases can be processed independently

## Example Output

### CaseVector Format
```json
{
  "case_id": "case_001",
  "threshold": "token_2500",
  "n_quotes": 45,
  "mean_probability": 0.67,
  "std_probability": 0.23,
  "max_probability": 0.94,
  "prop_p80": 0.76,
  "prop_p90": 0.43,
  "early_prop_strict": 0.65,
  "late_prop_strict": 0.78,
  "pos_center_of_mass": 0.52,
  "feature_version": "v1",
  "aggregation_timestamp": "2024-01-15T10:30:00Z"
}
```

### CasePrediction Format
```json
{
  "case_id": "case_001",
  "predicted_probability": 0.73,
  "predicted_class": 1,
  "model_name": "lr_l2",
  "model_version": "v1.0",
  "threshold_used": "token_2500",
  "confidence_interval": [0.68, 0.78],
  "feature_importance": {
    "mean_probability": 0.45,
    "prop_p80": 0.32,
    "n_quotes": 0.23
  },
  "prediction_timestamp": "2024-01-15T10:35:00Z"
}
```

This module serves as the critical bridge between quote-level analysis and case-level decision-making, enabling comprehensive case outcome prediction workflows.
