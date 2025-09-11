# Corporate Speech Modeling Repository

!Work in Progress!

Machine learning and modeling pipeline for corporate speech legal risk analysis.

This repository contains the modeling-focused modules that handle:
- **Feature extraction** and encoding
- **Case aggregation** and modeling
- **Temporal cross-validation**
- **Pipeline orchestration**
- **Type definitions** for modeling and predictions

## Modules

### corpus_features/
Feature extraction and encoding module providing model-agnostic feature extraction with support for both interpretable features and neural embeddings.

### corpus_aggregator/
Case aggregation and modeling utilities for combining quote-level features into case-level predictions.

### corpus_temporal_cv/
Temporal cross-validation framework for robust model evaluation with time-aware splitting.

### corpus_orchestrator/
Pipeline orchestration tools for coordinating the complete modeling workflow.

### corpus_types/
Type definitions and schemas specific to modeling, predictions, and machine learning.

## Modeling Pipeline Overview

- **Multiple Feature Versions**: Support for v1 (interpretable) and v2 (embedding-based) features
- **Legal BERT Integration**: State-of-the-art legal language model embeddings
- **Interpretable Features**: Lexical, sentiment, readability, and legal-specific features
- **Feature Registry**: Version management and validation system
- **Batch Processing**: Efficient processing of large quote datasets
- **Quality Assurance**: Confidence scoring and validation

## Installation

```bash
pip install -e .
# For GPU support
pip install -e ".[gpu]"
```

## Quick Start

### Extract Features (v1 - Interpretable)
```bash
# Extract interpretable features
corpus-features-encode --input data/quotes.jsonl --output data/quote_feats.v1.jsonl --config configs/feats.v1.yaml
```

### Extract Features (v2 - With Embeddings)
```bash
# Extract features with Legal BERT embeddings
corpus-features-encode --input data/quotes.jsonl --output data/quote_feats.v2.jsonl --config configs/feats.v2.yaml
```

### Validate Features
```bash
# Validate feature file against schema
corpus-features-validate --input data/quote_feats.v1.jsonl --version v1
```

## Module Structure

```
corpus_features/
├── cli/
│   └── encode.py              # Main CLI interface
├── encoders/
│   ├── legal_bert_embedder.py # Legal BERT encoder
│   ├── graphembedder.py       # Graph embedding encoder
│   ├── similarity.py          # Similarity features
│   └── wl_features.py         # Word-level features
├── features_case_agnostic.py  # Case-agnostic features
├── features_interpretable.py  # Interpretable feature extraction
├── registry.py                # Feature registry and versioning
├── binary_pipeline.py         # Binary feature pipeline
├── tertile_pipeline.py        # Tertile feature pipeline
├── validation_pipeline.py     # Feature validation pipeline
├── tests/                     # Comprehensive test suite
├── configs/                   # Configuration files
├── fixtures/                  # Test fixtures
└── misc/                      # Additional utilities
```

## Feature Versions

### Version 1 (Interpretable Features)
- **Lexical Features**: Word count, character count, average word length
- **Sentiment Analysis**: VADER compound scores, positive/negative/neutral
- **Readability Metrics**: Flesch reading ease, SMOG index, Coleman-Liau
- **Legal Features**: Citation counts, case references, statute references
- **Structural Features**: Quote position, context ratios, speaker attributes

### Version 2 (Embedding-Based Features)
- **Legal BERT Embeddings**: Contextual embeddings from legal language model
- **Graph Embeddings**: Graph-based semantic representations
- **Enhanced Interpretable**: All v1 features plus semantic similarity scores
- **Attention Features**: Transformer attention weights and token importance
- **Advanced Semantic**: Topic modeling, entity recognition, sentiment context

## Configuration

### Feature Version Configuration
```yaml
# configs/feats.v1.yaml
version: "v1"
extractors:
  lexical:
    enabled: true
    features: [word_count, char_count, avg_word_length]
  sentiment:
    enabled: true
    model: "vader"
  legal:
    enabled: true
    patterns: [citation_count, case_reference_count]

# configs/feats.v2.yaml
version: "v2"
extractors:
  embeddings:
    legal_bert:
      enabled: true
      model_name: "nlpaueb/legal-bert-base-uncased"
      max_length: 512
  interpretable:
    enabled: true
    inherit_from: "feats.v1.yaml"
```

## Feature Registry

The feature registry manages different versions and validates compatibility:

```python
from corpus_features.registry import FeatureRegistry

registry = FeatureRegistry()
extractor = registry.get_extractor("v2")
features = extractor.extract(quotes)
```

## Encoders

### Legal BERT Encoder
```python
from corpus_features.encoders.legal_bert_embedder import LegalBertEmbedder

encoder = LegalBertEmbedder(model_name="nlpaueb/legal-bert-base-uncased")
embeddings = encoder.encode_batch(quotes)
```

### Graph Embedder
```python
from corpus_features.encoders.graphembedder import GraphEmbedder

encoder = GraphEmbedder()
embeddings = encoder.embed_quotes(quotes)
```

## Data Formats

### Input Quotes
```json
{
  "quote_id": "q_001",
  "doc_id": "doc_001",
  "text": "The precedent is clear in this matter",
  "speaker": "Justice Roberts",
  "confidence": 0.95
}
```

### Output Features (v1)
```json
{
  "quote_id": "q_001",
  "feature_version": "v1",
  "vector": [12, 45, 0.85, 3, 0.2, -0.1, 0.3],
  "interpretable": {
    "word_count": 6,
    "sentiment_compound": 0.2,
    "readability_score": 45.2,
    "citation_count": 0
  },
  "producer": {
    "module": "corpus_features",
    "version": "1.0.0"
  }
}
```

### Output Features (v2)
```json
{
  "quote_id": "q_001",
  "feature_version": "v2",
  "vector": [0.123, 0.456, 0.789, ...],
  "interpretable": {
    "word_count": 6,
    "sentiment_compound": 0.2,
    "semantic_similarity": 0.85
  },
  "embeddings": {
    "legal_bert": [0.1, 0.2, 0.3, ...],
    "graph_embedder": [0.4, 0.5, 0.6, ...]
  },
  "producer": {
    "module": "corpus_features",
    "version": "2.0.0"
  }
}
```

## Performance Optimization

### GPU Support
```python
# Enable GPU processing
config = {"processing": {"use_gpu": true, "mixed_precision": true}}
extractor = FeatureExtractor(config)
```

### Batch Processing
```python
# Process large datasets efficiently
extractor.process_batch(quotes, batch_size=32)
```

### Caching
```python
# Cache expensive computations
extractor.enable_caching("~/.cache/corpus_features")
```

## Quality Assurance

### Feature Validation
```python
from corpus_features.validation_pipeline import UnifiedFeatureValidator

validator = UnifiedFeatureValidator()
results = validator.validate(features, version="v2")
```

### Outlier Detection
```python
# Detect anomalous features
outliers = validator.detect_outliers(features)
```

## Development

### Running Tests
```bash
pytest tests/
# Run GPU tests
pytest -m gpu tests/
```

### Adding New Features
1. Create feature extractor class
2. Add to registry configuration
3. Update configuration schema
4. Add tests and fixtures
5. Update documentation

### Feature Versioning
- **v1**: Interpretable features only
- **v2**: Embeddings + interpretable features
- **Future**: Additional embedding models, advanced features

## Integration

The corpus-features module integrates with:
- **corpus-extractors**: Consumes extracted quotes
- **corpus-temporal-cv**: Provides features for model training
- **corpus-aggregator**: Supplies features for aggregation
- **corpus-types**: Uses QuoteFeatures schema

## Advanced Features

### Custom Embeddings
```python
# Use custom embedding model
config = {
    "embeddings": {
        "custom_model": {
            "enabled": true,
            "model_path": "/path/to/model"
        }
    }
}
```

### Feature Fusion
```python
# Combine multiple feature types
fusion = FeatureFusion([lexical_features, embeddings, semantic_features])
combined_features = fusion.combine()
```

### Dimensionality Reduction
```python
# Reduce embedding dimensions
reducer = DimensionalityReducer(method="pca", dimensions=256)
reduced_features = reducer.transform(embeddings)
```

## Contributing

1. Follow the established feature versioning system
2. Include comprehensive test coverage
3. Document feature extraction logic
4. Ensure GPU compatibility where applicable
5. Update configuration schemas
6. Provide performance benchmarks

## License

This module is part of the corpus project and follows the same license terms.
