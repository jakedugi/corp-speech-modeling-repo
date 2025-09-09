# Contributing to Corpus Temporal CV

## Development Setup
```bash
uv sync --dev
```

## Testing
```bash
uv run pytest
```

## Guidelines
- Ensure no temporal leakage in CV splits
- Include comprehensive leakage tests
- Document model configurations
- Test temporal ordering validation
