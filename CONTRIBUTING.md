# Contributing to Corpus Features

## Development Setup
```bash
uv sync --dev
```

## Testing
```bash
uv run pytest
# GPU tests
uv run pytest -m gpu
```

## Guidelines
- Follow feature versioning system (v1, v2, etc.)
- Include GPU compatibility
- Add comprehensive test coverage
- Document feature extraction logic
- Update configuration schemas
