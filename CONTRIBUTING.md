# Contributing to RAG_Foundry

RAG_Foundry welcomes focused changes to retrieval quality, indexing, evidence reliability, evaluation and documentation.

Open an [issue](https://github.com/pushkkal0201-bit/RAG_Foundry/issues) for a reproducible bug, proposed experiment or architectural change. Include the configuration, dataset (or a minimal synthetic reproduction), expected behavior and actual behavior. Remove credentials and private document contents.

## Development checks

From the repository root:

```bash
python -m pip install typing_extensions fastapi "pydantic>=2" httpx pyyaml
python -m unittest discover -s tests -p "test_foundry*.py" -v
```

For full service development use the instructions in [SERVIETTE.md](SERVIETTE.md) and the relevant CI workflows. Keep import compatibility unless a documented migration is necessary.

## Pull requests

Describe the problem, implementation, limitations and tests actually run. For measured improvements include a baseline, dataset and environment, rather than unsupported performance claims. Never tune on held-out test labels and report the same set as independent validation. Disclose AI assistance where relevant and review every proposed change.

Preserve applicable notices and identify inherited code accurately. See [ATTRIBUTION.md](ATTRIBUTION.md), [LICENSE](LICENSE) and the [upstream contribution guide](https://github.com/pathwaycom/serviette/blob/main/CONTRIBUTING.md) for upstream-specific work.
