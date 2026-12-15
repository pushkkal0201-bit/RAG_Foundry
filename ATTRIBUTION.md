# Source provenance and project stewardship

**RAG_Foundry** is an independently maintained derivative project in [Pushkkal Gupta's repository](https://github.com/pushkkal0201-bit/RAG_Foundry). The project focuses on explainable retrieval, incremental search infrastructure and reproducible evaluation.

## Foundation

The starting code comes from [Pathway Serviette](https://github.com/pathwaycom/serviette), licensed under MIT. The original copyright and license notice are preserved in [LICENSE](LICENSE). The [imported base revision](https://github.com/pushkkal0201-bit/RAG_Foundry/tree/d74d892d7e8a5a672fefe3d916355f04e0742de8) and [service guide](SERVIETTE.md) document that foundation. Its server, indexer, vector database integrations, original chat UI and demo corpus are not claimed as independently authored here.

## Foundry-specific development

The project-specific extensions include inverted sparse scoring and explanations, the local inspector, incremental snapshots, adaptive fusion experiments, verified evidence and optional cache, observability, retrieval benchmarks, and automated validation. See the [engineering guide](docs/foundry-guide.md), test suite and commit history for implementation and evidence. Development has included AI assistance; maintainership does not imply sole authorship of every line.

The Serviette Python namespace and existing service command remain for compatibility. RAG_Foundry is not an official Pathway product. Retain upstream copyright and license notices in redistributions.
