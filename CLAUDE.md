# CLAUDE.md - Developer Guide for Circuit Tracer

**Last Updated:** 2025-11-16
**Version:** 0.1.0
**Maintainers:** Michael Hanna, Mateusz Piotrowski (equal contribution)

## Project Overview

**circuit-tracer** is a mechanistic interpretability library for finding computational circuits in language models using MLP transcoders. This implementation is based on research from Anthropic's 2025 papers on attribution graphs.

### Core Capabilities

1. **Attribution Graph Generation** - Compute direct effects between transcoder features, error nodes, tokens, and logits
2. **Interactive Visualization** - Browser-based graph exploration with annotation support
3. **Feature Intervention** - Manipulate model features and observe behavioral changes

### Supported Models

- `google/gemma-2-2b` (via GemmaScope transcoders)
- `meta-llama/Llama-3.2-1B` (custom transcoders)

## Architecture Overview

### Core Components

```
circuit_tracer/
├── attribution.py          # Main attribution algorithm (gradient-based)
├── replacement_model.py    # HookedTransformer wrapper with transcoder integration
├── graph.py               # Graph data structure for attribution results
├── transcoder/            # Transcoder implementations
│   ├── single_layer_transcoder.py
│   └── activation_functions.py (JumpReLU, ReLU)
├── frontend/              # Visualization server and data models
│   ├── local_server.py
│   ├── graph_models.py
│   ├── feature_models.py
│   └── assets/           # HTML/JS/CSS from attribution-graphs-frontend
├── utils/                # Helper utilities
│   ├── create_graph_files.py
│   ├── disk_offload.py
│   └── hf_utils.py
└── configs/              # YAML transcoder configurations
```

### Key Algorithms

**Attribution Algorithm** (attribution.py):
1. Build local replacement model with frozen non-linearities
2. Forward pass: Record residual stream activations, identify active features
3. Backward passes: Inject custom gradients for each source node
4. Assemble graph: Store direct effects in adjacency matrix

**Graph Pruning** (utils/create_graph_files.py):
- Node threshold (default 0.8): Keep minimum nodes with cumulative influence ≥ threshold
- Edge threshold (default 0.98): Keep minimum edges with cumulative influence ≥ threshold

## Development Workflows

### Running Tests

```bash
# Install in development mode
pip install -e .

# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_attributions_gemma.py -v

# Run with verbose output
pytest tests/ -v --tb=short
```

### Adding a New Transcoder Set

1. **Create YAML config** in `circuit_tracer/configs/`:
   ```yaml
   model_name: "org/model-name"
   feature_input_hook: "hook_resid_mid"  # TransformerLens hook point
   feature_output_hook: "mlp.hook_out"
   transcoders:
     - id: "model-transcoder-0"
       layer: 0
       filepath: "hf://repo/file.safetensors?revision=branch"
   ```

2. **Test the config**:
   ```python
   from circuit_tracer.replacement_model import ReplacementModel
   model = ReplacementModel.from_pretrained("org/model-name", "path/to/config.yaml")
   ```

3. **Add preset** to `__main__.py` if commonly used

### Running Attribution Locally

```bash
# Basic usage
circuit-tracer attribute \
  --prompt "Your prompt here" \
  --transcoder_set gemma \
  --slug my-analysis \
  --graph_file_dir ./outputs \
  --server

# With memory optimization
circuit-tracer attribute \
  --prompt "Your prompt here" \
  --transcoder_set llama \
  --slug my-analysis \
  --graph_file_dir ./outputs \
  --offload cpu \
  --batch_size 128
```

### Working with Notebooks

Demo notebooks are in `demos/`:
- `circuit_tracing_tutorial.ipynb` - Best starting point
- `attribute_demo.ipynb` - Attribution basics
- `intervention_demo.ipynb` - Feature manipulation
- `gemma_demo.ipynb` / `llama_demo.ipynb` - Model-specific examples

All notebooks except Llama demo work on free Colab GPUs.

## Code Patterns & Conventions

### Style Guidelines

- **Black** formatter: 100 character line length
- **Ruff** linter: Same line length
- Type hints encouraged (uses `typing` module)
- Docstrings: Google style format

### Common Patterns

**Loading a Model:**
```python
from circuit_tracer.replacement_model import ReplacementModel

# From preset
model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma")

# From custom config
model = ReplacementModel.from_pretrained("model-name", "path/to/config.yaml")
```

**Running Attribution:**
```python
from circuit_tracer.attribution import attribute

graph = attribute(
    prompt="The capital of France is",
    model=model,
    max_n_logits=10,
    desired_logit_prob=0.95,
    batch_size=256,
    verbose=True
)
```

**Saving/Loading Graphs:**
```python
# Save
graph.to_pt("graph.pt")

# Load
from circuit_tracer.graph import Graph
graph = Graph.from_pt("graph.pt")
```

## Dependencies & Requirements

### Core Dependencies
- `torch>=2.0.0` - Deep learning framework
- `transformer-lens>=v2.15.4` - TransformerLens for model hooks
- `transformers>=4.50.0` - HuggingFace transformers
- `einops>=0.8.0` - Tensor operations
- `safetensors>=0.5.0` - Safe tensor serialization

### Python Version
- Requires Python ≥3.10

### GPU Requirements
- Minimum: 15GB VRAM (works on free Colab for Gemma-2-2B)
- Recommended: 24GB+ for larger batch sizes
- CPU/disk offloading available for memory-constrained environments

## Known Issues & Limitations

### Current Limitations

1. **Model Coverage**: Only 2 models with pre-trained transcoders
2. **Intervention Scope**: Feature interventions not available on Neuronpedia (script/notebook only)
3. **Transcoder Training**: No tools included for training custom transcoders
4. **Attention Mechanisms**: Attribution focuses on MLP layers, attention paths not fully captured
5. **Batch Processing**: CLI processes one prompt at a time

### Performance Considerations

- **Memory**: Use `--offload cpu` or `--offload disk` for limited VRAM
- **Speed**: Larger `--batch_size` is faster but requires more memory
- **Pruning**: Higher thresholds = smaller graphs = faster visualization

## Testing & Validation

### Test Coverage

Tests verify:
- ✅ Attribution accuracy for Gemma and Llama
- ✅ Token and error edge computations
- ✅ Graph data structure operations
- ❌ Frontend functionality (not tested)
- ❌ CLI commands (not tested)
- ❌ Intervention accuracy (limited tests)

### Running Validation

```bash
# Test attribution matches expected direct effects
pytest tests/test_attributions_gemma.py::test_gemma_attribution

# Verify intervention consistency
pytest tests/test_attributions_gemma.py::test_token_and_error_edges
```

## Research Context

### Related Papers

1. **Circuit Tracing: Revealing Computational Graphs in Language Models**
   https://transformer-circuits.pub/2025/attribution-graphs/methods.html

2. **On the Biology of a Large Language Model**
   https://transformer-circuits.pub/2025/attribution-graphs/biology.html

### Key Concepts

- **Transcoder**: Sparse autoencoder that decomposes MLP activations into interpretable features
- **Attribution Graph**: Directed graph showing direct effects between features
- **Local Replacement Model**: Linear approximation freezing attention and non-linearities
- **Direct Effect**: Change in target activation when source is perturbed

## Integration Points

### Neuronpedia Integration

Graphs can be uploaded to Neuronpedia for web-based exploration:
- URL pattern: `https://www.neuronpedia.org/[model]/graph?slug=[slug]`
- Requires `scan` identifier in graph metadata

### Frontend

The visualization frontend is a snapshot from `anthropics/attribution-graphs-frontend`:
- Located in `circuit_tracer/frontend/assets/`
- Served via `local_server.py` using Python's HTTP server
- No build step required (pure HTML/JS/CSS)

## Future Development Priorities

### High Priority

1. **Documentation**:
   - API reference docs (Sphinx/MkDocs)
   - Architecture deep-dive
   - Troubleshooting guide

2. **Model Support**:
   - Gemma-2-7B transcoder configs
   - Llama-3-8B support
   - Simplified custom transcoder integration

3. **Testing**:
   - Increase coverage to >80%
   - Add CLI integration tests
   - Frontend smoke tests

### Medium Priority

4. **Feature Enhancements**:
   - Batch prompt processing
   - Graph export formats (JSON, GraphML, DOT)
   - Caching for repeated attributions
   - Progress bars for long operations

5. **Tooling**:
   - CI/CD pipeline (GitHub Actions)
   - Pre-commit hooks (black, ruff)
   - Issue/PR templates

### Low Priority

6. **Research Extensions**:
   - Cross-model circuit comparison tools
   - Automated circuit pattern discovery
   - Attention path attribution
   - Integration with other interpretability libraries

## Common Development Tasks

### Adding a New CLI Flag

Edit `circuit_tracer/__main__.py`:
1. Add argument to parser: `attr_parser.add_argument(...)`
2. Use in `run_attribution()` function
3. Document in README.md

### Modifying Attribution Algorithm

Main logic in `circuit_tracer/attribution.py`:
- `AttributionContext` class: Manages hooks and caching
- `attribute()` function: High-level attribution workflow
- Update tests in `tests/test_attributions_*.py`

### Debugging Memory Issues

```python
# Enable verbose logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Check CUDA memory
import torch
print(torch.cuda.memory_summary())

# Use offloading
graph = attribute(..., offload="cpu")  # or "disk"
```

### Adding Frontend Features

Frontend is static HTML/JS in `circuit_tracer/frontend/assets/`:
- Main graph: `attribution_graph/` directory
- Feature view: `feature-view.html`
- Utilities: `util.js`
- Styles: `style.css`

Changes require manual editing (no build system).

## Citation

```bibtex
@misc{circuit-tracer,
  author = {Hanna, Michael and Piotrowski, Mateusz and Lindsey, Jack and Ameisen, Emmanuel},
  title = {circuit-tracer},
  howpublished = {\url{https://github.com/safety-research/circuit-tracer}},
  note = {The first two authors contributed equally and are listed alphabetically.},
  year = {2025}
}
```

## License

MIT License - Copyright (c) 2024 Michael Hanna and Mateusz Piotrowski

## Getting Help

- **Issues**: https://github.com/safety-research/circuit-tracer/issues
- **Demos**: Start with `demos/circuit_tracing_tutorial.ipynb`
- **Papers**: See Research Context section above

---

*This file is intended to help Claude (and other developers) quickly understand the codebase structure, conventions, and development workflows. Keep it updated as the project evolves.*
