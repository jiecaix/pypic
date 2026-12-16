# pypic

PIC postprocessing package for diagnostics, polarization analysis, and visualization.

This repository is maintained as an internal research-group tool. It is not published under an open-source license and is not intended for public redistribution.

## Features

- Resampling and coordinate transforms in `pypic.processing`
- Polarization and particle-beam analysis in `pypic.physics`
- [Skyrmion and meron diagnostics](docs/topology.md) for Stokes maps, vector fields and weighted particle spins
- Scientific plotting, color mapping, and animations in `pypic.plot`
- Modern `uv + pyproject.toml + src` project layout with CI, docs, and CLI support

## Package Layout

```text
src/pypic/
├── io/
├── physics/
├── plot/
│   ├── geometry/
│   └── image/
├── processing/
└── utils/
```

## Documentation

For this internal repository, documentation is intentionally kept minimal.

- **Preview locally:** `just docs-serve`
- **Build:** `just docs-build`

## Development

```bash
uv sync
just qa
```

For internal packaging checks:

```bash
uv build
```

To install the CLI in editable mode:

```bash
uv tool install --editable .
```

## Usage

```python
from pypic.physics import Constants, stokes_from_ellipse
from pypic.processing import reduce_array
from pypic.plot.geometry import plot_poincare_sphere
```

## CLI

```bash
pypic info
pypic version
pypic topology snapshot.npz --order yx
```

Run `uv run python -m scripts.topology.examples` from the checkout to generate test inputs.
For example, `uv run pypic topology topology-results/examples/meron.npz --order yx` gives a signed charge of +0.5.
The original `get_skyrmion_number(S)` continues to return the legacy finite difference result.

## Author

pypic was created in 2026 by Cai Jie.
