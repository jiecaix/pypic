# pypic

PIC postprocessing package for diagnostics, polarization analysis, and visualization.

This documentation set is intended for internal use within the research group.

## Installation

Install from a checked-out working tree:

```sh
uv sync
```

If you want the CLI available as a tool:

```sh
uv tool install --editable .
```

## Usage

```python
from pypic.physics import Constants, stokes_from_ellipse
from pypic.processing import reduce_array
from pypic.plot.geometry import plot_poincare_sphere
```

## Package Overview

- `pypic.physics`: polarization, Stokes-vector, and particle-beam analysis
- `pypic.processing`: resampling and coordinate transforms
- `pypic.plot`: plotting, color/style helpers, geometry, and animations
- `pypic.utils`: small array utilities

## CLI

```sh
pypic info
pypic version
```
