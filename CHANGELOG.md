# Changelog

## Unreleased

- Add oriented solid-angle and cell-centered finite difference diagnostics for Stokes and vector fields.
- Add weighted particle-spin binning, the `pypic topology` command and synthetic benchmarks.
- Preserve the original one-argument `get_skyrmion_number` result. Opt in to the new estimators with `method="solid"` or `method="fd"`.

## 0.1.0

- Migrated the package to a modern `uv + pyproject.toml + src` layout.
- Simplified the public package structure to match the remaining modules.
- Kept only the internal documentation and repository metadata needed for group use.
