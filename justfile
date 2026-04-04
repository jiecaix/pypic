# Justfile for pypic

list:
    @just --list

alias b := build
alias c := clean
alias d := docs-serve
alias t := test
alias tc := type-check

type-check:
    uv run --python=3.12 ty check .

type-check-concise:
    uv run --python=3.12 ty check --output-format=concise .

type-check-watch:
    uv run --python=3.12 ty check --watch .

qa:
    uv run --python=3.12 ruff format .
    uv run --python=3.12 ruff check . --fix
    uv run --python=3.12 pytest

testall:
    uv run --python=3.12 pytest
    uv run --python=3.13 pytest
    uv run --python=3.14 pytest

test *ARGS:
    @echo "Running with arg: {{ARGS}}"
    uv run --python=3.12 pytest {{ARGS}}

pdb *ARGS:
    @echo "Running with arg: {{ARGS}}"
    uv run --python=3.12 pytest --pdb --maxfail=10 {{ARGS}}

coverage:
    uv run --python=3.12 coverage run -m pytest
    uv run --python=3.12 coverage combine
    uv run --python=3.12 coverage report
    uv run --python=3.12 coverage html

docs-serve:
    -lsof -ti :8000 | xargs kill
    uv run --group docs zensical serve

docs-build:
    uv run --group docs zensical build --clean

build:
    rm -rf build
    rm -rf dist
    uv build

release:
    uv run scripts/release.py

clean: clean-build clean-pyc clean-test

clean-build:
    rm -fr build/
    rm -fr dist/
    rm -fr .eggs/
    find . -name '*.egg-info' -exec rm -fr {} +
    find . -name '*.egg' -exec rm -f {} +

clean-pyc:
    find . -name '*.pyc' -exec rm -f {} +
    find . -name '*.pyo' -exec rm -f {} +
    find . -name '*~' -exec rm -f {} +
    find . -name '__pycache__' -exec rm -fr {} +

clean-test:
    rm -f .coverage
    rm -f .coverage.*
    rm -fr htmlcov/
    rm -fr .pytest_cache

publish:
    @echo "Public package publishing is disabled for this internal repository."
