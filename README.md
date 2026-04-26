# SimCLR Analysis

This repository contains the code and report for a SimCLR analysis project. The main implementation is in `simclr_analysis/`, including data loading, models, losses, training, evaluation, and experiment recipes.

## Environment

Create and install the Python environment with `uv`:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Reproduce Results

Run the full analysis script from the repository root:

```bash
bash full_analysis.sh
```

The script runs the experiment suite and writes results under `outputs/latest`.

## Report

The LaTeX report is in `report/`. To rebuild the PDF:

```bash
cd report
make
```

The compiled report is written to `report/build/main.pdf`.

The `report_helper/` directory contains the analysis and visualization scripts used to generate report figures and tables.
