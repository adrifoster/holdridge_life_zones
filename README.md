# Holdridge Life Zones

Code for classifying global Holdridge Life Zones from CESM2 Large Ensemble
output and analyzing their shifts.

This repository accompanies:

> Foster, A.C., et al. (2026). Widespread life zone shifts are likely across emissions scenarios, but their timing varies by decades. *Proceedings of the National Academy of Sciences*. *in prep*

## Overview

Holdridge Life Zones (Holdridge, 1967) classify climate space using annual
biotemperature, precipitation, and aridity. This code extends the
original framework with "hypertropical" zones, representing climates with mean
annual temperatures above 30°C that have no modern analog, and applies it to
large initial-condition ensembles from CESM2 to quantify the magnitude, timing,
and emissions sensitivity of projected life zone shifts.

## Installation

### Manual option

```bash
conda env create -f environment.yml
conda activate holdridge_env
Rscript -e 'remotes::install_github("davidsjoberg/ggsankey")'
```

### Script

```bash
./setup_env.sh
```

The `ggsankey` R package is not on CRAN, which is why it must be installed separately; it is
used only for Figure 3 (the life zone transition Sankey diagram).

## Repository structure

| Folder/File | Description |
|---|---|
| `assets/` | Configuration files for interacting with CESM2-LE data on NCAR machines | 
| `notebooks/` | Data generation pipeline | 
| `src/holdridge_life_zones/` | Library code | 
| `run.sh` | Regenerates figures associated with paper |
| `setup_env.sh` | Sets up conda environment and installs library.| 
