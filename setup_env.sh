# setup_env.sh
#!/usr/bin/env bash
set -e
conda env create -f environment.yml
conda activate holdridge_env
Rscript -e 'remotes::install_github("davidsjoberg/ggsankey")'

