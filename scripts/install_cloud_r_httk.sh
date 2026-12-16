#!/usr/bin/env bash
set -euo pipefail

source /usr/local/miniconda3/bin/activate r_httk
export PATH="/usr/local/miniconda3/envs/r_httk/bin:$PATH"

Rscript -e "if (!requireNamespace('httk', quietly=TRUE)) install.packages('httk', repos='https://mirrors.tuna.tsinghua.edu.cn/CRAN/', Ncpus=4)"
Rscript -e "library(httk); cat('HTTK_VERSION_OK:', as.character(packageVersion('httk')), '\n')"
