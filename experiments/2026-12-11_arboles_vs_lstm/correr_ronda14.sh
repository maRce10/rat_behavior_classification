#!/bin/bash
# Ronda 14 desacoplada de la sesión: búsqueda anidada (retoma lo hecho), análisis y limpieza.
cd "$(dirname "$0")"; PY=/home/m/Dropbox/Projects/CIN-2/dlc-clean/bin/python; EX=13ohhembrassensdia17clip,17ohhembrassensdia10preclip
[ -f data.joblib ] || CIN_EXTRA=$EX $PY prep.py > prep14.log 2>&1
IMG=dino CIN_EXTRA=$EX $PY -u ronda14.py 4 2>&1 | grep --line-buffered -v omitido > ronda14.log
[ -f res_ronda14.joblib ] && rm -f data.joblib && OMP_NUM_THREADS=16 $PY -u analiza14.py 2>&1 | grep -v omitido > resultados_ronda14.txt
echo TERMINADO >> ronda14.log
