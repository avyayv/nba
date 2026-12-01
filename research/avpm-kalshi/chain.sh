#!/bin/zsh
# Rebuild the market-free forecast chain with one on/off variant (research only).
#   research/avpm-kalshi/chain.sh <variant>     variant: fade | fade2000 | ar | ar3
set -e
V=$1
ROOT=/Users/avyay/.avyay-worktrees/rapm-career-season
SRC=/Users/avyay/.avyay-worktrees/avpm-prediction-research/output
DATA=/Users/avyay/code/side-projects/nba-analytics/data
R=$ROOT/research
PY=$ROOT/.venv/bin/python
DIR=$R/avpm-kalshi/$V
mkdir -p $DIR
cd $DIR
if [ ! -d output ]; then
  cp -cR $SRC output
  rm -f output/{rotations.csv.gz,avpm-features.csv,all-features.csv,blended-predictions.csv} \
    output/{availability-features.csv,available-predictions.csv,opponent-features.csv,opponent-predictions.csv} \
    output/{basketball-live-panel.parquet,creator-availability.parquet,inferred-five-features.parquet,possession-value.parquet} \
    output/*-result.json
fi
export NBA_ONOFF=$V OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
step() { echo "== $1 $(date +%T)"; shift; "$@"; }
step blended $PY $R/blended_forecasts.py $DATA/nba.duckdb
step availability $PY $R/availability_forecasts.py $DATA
step opponent $PY $R/opponent_form.py $DATA/nba.duckdb
step live $PY $R/live_basketball_replay.py $DATA
step creator $PY $R/creator_availability.py $DATA
step inferred $PY $R/inferred_five.py $DATA
step possession $PY $R/possession_value.py $DATA
step turnover $PY $R/rotation_turnover.py $DATA
echo "== done $(date +%T)"
