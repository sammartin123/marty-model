#!/usr/bin/env bash
# Free NBA and NHL box scores and schedules (sportsdataverse, ESPN/NHL sourced, refreshed daily) into twelve/data.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data; cd data
B=https://github.com/sportsdataverse/sportsdataverse-data/releases/download
for s in 2025 2026 2027; do
  curl -fsSL --retry 3 -o nba_box_$s.parquet   $B/espn_nba_player_boxscores/player_box_$s.parquet
  curl -fsSL --retry 3 -o nhl_box_$s.parquet   $B/nhl_player_boxscores/player_box_$s.parquet
done
curl -fsSL --retry 3 -o nba_sched_2027.parquet $B/espn_nba_schedules/nba_schedule_2027.parquet
curl -fsSL --retry 3 -o nhl_sched_2027.parquet $B/nhl_schedules/nhl_schedule_2027.parquet
echo "twelve data ready: $(ls | wc -l) files"
