#!/usr/bin/env bash
# Downloads only the 20 speech files the experiment uses from MS-SNSD (MIT licence), not the whole repository.
set -euo pipefail
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/microsoft/MS-SNSD.git
cd MS-SNSD
files=()
for s in p234 p247 p263 p283; do for n in 002 003; do files+=("clean_train/${s}_${n}.wav"); done; done
for s in p360 p347 p334 p314; do for n in 030 031 032; do files+=("clean_train/${s}_${n}.wav"); done; done
git checkout HEAD -- "${files[@]}"
echo "Downloaded ${#files[@]} files to MS-SNSD/clean_train"
