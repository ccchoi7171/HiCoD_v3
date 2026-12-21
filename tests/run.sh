#!/usr/bin/env bash
# Only source, configuration and synthetic CPU fixtures are visible inside the project.
set -euo pipefail
cd -P "$(dirname "$0")/.."
root=$PWD
python_bin=$(command -v "${PYTHON:-python}") || { echo "Activate the HiCoD Python environment first." >&2; exit 1; }
if ! command -v bwrap >/dev/null; then
    echo "The isolated test runner needs Bubblewrap (bwrap) on Linux." >&2
    exit 1
fi

mounts=()
shopt -s globstar nullglob
for file in train.py infer.py configs/*.yaml {hicod,inference,models,training,tests}/**/*.py; do
    [[ -f "$file" && ! -L "$file" ]] && mounts+=(--ro-bind "$root/$file" "$root/$file")
done
if [[ "$python_bin" == "$root/.venv/bin/"* ]]; then
    mounts+=(--ro-bind "$root/.venv" "$root/.venv")
fi

export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HOME=/tmp TMPDIR=/tmp XDG_CACHE_HOME=/tmp/.cache PYTHONNOUSERSITE=1
unset PYTHONPATH
exec bwrap --ro-bind / / --unshare-net --unshare-pid --new-session --dev /dev --proc /proc \
    --tmpfs /tmp --tmpfs "$root" "${mounts[@]}" --remount-ro "$root" --chdir "$root" \
    -- "$python_bin" -B -m tests "$@"
