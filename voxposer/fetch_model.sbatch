#!/usr/bin/env bash
#SBATCH --job-name=vox-fetch-model
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=gamma-huge-long
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/slurm/%x-%j.log
# Usage: sbatch fetch_model.sbatch <hf repo id>
# Downloads one HF model into node-local /scratch1, then copies it to nexusgamma00:/scratch1/YOUR_USERNAME/models/<name>
# (the weights store for vLLM jobs; shared /fs/gamma-projects is not used for weights) and deletes the local copy.
set -euo pipefail
REPO_ID=${1:?hf repo id}
NAME=${REPO_ID#*/}
KEY=/fs/nexus-projects/AD_dashrecon/world-model-phucnda-wm/waymo_setup_20261027/access/id_ed25519
LOCAL=/scratch1/YOUR_USERNAME/vox_fetch_$SLURM_JOB_ID
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$LOCAL"
/fs/gamma-projects/FFD3D/Junhui/vllm/.pixi/envs/default/bin/python - "$REPO_ID" "$LOCAL/$NAME" <<'PY'
import sys
from huggingface_hub import snapshot_download, model_info
repo, dest = sys.argv[1], sys.argv[2]
rev = model_info(repo).sha
snapshot_download(repo, revision=rev, local_dir=dest)
open(dest + '.revision', 'w').write(rev + '\n')
print('downloaded', repo, rev)
PY
rsync -a -e "ssh -i $KEY -o BatchMode=yes -o StrictHostKeyChecking=no" "$LOCAL/$NAME" "$LOCAL/$NAME.revision" nexusgamma00:/scratch1/YOUR_USERNAME/models/
ssh -i "$KEY" -o BatchMode=yes nexusgamma00 "du -sh /scratch1/YOUR_USERNAME/models/$NAME; cat /scratch1/YOUR_USERNAME/models/$NAME.revision"
