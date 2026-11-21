#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=${CV_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
STORAGE_ROOT=${CV_STORAGE:-$PROJECT_ROOT/artifacts}
export CV_ROOT="$PROJECT_ROOT" CV_STORAGE="$STORAGE_ROOT"
mkdir -p "$PROJECT_ROOT" "$STORAGE_ROOT"/{datasets,weights,cache,runs}
cd "$PROJECT_ROOT"
mkdir -p vendor "$STORAGE_ROOT/logs" "$STORAGE_ROOT/weights/clip" "$STORAGE_ROOT/cache/git"
clone_pinned() {
  local name="$1" url="$2" revision="$3"
  if ! test -d "vendor/$name"; then git clone --filter=blob:none "$url" "vendor/$name"; fi
  git -C "vendor/$name" fetch origin "$revision"
  git -C "vendor/$name" checkout --detach "$revision"
}
clone_pinned AnomalyDINO https://github.com/dammsi/AnomalyDINO.git dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0
clone_pinned AnomalyCLIP https://github.com/zqhang/AnomalyCLIP.git 3911738c0867544f545a076ad78f3f11d9ecbfdf
clone_pinned dinov2 https://github.com/facebookresearch/dinov2.git 7764ea0f912e53c92e82eb78a2a1631e92725fc8
clone_pinned spot-diff https://github.com/amazon-science/spot-diff.git 2a692ab575001cbde74d402d897a7286086c6199
clone_pinned cvpr-author-kit https://github.com/cvpr-org/author-kit.git a2369342011145be8c85e5ad21a9b61f9fa53473
if ! test -e "$STORAGE_ROOT/weights/AnomalyCLIP"; then
  mv vendor/AnomalyCLIP/checkpoints "$STORAGE_ROOT/weights/AnomalyCLIP"
  ln -s "$STORAGE_ROOT/weights/AnomalyCLIP" vendor/AnomalyCLIP/checkpoints
fi
if test -d vendor/AnomalyCLIP/.git && ! test -L vendor/AnomalyCLIP/.git; then
  mv vendor/AnomalyCLIP/.git "$STORAGE_ROOT/cache/git/AnomalyCLIP.git"
  ln -s "$STORAGE_ROOT/cache/git/AnomalyCLIP.git" vendor/AnomalyCLIP/.git
fi
if ! test -d .venv; then uv venv .venv --python python3.12; fi
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/download_verified.py https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar "$STORAGE_ROOT/datasets/VisA_20220922.tar" 2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362
.venv/bin/python scripts/download_verified.py https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth "$STORAGE_ROOT/weights/dinov2_vits14_pretrain.pth" b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9
.venv/bin/python scripts/download_verified.py https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt "$STORAGE_ROOT/weights/clip/ViT-L-14-336px.pt" 3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02
.venv/bin/python - <<'PY'
from pathlib import Path
import hashlib, os
store=Path(os.environ['CV_STORAGE'])
p=store/'weights/clip/ViT-L-14-336px.pt'
h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert h=='3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02',h
p.with_name('.verified').write_text(h)
p=store/'weights/dinov2_vits14_pretrain.pth'
h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert h=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9',h
PY
.venv/bin/python -m pytest tests -q
.venv/bin/python -m introcv.prepare_data
touch "$STORAGE_ROOT/logs/environment.ready"
echo 'Ready. Start: bash scripts/run_all.sh'
