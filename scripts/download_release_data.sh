#!/usr/bin/env bash
set -euo pipefail

# Download large binary assets from GitHub Release v7.1 into their exact repo paths
# and verify SHA-256 checksums.

REPO="rakibnuist/PI-CLAW-Hidden-CUP"
TAG="v7.1"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
WM_DST="${ROOT_DIR}/v7/kaggle_outputs_v7_1/checkpoints_v7_full_seed42/wm_data.pt"
YCB_DST="${ROOT_DIR}/data"

fetch() {
  local asset="$1"
  local out="$2"
  echo "[download] ${asset} ..."
  if command -v gh >/dev/null 2>&1; then
    gh release download "${TAG}" -R "${REPO}" -p "${asset}" -D "$(dirname "$out")" --clobber
  else
    curl -fL --retry 3 -o "$out" "${BASE_URL}/${asset}"
  fi
}

mkdir -p "$(dirname "$WM_DST")" "$YCB_DST"

fetch "SHA256SUMS.txt" "${TMP_DIR}/SHA256SUMS.txt"
fetch "wm_data_v7_1.pt" "${TMP_DIR}/wm_data_v7_1.pt"
fetch "ycbv_real_test.tar.gz" "${TMP_DIR}/ycbv_real_test.tar.gz"

echo "[verify] Checking SHA-256 checksums..."
(
  cd "$TMP_DIR"
  grep -E "  (wm_data_v7_1\.pt|ycbv_real_test\.tar\.gz)$" SHA256SUMS.txt | sha256sum -c -
)

echo "[install] Moving wm_data_v7_1.pt -> ${WM_DST}"
mv "${TMP_DIR}/wm_data_v7_1.pt" "$WM_DST"

echo "[install] Extracting ycbv_real_test.tar.gz -> ${YCB_DST}/ycbv_real/"
tar -xzf "${TMP_DIR}/ycbv_real_test.tar.gz" -C "$YCB_DST"

echo "[done] All Release ${TAG} large data assets restored and verified."
