#!/usr/bin/env bash
# Copyright (c) 2026 VoxNexus
# Licensed under the Apache License, Version 2.0
set -euo pipefail

LANG_CHOICE=""
VARIANT="streaming"
OUT_DIR=""
TOKEN="${HF_TOKEN:-}"
INCLUDE_VAD=0

print_usage() {
  cat <<'EOF'
Usage:
  ./scripts/download-hf-model.sh <zh|en> [--variant <streaming|offline>] [--offline] [--token <HF_TOKEN>] [--out-dir <dir>] [--with-vad]

Model Variants:
  --variant streaming  (Default) Download streaming/dual-mode MNN weights (mnn/* -> <out-dir>/)
  --variant offline    Download full-context non-streaming MNN weights (mnn-offline/* -> <out-dir>/)
  --offline            Shorthand alias for --variant offline
  --streaming          Shorthand alias for --variant streaming

Official Gated Model Repositories:
  - zh: https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1
  - en: https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1

Note:
  Model weights are gated for customer registration on Hugging Face.
  1. Open the model repository URL above in your browser and submit the
     customer registration form.
  2. Create a User Access Token (Read scope) at https://huggingface.co/settings/tokens
  3. Pass --token <HF_TOKEN> or export HF_TOKEN=<HF_TOKEN>.
EOF
}

print_gate_instructions() {
  local repo_url="$1"
  local http_code="${2:-401/403}"
  cat >&2 <<EOF

================================================================================
  Access Denied (HTTP ${http_code}) — Customer Registration Required
================================================================================
  Repository: ${repo_url}

  To download official VoxNexus-ASR quantized MNN weights:
    1. Sign in to Hugging Face and visit:
         ${repo_url}
    2. Complete and submit the Customer Registration Form on the model card to
       unlock gated access for your Hugging Face account.
    3. Generate a Read token at:
         https://huggingface.co/settings/tokens
    4. Re-run this script with your token:
         ./scripts/download-hf-model.sh ${LANG_CHOICE} --variant ${VARIANT} --token hf_xxx --out-dir "${OUT_DIR}"
================================================================================
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    zh|en)
      LANG_CHOICE="$1"
      shift
      ;;
    --variant)
      VARIANT="${2:-}"
      shift 2
      ;;
    --variant=*)
      VARIANT="${1#*=}"
      shift
      ;;
    --offline)
      VARIANT="offline"
      shift
      ;;
    --streaming)
      VARIANT="streaming"
      shift
      ;;
    --token)
      TOKEN="${2:-}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:-}"
      shift 2
      ;;
    --with-vad)
      INCLUDE_VAD=1
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument '$1'" >&2
      print_usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "${LANG_CHOICE}" ]]; then
  echo "ERROR: Please specify language ('zh' or 'en')." >&2
  print_usage >&2
  exit 1
fi

if [[ "${VARIANT}" != "streaming" && "${VARIANT}" != "offline" ]]; then
  echo "ERROR: --variant must be 'streaming' or 'offline' (got '${VARIANT}')." >&2
  print_usage >&2
  exit 1
fi

if [[ "${LANG_CHOICE}" == "zh" ]]; then
  HF_REPO="voxnexusai/VoxNexus-ASR-zh-28M-v1"
else
  HF_REPO="voxnexusai/VoxNexus-ASR-en-24M-v1"
fi
HF_URL="https://huggingface.co/${HF_REPO}"

if [[ "${VARIANT}" == "offline" ]]; then
  REMOTE_SUBDIR="mnn-offline"
  if [[ -z "${OUT_DIR}" ]]; then
    OUT_DIR="./models/VoxNexus-ASR-${LANG_CHOICE}-offline"
  fi
else
  REMOTE_SUBDIR="mnn"
  if [[ -z "${OUT_DIR}" ]]; then
    OUT_DIR="./models/VoxNexus-ASR-${LANG_CHOICE}"
  fi
fi

if [[ -z "${TOKEN}" ]]; then
  echo "WARNING: No Hugging Face token provided (--token or \$HF_TOKEN)." >&2
  print_gate_instructions "${HF_URL}" "missing-token"
  exit 2
fi

mkdir -p "${OUT_DIR}"

# Prefer curl with explicit HTTP status inspection so 401/403 always prints
# clear registration instructions, while also supporting `hf download` when requested.
if [[ "${USE_HF_CLI:-0}" == "1" ]] && command -v hf >/dev/null 2>&1; then
  echo "Downloading ${HF_REPO} (${REMOTE_SUBDIR}/) into ${OUT_DIR} via 'hf download'..."
  if ! HF_TOKEN="${TOKEN}" hf download "${HF_REPO}" \
      config.json LICENSE NOTICE README.md \
      "${REMOTE_SUBDIR}/encoder.mnn" \
      "${REMOTE_SUBDIR}/decoder.mnn" \
      "${REMOTE_SUBDIR}/joiner.mnn" \
      "${REMOTE_SUBDIR}/tokens.txt" \
      "${REMOTE_SUBDIR}/SHA256SUMS" \
      --local-dir "${OUT_DIR}" --token "${TOKEN}"; then
    print_gate_instructions "${HF_URL}" "401/403"
    exit 3
  fi
  if [[ -d "${OUT_DIR}/${REMOTE_SUBDIR}" ]]; then
    cp -f "${OUT_DIR}/${REMOTE_SUBDIR}/"* "${OUT_DIR}/"
  fi
else
  FILE_SPECS=(
    "${REMOTE_SUBDIR}/encoder.mnn:encoder.mnn"
    "${REMOTE_SUBDIR}/decoder.mnn:decoder.mnn"
    "${REMOTE_SUBDIR}/joiner.mnn:joiner.mnn"
    "${REMOTE_SUBDIR}/tokens.txt:tokens.txt"
    "${REMOTE_SUBDIR}/SHA256SUMS:SHA256SUMS"
    "config.json:config.json"
    "LICENSE:LICENSE"
    "NOTICE:NOTICE"
    "README.md:README.md"
  )

  echo "Downloading ${HF_REPO} (${REMOTE_SUBDIR}/) -> ${OUT_DIR} ..."
  for spec in "${FILE_SPECS[@]}"; do
    remote_rel="${spec%%:*}"
    local_name="${spec##*:}"
    file_url="${HF_URL}/resolve/main/${remote_rel}"
    tmp_path="${OUT_DIR}/${local_name}.part"
    http_code="$(curl -sS -L -w '%{http_code}' \
      -H "Authorization: Bearer ${TOKEN}" \
      -o "${tmp_path}" \
      "${file_url}" || echo "000")"

    if [[ "${http_code}" == "404" && "${VARIANT}" == "streaming" && "${remote_rel}" == mnn/* ]]; then
      file_url="${HF_URL}/resolve/main/${local_name}"
      http_code="$(curl -sS -L -w '%{http_code}' \
        -H "Authorization: Bearer ${TOKEN}" \
        -o "${tmp_path}" \
        "${file_url}" || echo "000")"
    fi

    if [[ "${http_code}" == "401" || "${http_code}" == "403" ]]; then
      find "${tmp_path}" -delete 2>/dev/null || true
      print_gate_instructions "${HF_URL}" "${http_code}"
      exit 3
    elif [[ "${http_code}" == "404" ]]; then
      find "${tmp_path}" -delete 2>/dev/null || true
      if [[ "${local_name}" == "SHA256SUMS" || "${local_name}" == "config.json" || "${local_name}" == "NOTICE" || "${local_name}" == "README.md" ]]; then
        echo "  [skip optional] ${local_name} (HTTP 404)"
        continue
      fi
      echo "ERROR: Required file '${remote_rel}' returned HTTP 404 from ${file_url}" >&2
      exit 4
    elif [[ "${http_code}" != "200" ]]; then
      find "${tmp_path}" -delete 2>/dev/null || true
      echo "ERROR: Failed to download ${file_url} (HTTP ${http_code})" >&2
      exit 4
    fi

    mv "${tmp_path}" "${OUT_DIR}/${local_name}"
    echo "  [ok] ${local_name}"
  done

  if [[ "${INCLUDE_VAD}" == "1" ]]; then
    VAD_URL_PRIMARY="${SILERO_VAD_MNN_URL:-https://github.com/VoxNexusAI/VoxNexus-sherpa-mnn/releases/download/v0.1.1/silero_vad.mnn}"
    VAD_URL_FALLBACK="https://github.com/VoxNexusAI/VoxNexus-sherpa-mnn/releases/download/v0.1.0/silero_vad.mnn"
    if curl -fsSL --retry 2 -o "${OUT_DIR}/silero_vad.mnn" "${VAD_URL_PRIMARY}" 2>/dev/null; then
      echo "  [ok] silero_vad.mnn"
    elif curl -fsSL --retry 2 -o "${OUT_DIR}/silero_vad.mnn" "${VAD_URL_FALLBACK}" 2>/dev/null; then
      echo "  [ok] silero_vad.mnn"
    elif command -v gh >/dev/null 2>&1 && (gh release download v0.1.1 --repo VoxNexusAI/VoxNexus-sherpa-mnn --pattern "silero_vad.mnn" --dir "${OUT_DIR}" --clobber 2>/dev/null || gh release download v0.1.0 --repo VoxNexusAI/VoxNexus-sherpa-mnn --pattern "silero_vad.mnn" --dir "${OUT_DIR}" --clobber 2>/dev/null); then
      echo "  [ok] silero_vad.mnn (via gh)"
    else
      echo "  [skip optional] silero_vad.mnn"
    fi
  fi
fi

echo ""
echo "Model (${VARIANT}) ready at: ${OUT_DIR}"
if [[ "${VARIANT}" == "offline" ]]; then
  echo "Run full-context offline ASR:"
  echo "  voxnexus-sherpa-mnn-cli --mode offline --model-dir \"${OUT_DIR}\" --wav /path/to/audio_16k.wav"
else
  echo "Run streaming ASR:"
  echo "  voxnexus-sherpa-mnn-cli --mode streaming --model-dir \"${OUT_DIR}\" --wav /path/to/audio_16k.wav"
  echo "Run offline ASR:"
  echo "  voxnexus-sherpa-mnn-cli --mode offline --model-dir \"${OUT_DIR}\" --wav /path/to/audio_16k.wav"
fi
