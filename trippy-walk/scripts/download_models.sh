#!/bin/zsh
# Download the models trippy-walk needs (~20 GB, free, from Hugging Face) into this ComfyUI checkout.
# Resumable: re-run after an interruption and it continues where it stopped.
set -u
MODELS="${0:A:h}/../../models"
H=https://huggingface.co
get() {
  local dest="$MODELS/$1" url="$H/$2"
  mkdir -p "${dest:h}"
  echo "-> $1"
  curl -fL -C - --retry 10 --retry-delay 5 --progress-bar -o "$dest" "$url" || { echo "FAILED $1"; return 1; }
}
get diffusion_models/wan2.2_ti2v_5B_fp16.safetensors \
    Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors
get vae/wan2.2_vae.safetensors \
    Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors
get text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
    Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
get checkpoints/sam3.1_multiplex_fp16.safetensors \
    Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors
echo "All models in place."
