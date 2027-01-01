#!/usr/bin/env bash
# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Regenerate the committed SPIR-V blobs from the GLSL sources. Only needed when
# editing a .comp file: the crate embeds the pinned .spv via include_bytes!, so
# building the crate itself never requires glslc / a Vulkan SDK.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p spv
for f in pack_input conv_generic head_conv1x1 head_conv1x1_c128 pol_fc val_fc \
         conv3x3_c128_splitk conv3x3_c128_reduce conv3x3_c128_coop \
         conv_in_c4_to_c128_f16 head_dual_c128_f16 \
         wino_in_c128_f16 wino_gemm_c128_coop wino_out_c128_f16 \
         train_conv_fwd train_conv_bwd_in train_conv_bwd_w train_conv_bwd_w_reduce \
         train_wino_filter train_wino_in train_wino_dy train_wino_gemm \
         train_wino_gemm_w train_wino_out train_wino_dw_out train_bias_bwd \
         train_bn_fwd train_bn_bwd \
         train_linear_fwd train_linear_bwd_in train_linear_bwd_w \
         train_loss_bwd train_grad_norm train_adamw; do
    glslc -fshader-stage=compute -O --target-env=vulkan1.1 "glsl/$f.comp" -o "spv/$f.spv"
done
glslc -fshader-stage=compute -O --target-env=vulkan1.1 -DWAVE32 \
    glsl/conv3x3_c128_coop.comp -o spv/conv3x3_c128_coop_w32.spv
glslc -fshader-stage=compute -O --target-env=vulkan1.1 -DWAVE32 \
    glsl/head_dual_c128_f16.comp -o spv/head_dual_c128_f16_w32.spv
glslc -fshader-stage=compute -O --target-env=vulkan1.1 -DWAVE32 \
    glsl/wino_gemm_c128_coop.comp -o spv/wino_gemm_c128_coop_w32.spv
glslc -fshader-stage=compute -O --target-env=vulkan1.1 \
    -DTILE_M=64 -DTILE_N=64 -DRTM=4 -DRTN=4 \
    glsl/conv3x3_c128.comp -o spv/conv3x3_c128_large.spv
glslc -fshader-stage=compute -O --target-env=vulkan1.1 \
    -DTILE_M=32 -DTILE_N=32 -DRTM=4 -DRTN=4 \
    glsl/conv3x3_c128.comp -o spv/conv3x3_c128_small.spv
echo "compiled $(ls -1 spv/*.spv | wc -l) shaders"
