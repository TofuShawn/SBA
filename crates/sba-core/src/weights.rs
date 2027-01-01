// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Pure-Rust weight loading for `AzNet` with static BatchNorm folding.
//!
//! The safetensors blob exported by `src/az/alphazero.py` carries the raw
//! PyTorch state_dict: every conv layer is followed by a `BatchNorm2d`
//! (`weight` = gamma, `bias` = beta, `running_mean`, `running_var`, eps = 1e-5).
//! Inference always runs in eval mode, where BN is affine per output channel:
//!
//! ```text
//! scale[o] = gamma[o] / sqrt(running_var[o] + eps)
//! w'[o, i, ky, kx] = w[o, i, ky, kx] * scale[o]
//! b'[o] = (b[o] - running_mean[o]) * scale[o] + beta[o]
//! ```
//!
//! Folding all 13 BN layers (conv_in, 2 per residual block, pol head, val
//! head) turns inference into plain `Conv(+bias/+ReLU/+residual)` and three
//! `Linear`s. Layouts below mirror PyTorch (`[out, in, kh, kw]` for conv,
//! `[out, in]` for linear) so the same folded struct feeds both the CPU
//! reference and the native Vulkan packer.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

/// `nn.BatchNorm2d` default epsilon (burn `BatchNormConfig` default too).
pub const BN_EPS: f32 = 1e-5;

/// Folded conv weights in PyTorch layout: `[out][in][kernel][kernel]`.
#[derive(Debug, Clone)]
pub struct ConvWeights {
    pub out_channels: usize,
    pub in_channels: usize,
    pub kernel: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// Unfolded `BatchNorm2d` parameters and running statistics.
#[derive(Debug, Clone)]
pub struct BnWeights {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub running_mean: Vec<f32>,
    pub running_var: Vec<f32>,
}

impl BnWeights {
    pub fn identity(channels: usize) -> Self {
        Self {
            gamma: vec![1.0; channels],
            beta: vec![0.0; channels],
            running_mean: vec![0.0; channels],
            running_var: vec![1.0; channels],
        }
    }
}

/// Folded linear weights in PyTorch layout: `[out][in]` (NOT burn's transposed `[in][out]`).
#[derive(Debug, Clone)]
pub struct LinearWeights {
    pub out_features: usize,
    pub in_features: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ResBlockWeights {
    pub conv1: ConvWeights,
    pub conv2: ConvWeights,
}

#[derive(Debug, Clone)]
pub struct RawResBlockWeights {
    pub conv1: ConvWeights,
    pub bn1: BnWeights,
    pub conv2: ConvWeights,
    pub bn2: BnWeights,
}

/// Unfolded AZNet weights (PyTorch state_dict layout) for native training and
/// in-memory BatchNorm folding into [`AzNetWeights`].
#[derive(Debug, Clone)]
pub struct RawAzNetWeights {
    pub channels: usize,
    pub blocks: usize,
    pub conv_in: ConvWeights,
    pub bn_in: BnWeights,
    pub res_blocks: Vec<RawResBlockWeights>,
    pub pol_conv: ConvWeights,
    pub pol_bn: BnWeights,
    pub pol_fc: LinearWeights,
    pub val_conv: ConvWeights,
    pub val_bn: BnWeights,
    pub val_fc1: LinearWeights,
    pub val_fc2: LinearWeights,
}

/// Fully folded AZNet for arbitrary `(channels, blocks)`.
#[derive(Debug, Clone)]
pub struct AzNetWeights {
    pub channels: usize,
    pub blocks: usize,
    pub conv_in: ConvWeights,
    pub res_blocks: Vec<ResBlockWeights>,
    pub pol_conv: ConvWeights,
    pub pol_fc: LinearWeights,
    pub val_conv: ConvWeights,
    pub val_fc1: LinearWeights,
    pub val_fc2: LinearWeights,
}

fn tensor_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
    let view = st
        .tensor(name)
        .map_err(|_| format!("missing weight: {name}"))?;
    if view.dtype() != Dtype::F32 {
        return Err(format!(
            "weight {name} has dtype {:?}, expected F32",
            view.dtype()
        ));
    }
    let data = view.data();
    if !data.len().is_multiple_of(4) {
        return Err(format!(
            "weight {name} byte length {} not divisible by 4",
            data.len()
        ));
    }
    let vals = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok((vals, view.shape().to_vec()))
}

fn expect_shape(name: &str, shape: &[usize], want: &[usize]) -> Result<(), String> {
    if shape != want {
        return Err(format!(
            "weight {name} has shape {shape:?}, expected {want:?}"
        ));
    }
    Ok(())
}

fn load_conv(st: &SafeTensors<'_>, prefix: &str) -> Result<ConvWeights, String> {
    let (weight, shape) = tensor_f32(st, &format!("{prefix}.weight"))?;
    if shape.len() != 4 || shape[2] != shape[3] {
        return Err(format!(
            "weight {prefix}.weight has invalid shape {shape:?} (expected [out, in, k, k])"
        ));
    }
    let (out_channels, in_channels, kernel) = (shape[0], shape[1], shape[2]);
    let (bias, bshape) = tensor_f32(st, &format!("{prefix}.bias"))?;
    expect_shape(&format!("{prefix}.bias"), &bshape, &[out_channels])?;
    if weight.len() != out_channels * in_channels * kernel * kernel {
        return Err(format!("weight {prefix}.weight has inconsistent length"));
    }
    Ok(ConvWeights {
        out_channels,
        in_channels,
        kernel,
        weight,
        bias,
    })
}

fn load_bn(st: &SafeTensors<'_>, prefix: &str, channels: usize) -> Result<BnWeights, String> {
    let (gamma, gshape) = tensor_f32(st, &format!("{prefix}.weight"))?;
    let (beta, bshape) = tensor_f32(st, &format!("{prefix}.bias"))?;
    let (running_mean, mshape) = tensor_f32(st, &format!("{prefix}.running_mean"))?;
    let (running_var, vshape) = tensor_f32(st, &format!("{prefix}.running_var"))?;
    let want = [channels];
    expect_shape(&format!("{prefix}.weight"), &gshape, &want)?;
    expect_shape(&format!("{prefix}.bias"), &bshape, &want)?;
    expect_shape(&format!("{prefix}.running_mean"), &mshape, &want)?;
    expect_shape(&format!("{prefix}.running_var"), &vshape, &want)?;
    Ok(BnWeights {
        gamma,
        beta,
        running_mean,
        running_var,
    })
}

/// Fold a BatchNorm2d (eval mode) into the preceding conv weights/bias.
/// `bn_*` vectors are indexed by OUTPUT channel of `conv`.
pub fn fold_conv_bn(
    conv: &ConvWeights,
    bn_gamma: &[f32],
    bn_beta: &[f32],
    bn_mean: &[f32],
    bn_var: &[f32],
) -> Result<ConvWeights, String> {
    let c_out = conv.out_channels;
    let c_in = conv.in_channels;
    let k2 = conv.kernel * conv.kernel;
    if conv.weight.len() != c_out * c_in * k2 || conv.bias.len() != c_out {
        return Err(String::from("conv weight/bias length mismatch"));
    }
    for (name, v) in [
        ("gamma", bn_gamma),
        ("beta", bn_beta),
        ("mean", bn_mean),
        ("var", bn_var),
    ] {
        if v.len() != c_out {
            return Err(format!(
                "batch norm {name} length {} != out_channels {c_out}",
                v.len()
            ));
        }
    }
    let mut weight = vec![0.0f32; conv.weight.len()];
    let mut bias = vec![0.0f32; c_out];
    for o in 0..c_out {
        if !bn_var[o].is_finite() || bn_var[o] < 0.0 {
            return Err(format!(
                "invalid batch norm var at channel {o}: {}",
                bn_var[o]
            ));
        }
        if !bn_gamma[o].is_finite() || !bn_beta[o].is_finite() || !bn_mean[o].is_finite() {
            return Err(format!("non-finite batch norm parameter at channel {o}"));
        }
        let scale = bn_gamma[o] / (bn_var[o] + BN_EPS).sqrt();
        if !scale.is_finite() {
            return Err(format!("non-finite batch norm scale at channel {o}"));
        }
        let base = o * c_in * k2;
        for idx in 0..c_in * k2 {
            let w = conv.weight[base + idx] * scale;
            if !w.is_finite() {
                return Err(format!(
                    "non-finite folded conv weight at channel {o} index {idx}"
                ));
            }
            weight[base + idx] = w;
        }
        let b = (conv.bias[o] - bn_mean[o]) * scale + bn_beta[o];
        if !b.is_finite() {
            return Err(format!("non-finite folded conv bias at channel {o}"));
        }
        bias[o] = b;
    }
    Ok(ConvWeights {
        out_channels: c_out,
        in_channels: c_in,
        kernel: conv.kernel,
        weight,
        bias,
    })
}

fn load_linear(st: &SafeTensors<'_>, prefix: &str) -> Result<LinearWeights, String> {
    let (weight, shape) = tensor_f32(st, &format!("{prefix}.weight"))?;
    if shape.len() != 2 {
        return Err(format!(
            "weight {prefix}.weight has invalid shape {shape:?} (expected [out, in])"
        ));
    }
    let (out_features, in_features) = (shape[0], shape[1]);
    let (bias, bshape) = tensor_f32(st, &format!("{prefix}.bias"))?;
    expect_shape(&format!("{prefix}.bias"), &bshape, &[out_features])?;
    if weight.len() != out_features * in_features {
        return Err(format!("weight {prefix}.weight has inconsistent length"));
    }
    Ok(LinearWeights {
        out_features,
        in_features,
        weight,
        bias,
    })
}

/// Load the unfolded PyTorch-layout `AzNet` weights from a safetensors blob.
pub fn load_unfolded(bytes: &[u8]) -> Result<RawAzNetWeights, String> {
    let st = SafeTensors::deserialize(bytes).map_err(|e| format!("safetensors parse: {e}"))?;
    let conv_in = load_conv(&st, "conv_in")?;
    let channels = conv_in.out_channels;
    if conv_in.in_channels != 4 || conv_in.kernel != 3 || conv_in.bias.len() != channels {
        return Err(format!(
            "unexpected conv_in shape: in_channels={} kernel={}",
            conv_in.in_channels, conv_in.kernel
        ));
    }
    let bn_in = load_bn(&st, "bn_in", channels)?;
    let blocks = st
        .names()
        .iter()
        .filter(|n| n.starts_with("blocks.") && n.ends_with(".conv1.weight"))
        .count();
    if blocks == 0 {
        return Err(String::from(
            "blob has no residual blocks (no blocks.*.conv1.weight names)",
        ));
    }
    let mut res_blocks = Vec::with_capacity(blocks);
    for i in 0..blocks {
        let p = format!("blocks.{i}");
        let conv1 = load_conv(&st, &format!("{p}.conv1"))?;
        let bn1 = load_bn(&st, &format!("{p}.bn1"), conv1.out_channels)?;
        let conv2 = load_conv(&st, &format!("{p}.conv2"))?;
        let bn2 = load_bn(&st, &format!("{p}.bn2"), conv2.out_channels)?;
        for (name, c) in [("conv1", &conv1), ("conv2", &conv2)] {
            if c.in_channels != channels || c.out_channels != channels || c.kernel != 3 {
                return Err(format!(
                    "block {i} {name} shape {}->{} k={} != {channels}->{channels} k=3",
                    c.in_channels, c.out_channels, c.kernel
                ));
            }
        }
        res_blocks.push(RawResBlockWeights {
            conv1,
            bn1,
            conv2,
            bn2,
        });
    }
    let pol_conv = load_conv(&st, "pol_conv")?;
    let pol_bn = load_bn(&st, "pol_bn", pol_conv.out_channels)?;
    let val_conv = load_conv(&st, "val_conv")?;
    let val_bn = load_bn(&st, "val_bn", val_conv.out_channels)?;
    for (name, c) in [("pol_conv", &pol_conv), ("val_conv", &val_conv)] {
        if c.in_channels != channels || c.out_channels != 8 || c.kernel != 1 {
            return Err(format!(
                "head {name} shape {}->{} k={} != {channels}->8 k=1",
                c.in_channels, c.out_channels, c.kernel
            ));
        }
    }
    let pol_fc = load_linear(&st, "pol_fc")?;
    let val_fc1 = load_linear(&st, "val_fc1")?;
    let val_fc2 = load_linear(&st, "val_fc2")?;
    if pol_fc.in_features != 8 * 81 || pol_fc.out_features != 81 {
        return Err(format!(
            "pol_fc shape {}->{} != 648->81",
            pol_fc.in_features, pol_fc.out_features
        ));
    }
    if val_fc1.in_features != 8 * 81 || val_fc1.out_features != 64 {
        return Err(format!(
            "val_fc1 shape {}->{} != 648->64",
            val_fc1.in_features, val_fc1.out_features
        ));
    }
    if val_fc2.in_features != 64 || val_fc2.out_features != 1 {
        return Err(format!(
            "val_fc2 shape {}->{} != 64->1",
            val_fc2.in_features, val_fc2.out_features
        ));
    }
    Ok(RawAzNetWeights {
        channels,
        blocks,
        conv_in,
        bn_in,
        res_blocks,
        pol_conv,
        pol_bn,
        pol_fc,
        val_conv,
        val_bn,
        val_fc1,
        val_fc2,
    })
}

/// Load the safetensors blob and statically fold every BatchNorm2d.
pub fn load_folded(bytes: &[u8]) -> Result<AzNetWeights, String> {
    load_unfolded(bytes)?.fold()
}

fn init_conv(cin: usize, cout: usize, kernel: usize, rng: &mut StdRng) -> ConvWeights {
    let fan_in = (cin * kernel * kernel) as f32;
    let bound = 1.0 / fan_in.sqrt();
    let weight = (0..cout * cin * kernel * kernel)
        .map(|_| rng.gen_range(-bound..bound))
        .collect();
    let bias = (0..cout).map(|_| rng.gen_range(-bound..bound)).collect();
    ConvWeights {
        out_channels: cout,
        in_channels: cin,
        kernel,
        weight,
        bias,
    }
}

fn init_linear(in_features: usize, out_features: usize, rng: &mut StdRng) -> LinearWeights {
    let bound = 1.0 / (in_features as f32).sqrt();
    let weight = (0..out_features * in_features)
        .map(|_| rng.gen_range(-bound..bound))
        .collect();
    let bias = (0..out_features)
        .map(|_| rng.gen_range(-bound..bound))
        .collect();
    LinearWeights {
        out_features,
        in_features,
        weight,
        bias,
    }
}

fn f32_slice_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

impl RawAzNetWeights {
    /// Create a freshly initialized `AZNet(9, channels, blocks)` with PyTorch's
    /// default Kaiming-uniform `Conv2d`/`Linear` bounds and identity `BatchNorm2d`.
    pub fn new_random(channels: usize, blocks: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let conv_in = init_conv(4, channels, 3, &mut rng);
        let bn_in = BnWeights::identity(channels);
        let mut res_blocks = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            res_blocks.push(RawResBlockWeights {
                conv1: init_conv(channels, channels, 3, &mut rng),
                bn1: BnWeights::identity(channels),
                conv2: init_conv(channels, channels, 3, &mut rng),
                bn2: BnWeights::identity(channels),
            });
        }
        let pol_conv = init_conv(channels, 8, 1, &mut rng);
        let pol_bn = BnWeights::identity(8);
        let pol_fc = init_linear(8 * 81, 81, &mut rng);
        let val_conv = init_conv(channels, 8, 1, &mut rng);
        let val_bn = BnWeights::identity(8);
        let val_fc1 = init_linear(8 * 81, 64, &mut rng);
        let val_fc2 = init_linear(64, 1, &mut rng);
        Self {
            channels,
            blocks,
            conv_in,
            bn_in,
            res_blocks,
            pol_conv,
            pol_bn,
            pol_fc,
            val_conv,
            val_bn,
            val_fc1,
            val_fc2,
        }
    }

    /// Fold all BatchNorm2d layers in memory so `VulkanNet::from_weights` can
    /// hot-reload without touching disk.
    pub fn fold(&self) -> Result<AzNetWeights, String> {
        let conv_in = fold_conv_bn(
            &self.conv_in,
            &self.bn_in.gamma,
            &self.bn_in.beta,
            &self.bn_in.running_mean,
            &self.bn_in.running_var,
        )?;
        let mut res_blocks = Vec::with_capacity(self.res_blocks.len());
        for b in &self.res_blocks {
            res_blocks.push(ResBlockWeights {
                conv1: fold_conv_bn(
                    &b.conv1,
                    &b.bn1.gamma,
                    &b.bn1.beta,
                    &b.bn1.running_mean,
                    &b.bn1.running_var,
                )?,
                conv2: fold_conv_bn(
                    &b.conv2,
                    &b.bn2.gamma,
                    &b.bn2.beta,
                    &b.bn2.running_mean,
                    &b.bn2.running_var,
                )?,
            });
        }
        let pol_conv = fold_conv_bn(
            &self.pol_conv,
            &self.pol_bn.gamma,
            &self.pol_bn.beta,
            &self.pol_bn.running_mean,
            &self.pol_bn.running_var,
        )?;
        let val_conv = fold_conv_bn(
            &self.val_conv,
            &self.val_bn.gamma,
            &self.val_bn.beta,
            &self.val_bn.running_mean,
            &self.val_bn.running_var,
        )?;
        Ok(AzNetWeights {
            channels: self.channels,
            blocks: self.blocks,
            conv_in,
            res_blocks,
            pol_conv,
            pol_fc: self.pol_fc.clone(),
            val_conv,
            val_fc1: self.val_fc1.clone(),
            val_fc2: self.val_fc2.clone(),
        })
    }

    /// Serialize to a PyTorch-`state_dict`-compatible `.safetensors` blob.
    pub fn save_safetensors(&self) -> Result<Vec<u8>, String> {
        let mut entries: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let push_f32 = |entries: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                        name: String,
                        shape: Vec<usize>,
                        data: &[f32]| {
            entries.push((name, Dtype::F32, shape, f32_slice_to_le_bytes(data)));
        };
        let push_conv_bn = |entries: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                            cp: &str,
                            bp: &str,
                            conv: &ConvWeights,
                            bn: &BnWeights| {
            push_f32(
                entries,
                format!("{cp}.weight"),
                vec![
                    conv.out_channels,
                    conv.in_channels,
                    conv.kernel,
                    conv.kernel,
                ],
                &conv.weight,
            );
            push_f32(
                entries,
                format!("{cp}.bias"),
                vec![conv.out_channels],
                &conv.bias,
            );
            push_f32(
                entries,
                format!("{bp}.weight"),
                vec![conv.out_channels],
                &bn.gamma,
            );
            push_f32(
                entries,
                format!("{bp}.bias"),
                vec![conv.out_channels],
                &bn.beta,
            );
            push_f32(
                entries,
                format!("{bp}.running_mean"),
                vec![conv.out_channels],
                &bn.running_mean,
            );
            push_f32(
                entries,
                format!("{bp}.running_var"),
                vec![conv.out_channels],
                &bn.running_var,
            );
            entries.push((
                format!("{bp}.num_batches_tracked"),
                Dtype::I64,
                vec![],
                0i64.to_le_bytes().to_vec(),
            ));
        };
        push_conv_bn(&mut entries, "conv_in", "bn_in", &self.conv_in, &self.bn_in);
        for (i, b) in self.res_blocks.iter().enumerate() {
            push_conv_bn(
                &mut entries,
                &format!("blocks.{i}.conv1"),
                &format!("blocks.{i}.bn1"),
                &b.conv1,
                &b.bn1,
            );
            push_conv_bn(
                &mut entries,
                &format!("blocks.{i}.conv2"),
                &format!("blocks.{i}.bn2"),
                &b.conv2,
                &b.bn2,
            );
        }
        push_conv_bn(
            &mut entries,
            "pol_conv",
            "pol_bn",
            &self.pol_conv,
            &self.pol_bn,
        );
        push_conv_bn(
            &mut entries,
            "val_conv",
            "val_bn",
            &self.val_conv,
            &self.val_bn,
        );
        for (name, lin) in [
            ("pol_fc", &self.pol_fc),
            ("val_fc1", &self.val_fc1),
            ("val_fc2", &self.val_fc2),
        ] {
            push_f32(
                &mut entries,
                format!("{name}.weight"),
                vec![lin.out_features, lin.in_features],
                &lin.weight,
            );
            push_f32(
                &mut entries,
                format!("{name}.bias"),
                vec![lin.out_features],
                &lin.bias,
            );
        }
        let views: Vec<(String, TensorView<'_>)> = entries
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                let tv = TensorView::new(*dtype, shape.clone(), bytes)
                    .map_err(|e| format!("tensor view {name}: {e}"))?;
                Ok((name.clone(), tv))
            })
            .collect::<Result<Vec<_>, String>>()?;
        safetensors::serialize(views, None).map_err(|e| format!("safetensors serialize: {e}"))
    }
}

impl AzNetWeights {
    /// Pure-Rust reference forward for verification tests (NCHW planes in,
    /// raw policy logits `[N, 81]` and tanh values `[N]` out).
    pub fn forward_batch(&self, planes: &[[f32; 324]]) -> (Vec<f32>, Vec<f32>) {
        let n = planes.len();
        let c = self.channels;
        let mut x = vec![0.0f32; n * c * 81];
        for (row, p) in planes.iter().enumerate() {
            conv2d_same_ref(
                p,
                4,
                &self.conv_in,
                c,
                &mut x[row * c * 81..(row + 1) * c * 81],
                true,
            );
        }
        let mut tmp = vec![0.0f32; n * c * 81];
        for block in &self.res_blocks {
            for row in 0..n {
                let xr = &x[row * c * 81..(row + 1) * c * 81];
                let tr = &mut tmp[row * c * 81..(row + 1) * c * 81];
                conv2d_same_ref(xr, c, &block.conv1, c, tr, true);
            }
            let mut conv2_out = vec![0.0f32; n * c * 81];
            for row in 0..n {
                let xr = &x[row * c * 81..(row + 1) * c * 81];
                let tr = &tmp[row * c * 81..(row + 1) * c * 81];
                let out = &mut conv2_out[row * c * 81..(row + 1) * c * 81];
                conv2d_same_ref(tr, c, &block.conv2, c, out, false);
                for i in 0..out.len() {
                    out[i] = (out[i] + xr[i]).max(0.0);
                }
            }
            x.copy_from_slice(&conv2_out);
        }
        let mut logits = vec![0.0f32; n * 81];
        let mut values = vec![0.0f32; n];
        let mut pol = vec![0.0f32; n * 8 * 81];
        let mut val = vec![0.0f32; n * 8 * 81];
        for row in 0..n {
            let xr = &x[row * c * 81..(row + 1) * c * 81];
            conv1x1_ref(
                xr,
                c,
                &self.pol_conv,
                &mut pol[row * 8 * 81..(row + 1) * 8 * 81],
            );
            conv1x1_ref(
                xr,
                c,
                &self.val_conv,
                &mut val[row * 8 * 81..(row + 1) * 8 * 81],
            );
        }
        let mut hidden = [0.0f32; 64];
        for row in 0..n {
            let pflat = &pol[row * 648..(row + 1) * 648];
            for o in 0..81 {
                let mut acc = self.pol_fc.bias[o];
                for k in 0..648 {
                    acc += pflat[k] * self.pol_fc.weight[o * 648 + k];
                }
                logits[row * 81 + o] = acc;
            }
            let vflat = &val[row * 648..(row + 1) * 648];
            for o in 0..64 {
                let mut acc = self.val_fc1.bias[o];
                for k in 0..648 {
                    acc += vflat[k] * self.val_fc1.weight[o * 648 + k];
                }
                hidden[o] = acc.max(0.0);
            }
            let mut acc = self.val_fc2.bias[0];
            for o in 0..64 {
                acc += hidden[o] * self.val_fc2.weight[o];
            }
            values[row] = acc.tanh();
        }
        (logits, values)
    }
}

fn conv2d_same_ref(
    input: &[f32],
    cin: usize,
    conv: &ConvWeights,
    cout: usize,
    out: &mut [f32],
    relu: bool,
) {
    let k = conv.kernel;
    let k2 = k * k;
    for oc in 0..cout {
        for y in 0..9usize {
            for x in 0..9usize {
                let mut acc = conv.bias[oc];
                for ic in 0..cin {
                    for ky in 0..k {
                        let iy = y as i32 + ky as i32 - (k as i32 / 2);
                        if !(0..9).contains(&iy) {
                            continue;
                        }
                        for kx in 0..k {
                            let ix = x as i32 + kx as i32 - (k as i32 / 2);
                            if !(0..9).contains(&ix) {
                                continue;
                            }
                            let w = conv.weight[((oc * cin + ic) * k2) + ky * k + kx];
                            let inp = input[(ic * 9 + iy as usize) * 9 + ix as usize];
                            acc += w * inp;
                        }
                    }
                }
                out[(oc * 9 + y) * 9 + x] = if relu { acc.max(0.0) } else { acc };
            }
        }
    }
}

fn conv1x1_ref(input: &[f32], cin: usize, conv: &ConvWeights, out: &mut [f32]) {
    for oc in 0..8 {
        for p in 0..81 {
            let mut acc = conv.bias[oc];
            for ic in 0..cin {
                acc += conv.weight[oc * cin + ic] * input[ic * 81 + p];
            }
            out[(oc * 81) + p] = acc.max(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = ((self.0 >> 33) & 0xffff) as f32 / 65535.0;
            v * 2.0 - 1.0
        }
    }

    fn conv_ref(
        input: &[f32],
        cin: usize,
        w: &[f32],
        b: &[f32],
        cout: usize,
        k: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; cout * 81];
        let pad = k / 2;
        for oc in 0..cout {
            for y in 0..9usize {
                for x in 0..9usize {
                    let mut acc = b[oc];
                    for ic in 0..cin {
                        for ky in 0..k {
                            let iy = y as i32 + ky as i32 - pad as i32;
                            if !(0..9).contains(&iy) {
                                continue;
                            }
                            for kx in 0..k {
                                let ix = x as i32 + kx as i32 - pad as i32;
                                if !(0..9).contains(&ix) {
                                    continue;
                                }
                                acc += w[((oc * cin + ic) * k * k) + ky * k + kx]
                                    * input[(ic * 9 + iy as usize) * 9 + ix as usize];
                            }
                        }
                    }
                    out[(oc * 9 + y) * 9 + x] = acc;
                }
            }
        }
        out
    }

    fn bn_ref(
        x: &[f32],
        c: usize,
        gamma: &[f32],
        beta: &[f32],
        mean: &[f32],
        var: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        for oc in 0..c {
            let scale = gamma[oc] / (var[oc] + BN_EPS).sqrt();
            for p in 0..81 {
                out[oc * 81 + p] = (x[oc * 81 + p] - mean[oc]) * scale + beta[oc];
            }
        }
        out
    }

    #[test]
    fn fold_matches_bn_for_one_conv() {
        let mut rng = Lcg(0x1234);
        let (cin, cout) = (6usize, 5usize);
        let k = 3usize;
        let w: Vec<f32> = (0..cout * cin * k * k).map(|_| rng.next()).collect();
        let b: Vec<f32> = (0..cout).map(|_| rng.next()).collect();
        let gamma: Vec<f32> = (0..cout).map(|_| 0.5 + rng.next().abs() * 2.0).collect();
        let beta: Vec<f32> = (0..cout).map(|_| rng.next() * 0.5).collect();
        let mean: Vec<f32> = (0..cout).map(|_| rng.next() * 0.5).collect();
        let var: Vec<f32> = (0..cout).map(|_| 0.2 + rng.next().abs() * 2.0).collect();
        let input: Vec<f32> = (0..cin * 81).map(|_| rng.next()).collect();
        let conv = ConvWeights {
            out_channels: cout,
            in_channels: cin,
            kernel: k,
            weight: w.clone(),
            bias: b.clone(),
        };
        let folded = fold_conv_bn(&conv, &gamma, &beta, &mean, &var).unwrap();
        let y_ref = bn_ref(
            &conv_ref(&input, cin, &w, &b, cout, k),
            cout,
            &gamma,
            &beta,
            &mean,
            &var,
        );
        let y_fold = conv_ref(&input, cin, &folded.weight, &folded.bias, cout, k);
        let err = y_ref
            .iter()
            .zip(&y_fold)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "fold err {err}");
    }

    struct RawNet {
        tensors: HashMap<String, Vec<f32>>,
        shapes: HashMap<String, Vec<usize>>,
        conv_shapes: HashMap<String, (usize, usize, usize)>,
    }

    impl RawNet {
        fn new() -> Self {
            Self {
                tensors: HashMap::new(),
                shapes: HashMap::new(),
                conv_shapes: HashMap::new(),
            }
        }

        fn add(&mut self, name: String, v: Vec<f32>, shape: Vec<usize>) {
            self.shapes.insert(name.clone(), shape);
            self.tensors.insert(name, v);
        }

        fn add_conv_bn(
            &mut self,
            prefix: &str,
            bn: &str,
            cin: usize,
            cout: usize,
            k: usize,
            rng: &mut Lcg,
        ) {
            let s = 1.0 / (cin * 9) as f32;
            let w: Vec<f32> = (0..cout * cin * k * k).map(|_| rng.next() * s).collect();
            let b: Vec<f32> = (0..cout).map(|_| rng.next() * 0.1).collect();
            self.add(format!("{prefix}.weight"), w, vec![cout, cin, k, k]);
            self.add(format!("{prefix}.bias"), b, vec![cout]);
            self.conv_shapes.insert(prefix.to_string(), (cin, cout, k));
            let gamma: Vec<f32> = (0..cout).map(|_| 0.5 + rng.next().abs() * 1.5).collect();
            let beta: Vec<f32> = (0..cout).map(|_| rng.next() * 0.3).collect();
            let mean: Vec<f32> = (0..cout).map(|_| rng.next() * 0.4).collect();
            let var: Vec<f32> = (0..cout).map(|_| 0.3 + rng.next().abs() * 1.7).collect();
            self.add(format!("{bn}.weight"), gamma, vec![cout]);
            self.add(format!("{bn}.bias"), beta, vec![cout]);
            self.add(format!("{bn}.running_mean"), mean, vec![cout]);
            self.add(format!("{bn}.running_var"), var, vec![cout]);
            self.add(format!("{bn}.num_batches_tracked"), vec![17.0], vec![1]);
        }

        fn serialize(&self) -> Vec<u8> {
            let names: Vec<String> = self.tensors.keys().cloned().collect();
            let blobs: Vec<Vec<u8>> = names.iter().map(|n| f32_bytes(&self.tensors[n])).collect();
            let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = names
                .iter()
                .zip(&blobs)
                .map(|(n, blob)| {
                    let sh = self.shapes[n].clone();
                    (
                        n.clone(),
                        safetensors::tensor::TensorView::new(Dtype::F32, sh, blob).unwrap(),
                    )
                })
                .collect();
            safetensors::serialize(views, None).unwrap()
        }
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn build_raw_net(channels: usize, blocks: usize, seed: u64) -> (Vec<u8>, RawNet) {
        let mut rng = Lcg(seed);
        let mut raw = RawNet::new();
        raw.add_conv_bn("conv_in", "bn_in", 4, channels, 3, &mut rng);
        for i in 0..blocks {
            raw.add_conv_bn(
                &format!("blocks.{i}.conv1"),
                &format!("blocks.{i}.bn1"),
                channels,
                channels,
                3,
                &mut rng,
            );
            raw.add_conv_bn(
                &format!("blocks.{i}.conv2"),
                &format!("blocks.{i}.bn2"),
                channels,
                channels,
                3,
                &mut rng,
            );
        }
        raw.add_conv_bn("pol_conv", "pol_bn", channels, 8, 1, &mut rng);
        raw.add_conv_bn("val_conv", "val_bn", channels, 8, 1, &mut rng);
        for (name, out, inp) in [
            ("pol_fc", 81, 648),
            ("val_fc1", 64, 648),
            ("val_fc2", 1, 64),
        ] {
            let s = 1.0 / (inp as f32).sqrt();
            raw.add(
                format!("{name}.weight"),
                (0..out * inp).map(|_| rng.next() * s).collect(),
                vec![out, inp],
            );
            raw.add(
                format!("{name}.bias"),
                (0..out).map(|_| rng.next() * 0.1).collect(),
                vec![out],
            );
        }
        let bytes = raw.serialize();
        (bytes, raw)
    }

    #[test]
    fn safetensors_load_folds_all_thirteen_layers() {
        // channels=4, blocks=5 => 1 + 10 + 2 = 13 BatchNorm layers
        let (bytes, raw) = build_raw_net(4, 5, 0xabc);
        let folded = load_folded(&bytes).unwrap();
        assert_eq!(folded.channels, 4);
        assert_eq!(folded.blocks, 5);
        assert_eq!(folded.res_blocks.len(), 5);
        // Verify folded weights actually changed from raw (BN scale != 1).
        let raw_w = &raw.tensors["conv_in.weight"];
        assert!(folded
            .conv_in
            .weight
            .iter()
            .zip(raw_w)
            .any(|(a, b)| (a - b).abs() > 1e-4));

        // End-to-end: unfolded reference (conv then BN) vs folded forward.
        let mut rng = Lcg(0xfeed);
        let batch = 2usize;
        let planes: Vec<[f32; 324]> = (0..batch)
            .map(|_| std::array::from_fn(|_| rng.next()))
            .collect();
        let (logits, values) = folded.forward_batch(&planes);

        // Build an unfolded forward from the raw tensors.
        let conv_bn = |x: &[f32], prefix: &str, bn: &str| -> Vec<f32> {
            let (cin, cout, k) = raw.conv_shapes[prefix];
            let y = conv_ref(
                x,
                cin,
                &raw.tensors[&format!("{prefix}.weight")],
                &raw.tensors[&format!("{prefix}.bias")],
                cout,
                k,
            );
            bn_ref(
                &y,
                cout,
                &raw.tensors[&format!("{bn}.weight")],
                &raw.tensors[&format!("{bn}.bias")],
                &raw.tensors[&format!("{bn}.running_mean")],
                &raw.tensors[&format!("{bn}.running_var")],
            )
        };
        let mut err_ref: f32 = 0.0;
        for row in 0..batch {
            let mut x: Vec<f32> = conv_bn(&planes[row], "conv_in", "bn_in")
                .into_iter()
                .map(|v| v.max(0.0))
                .collect();
            for i in 0..5 {
                let y: Vec<f32> =
                    conv_bn(&x, &format!("blocks.{i}.conv1"), &format!("blocks.{i}.bn1"))
                        .into_iter()
                        .map(|v| v.max(0.0))
                        .collect();
                let z = conv_bn(&y, &format!("blocks.{i}.conv2"), &format!("blocks.{i}.bn2"));
                x = x.iter().zip(&z).map(|(&a, &b)| (a + b).max(0.0)).collect();
            }
            let p = conv_bn(&x, "pol_conv", "pol_bn")
                .into_iter()
                .map(|v| v.max(0.0))
                .collect::<Vec<_>>();
            let v = conv_bn(&x, "val_conv", "val_bn")
                .into_iter()
                .map(|v| v.max(0.0))
                .collect::<Vec<_>>();
            let mut log = vec![0.0f32; 81];
            for o in 0..81 {
                let mut acc = raw.tensors["pol_fc.bias"][o];
                for k in 0..648 {
                    acc += p[k] * raw.tensors["pol_fc.weight"][o * 648 + k];
                }
                log[o] = acc;
            }
            let mut h = [0.0f32; 64];
            for o in 0..64 {
                let mut acc = raw.tensors["val_fc1.bias"][o];
                for k in 0..648 {
                    acc += v[k] * raw.tensors["val_fc1.weight"][o * 648 + k];
                }
                h[o] = acc.max(0.0);
            }
            let mut acc = raw.tensors["val_fc2.bias"][0];
            for o in 0..64 {
                acc += h[o] * raw.tensors["val_fc2.weight"][o];
            }
            let val = acc.tanh();
            err_ref = err_ref.max((val - values[row]).abs());
            for o in 0..81 {
                err_ref = err_ref.max((logits[row * 81 + o] - log[o]).abs());
            }
        }
        assert!(err_ref < 1e-5, "unfolded vs folded max_abs_err {err_ref}");
        // keep shapes map used (documents layout contract)
        assert_eq!(raw.shapes["pol_fc.weight"], vec![81, 648]);
    }

    #[test]
    fn rejects_bad_shape_blob() {
        assert!(load_folded(b"not safetensors").is_err());
    }

    #[test]
    fn raw_weights_roundtrip_and_fold_match() {
        let raw = RawAzNetWeights::new_random(16, 2, 0x5ba);
        let blob = raw.save_safetensors().unwrap();
        let reloaded = load_unfolded(&blob).unwrap();
        assert_eq!(reloaded.channels, 16);
        assert_eq!(reloaded.blocks, 2);
        assert_eq!(reloaded.conv_in.weight, raw.conv_in.weight);
        assert_eq!(reloaded.bn_in.running_var, raw.bn_in.running_var);
        assert_eq!(
            reloaded.res_blocks[1].conv2.weight,
            raw.res_blocks[1].conv2.weight
        );
        assert_eq!(reloaded.pol_fc.weight, raw.pol_fc.weight);
        assert_eq!(reloaded.val_fc2.bias, raw.val_fc2.bias);

        let folded_mem = raw.fold().unwrap();
        let folded_disk = load_folded(&blob).unwrap();
        assert_eq!(folded_mem.conv_in.weight, folded_disk.conv_in.weight);
        assert_eq!(folded_mem.conv_in.bias, folded_disk.conv_in.bias);
        assert_eq!(
            folded_mem.res_blocks[0].conv1.weight,
            folded_disk.res_blocks[0].conv1.weight
        );
        assert_eq!(folded_mem.pol_conv.bias, folded_disk.pol_conv.bias);
        assert_eq!(folded_mem.val_conv.weight, folded_disk.val_conv.weight);
    }
}
