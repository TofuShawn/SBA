// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! sba-core — the AZNet policy/value network hand-written in burn. Weights load from
//! the PyTorch safetensors file 1:1 (names mirror `src/alphazero.py`'s state_dict),
//! with one delta: burn's Linear weight is [in, out] vs torch's [out, in], so the
//! three FC weights transpose on load. The forward mirrors AZNet.forward.
//!
//! Backend notes (burn 0.16): a plain backend always runs BN forward_inference
//! (torch .eval()), BN params are gamma/beta and stats come from RunningState.
//! The wgpu backend keeps inference pure Rust; the backend is one type alias away.

use burn::module::{Module, Param, RunningState};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation::relu;
use burn::tensor::backend::Backend;
use burn::tensor::{Shape, Tensor, TensorData};
use safetensors::SafeTensors;

#[derive(Module, Debug)]
pub struct ResBlock<B: Backend> {
    conv1: Conv2d<B>,
    bn1: BatchNorm<B, 2>,
    conv2: Conv2d<B>,
    bn2: BatchNorm<B, 2>,
}

impl<B: Backend> ResBlock<B> {
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let y = relu(self.bn1.forward(self.conv1.forward(x.clone())));
        let y = self.bn2.forward(self.conv2.forward(y));
        relu(x.add(y))
    }
}

#[derive(Module, Debug)]
pub struct AzNet<B: Backend> {
    conv_in: Conv2d<B>,
    bn_in: BatchNorm<B, 2>,
    blocks: Vec<ResBlock<B>>,
    pol_conv: Conv2d<B>,
    pol_bn: BatchNorm<B, 2>,
    pol_fc: Linear<B>,
    val_conv: Conv2d<B>,
    val_bn: BatchNorm<B, 2>,
    val_fc1: Linear<B>,
    val_fc2: Linear<B>,
}

/// A `Shape` from slice form.
pub fn shape(dims: &[usize]) -> Shape {
    Shape::from(dims.to_vec())
}

impl<B: Backend> AzNet<B> {
    pub fn new(device: &B::Device, channels: usize, blocks: usize) -> Self {
        Self {
            conv_in: Conv2dConfig::new([4, channels], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            bn_in: BatchNormConfig::new(channels).init(device),
            blocks: (0..blocks)
                .map(|_| ResBlock {
                    conv1: Conv2dConfig::new([channels, channels], [3, 3])
                        .with_padding(PaddingConfig2d::Same)
                        .init(device),
                    bn1: BatchNormConfig::new(channels).init(device),
                    conv2: Conv2dConfig::new([channels, channels], [3, 3])
                        .with_padding(PaddingConfig2d::Same)
                        .init(device),
                    bn2: BatchNormConfig::new(channels).init(device),
                })
                .collect(),
            pol_conv: Conv2dConfig::new([channels, 8], [1, 1])
                .with_padding(PaddingConfig2d::Valid)
                .init(device),
            pol_bn: BatchNormConfig::new(8).init(device),
            pol_fc: LinearConfig::new(8 * 81, 81).init(device),
            val_conv: Conv2dConfig::new([channels, 8], [1, 1])
                .with_padding(PaddingConfig2d::Valid)
                .init(device),
            val_bn: BatchNormConfig::new(8).init(device),
            val_fc1: LinearConfig::new(8 * 81, 64).init(device),
            val_fc2: LinearConfig::new(64, 1).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let mut x = relu(self.bn_in.forward(self.conv_in.forward(x)));
        for block in &self.blocks {
            x = block.forward(x);
        }
        let p = relu(self.pol_bn.forward(self.pol_conv.forward(x.clone())));
        let p = self.pol_fc.forward(p.flatten(1, 3));
        let v = relu(self.val_bn.forward(self.val_conv.forward(x)));
        let flat = v.flatten(1, 3);
        // Two N=32 matmuls instead of one N=64: the wgpu cmma matmul loses ~1e-2 on
        // N in {64, 128, 256}, breaking the 1e-5 parity; N=32 is exact.
        let w = self.val_fc1.weight.val();
        let ya = flat.clone().matmul(w.clone().slice([0..648, 0..32]));
        let yb = flat.matmul(w.slice([0..648, 32..64]));
        let y = Tensor::cat(vec![ya, yb], 1)
            + self.val_fc1.bias.as_ref().unwrap().val().unsqueeze::<2>();
        let v = self.val_fc2.forward(relu(y));
        (p, v.tanh())
    }

    /// Overwrite every parameter from a PyTorch-saved safetensors blob.
    /// Torch names map 1:1 onto the fields above; BN `running_*` stats ride
    /// through `RunningState::from_record` (eval mode uses them, exactly
    /// like torch `.eval()`).
    pub fn try_load_safetensors(&mut self, bytes: &[u8], device: &B::Device) -> Result<(), String> {
        let st = SafeTensors::deserialize(bytes).map_err(|e| format!("safetensors parse: {e}"))?;
        let get = |name: &str| -> Result<(Vec<f32>, Vec<usize>), String> {
            let view = st
                .tensor(name)
                .map_err(|_| format!("missing weight: {name}"))?;
            if view.dtype() != safetensors::Dtype::F32 {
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
            let f32s = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Ok((f32s, view.shape().to_vec()))
        };
        let t4 = |name: &str, device: &B::Device| -> Result<Tensor<B, 4>, String> {
            let (v, s) = get(name)?;
            if s.len() != 4 {
                return Err(format!("weight {name} rank {} != 4", s.len()));
            }
            Ok(Tensor::from_data(TensorData::new(v, shape(&s)), device))
        };
        let t2 = |name: &str, device: &B::Device| -> Result<Tensor<B, 2>, String> {
            let (v, s) = get(name)?;
            if s.len() != 2 {
                return Err(format!("weight {name} rank {} != 2", s.len()));
            }
            Ok(Tensor::from_data(TensorData::new(v, shape(&s)), device))
        };
        let t1 = |name: &str, device: &B::Device| -> Result<Tensor<B, 1>, String> {
            let (v, s) = get(name)?;
            if s.len() != 1 {
                return Err(format!("weight {name} rank {} != 1", s.len()));
            }
            Ok(Tensor::from_data(TensorData::new(v, shape(&s)), device))
        };
        let lin_bias =
            |name: &str, device: &B::Device| -> Result<Option<Param<Tensor<B, 1>>>, String> {
                Ok(Some(Param::from_tensor(t1(name, device)?)))
            };
        let bn = |m: &mut BatchNorm<B, 2>, p: &str, device: &B::Device| -> Result<(), String> {
            m.gamma = Param::from_tensor(t1(&format!("{p}.weight"), device)?);
            m.beta = Param::from_tensor(t1(&format!("{p}.bias"), device)?);
            m.running_mean = RunningState::from_record(Param::from_tensor(t1(
                &format!("{p}.running_mean"),
                device,
            )?));
            m.running_var = RunningState::from_record(Param::from_tensor(t1(
                &format!("{p}.running_var"),
                device,
            )?));
            Ok(())
        };

        self.conv_in.weight = Param::from_tensor(t4("conv_in.weight", device)?);
        self.conv_in.bias = Some(Param::from_tensor(t1("conv_in.bias", device)?));
        bn(&mut self.bn_in, "bn_in", device)?;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            block.conv1.weight = Param::from_tensor(t4(&format!("{p}.conv1.weight"), device)?);
            block.conv1.bias = Some(Param::from_tensor(t1(&format!("{p}.conv1.bias"), device)?));
            bn(&mut block.bn1, &format!("{p}.bn1"), device)?;
            block.conv2.weight = Param::from_tensor(t4(&format!("{p}.conv2.weight"), device)?);
            block.conv2.bias = Some(Param::from_tensor(t1(&format!("{p}.conv2.bias"), device)?));
            bn(&mut block.bn2, &format!("{p}.bn2"), device)?;
        }
        self.pol_conv.weight = Param::from_tensor(t4("pol_conv.weight", device)?);
        self.pol_conv.bias = Some(Param::from_tensor(t1("pol_conv.bias", device)?));
        bn(&mut self.pol_bn, "pol_bn", device)?;
        self.pol_fc.weight = Param::from_tensor(t2("pol_fc.weight", device)?.transpose());
        self.pol_fc.bias = lin_bias("pol_fc.bias", device)?;
        self.val_conv.weight = Param::from_tensor(t4("val_conv.weight", device)?);
        self.val_conv.bias = Some(Param::from_tensor(t1("val_conv.bias", device)?));
        bn(&mut self.val_bn, "val_bn", device)?;
        self.val_fc1.weight = Param::from_tensor(t2("val_fc1.weight", device)?.transpose());
        self.val_fc1.bias = lin_bias("val_fc1.bias", device)?;
        self.val_fc2.weight = Param::from_tensor(t2("val_fc2.weight", device)?.transpose());
        self.val_fc2.bias = lin_bias("val_fc2.bias", device)?;
        Ok(())
    }

    pub fn load_safetensors(&mut self, bytes: &[u8], device: &B::Device) {
        self.try_load_safetensors(bytes, device)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// Load the safetensors blob. On a plain (non-autodiff) backend the BN
    /// layers run in inference mode automatically — no toggle required.
    pub fn from_safetensors(bytes: &[u8], device: &B::Device) -> Self {
        let (channels, blocks) =
            infer_arch(bytes).unwrap_or_else(|e| panic!("infer_arch failed: {e}"));
        let mut model = Self::new(device, channels, blocks);
        model.load_safetensors(bytes, device);
        model
    }

    /// Serialize every parameter and BatchNorm running statistic to a
    /// PyTorch-compatible safetensors blob (transposing Linear weights back
    /// from burn's `[in, out]` to PyTorch's `[out, in]`).
    pub fn try_save_safetensors(&self) -> Result<Vec<u8>, String> {
        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::with_capacity(64);
        let push_t = |out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                      name: String,
                      dims: Vec<usize>,
                      data: TensorData|
         -> Result<(), String> {
            let vals = data
                .to_vec::<f32>()
                .map_err(|e| format!("tensor {name} f32 readback: {e:?}"))?;
            out.push((name, dims, vals));
            Ok(())
        };
        let push_conv = |out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                         prefix: &str,
                         c: &Conv2d<B>|
         -> Result<(), String> {
            let w = c.weight.val();
            let wd = w.dims().to_vec();
            push_t(out, format!("{prefix}.weight"), wd, w.into_data())?;
            if let Some(b) = &c.bias {
                let bv = b.val();
                let bd = bv.dims().to_vec();
                push_t(out, format!("{prefix}.bias"), bd, bv.into_data())?;
            }
            Ok(())
        };
        let push_bn = |out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                       prefix: &str,
                       m: &BatchNorm<B, 2>|
         -> Result<(), String> {
            let g = m.gamma.val();
            let gd = g.dims().to_vec();
            push_t(out, format!("{prefix}.weight"), gd, g.into_data())?;
            let b = m.beta.val();
            let bd = b.dims().to_vec();
            push_t(out, format!("{prefix}.bias"), bd, b.into_data())?;
            let rm = m.running_mean.value();
            let rmd = rm.dims().to_vec();
            push_t(out, format!("{prefix}.running_mean"), rmd, rm.into_data())?;
            let rv = m.running_var.value();
            let rvd = rv.dims().to_vec();
            push_t(out, format!("{prefix}.running_var"), rvd, rv.into_data())?;
            Ok(())
        };
        let push_lin = |out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                        prefix: &str,
                        l: &Linear<B>|
         -> Result<(), String> {
            let wt = l.weight.val().transpose();
            let wd = wt.dims().to_vec();
            push_t(out, format!("{prefix}.weight"), wd, wt.into_data())?;
            if let Some(b) = &l.bias {
                let bv = b.val();
                let bd = bv.dims().to_vec();
                push_t(out, format!("{prefix}.bias"), bd, bv.into_data())?;
            }
            Ok(())
        };

        push_conv(&mut owned, "conv_in", &self.conv_in)?;
        push_bn(&mut owned, "bn_in", &self.bn_in)?;
        for (i, block) in self.blocks.iter().enumerate() {
            let p = format!("blocks.{i}");
            push_conv(&mut owned, &format!("{p}.conv1"), &block.conv1)?;
            push_bn(&mut owned, &format!("{p}.bn1"), &block.bn1)?;
            push_conv(&mut owned, &format!("{p}.conv2"), &block.conv2)?;
            push_bn(&mut owned, &format!("{p}.bn2"), &block.bn2)?;
        }
        push_conv(&mut owned, "pol_conv", &self.pol_conv)?;
        push_bn(&mut owned, "pol_bn", &self.pol_bn)?;
        push_lin(&mut owned, "pol_fc", &self.pol_fc)?;
        push_conv(&mut owned, "val_conv", &self.val_conv)?;
        push_bn(&mut owned, "val_bn", &self.val_bn)?;
        push_lin(&mut owned, "val_fc1", &self.val_fc1)?;
        push_lin(&mut owned, "val_fc2", &self.val_fc2)?;

        let mut views = std::collections::HashMap::with_capacity(owned.len());
        for (name, dims, vals) in &owned {
            let view = safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                dims.clone(),
                bytemuck::cast_slice(vals),
            )
            .map_err(|e| e.to_string())?;
            views.insert(name.as_str(), view);
        }
        safetensors::serialize(views, None).map_err(|e| e.to_string())
    }
}

/// Raw f32 helper for the parity checks (alignment-safe LE decoding).
pub fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    assert!(
        bytes.len().is_multiple_of(4),
        "f32 byte slice length {} not divisible by 4",
        bytes.len()
    );
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Architecture read off the safetensors header (conv_in.weight channels, one
/// `blocks.{i}.conv1.weight` each); self-play blobs may be smaller than 128/5.
pub fn infer_arch(bytes: &[u8]) -> Result<(usize, usize), String> {
    let st = SafeTensors::deserialize(bytes).map_err(|e| e.to_string())?;
    let conv_in = st
        .tensor("conv_in.weight")
        .map_err(|_| String::from("missing tensor: conv_in.weight"))?;
    let conv_shape = conv_in.shape();
    if conv_shape.len() != 4 || conv_shape[0] == 0 {
        return Err(format!("invalid conv_in.weight shape: {conv_shape:?}"));
    }
    let channels = conv_shape[0];
    let blocks = st
        .names()
        .iter()
        .filter(|n| n.starts_with("blocks.") && n.ends_with(".conv1.weight"))
        .count();
    if blocks == 0 {
        // a conv_in + heads blob without residual blocks would load and run
        // as a silently degraded model — refuse it (genuine corruption like
        // index gaps still fails via panic -> catch_unwind -> exit 3)
        return Err(String::from(
            "blob looks like it has no residual blocks (no blocks.*.conv1.weight names)",
        ));
    }
    for i in 0..blocks {
        let name = format!("blocks.{i}.conv1.weight");
        if st.tensor(&name).is_err() {
            return Err(format!("missing residual block tensor: {name}"));
        }
    }
    Ok((channels, blocks))
}
