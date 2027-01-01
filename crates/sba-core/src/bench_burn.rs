// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Phase-A spike: inference parity + timing vs the torch baselines (DML 1.92 ms,
//! HIP 2.84 ms, CPU 27 ms per batch-256 forward). With the default features
//! (`vulkan` enabled) this drives the native Vulkan compute backend; without
//! `vulkan` it drives burn/wgpu or burn/candle (`--dump-out` / parity contract
//! is identical: softmax(policy) `[n, 81]` + tanh value `[n]` raw f32 LE).
//! Usage: bench_burn <aznet.safetensors> <spike_input.bin> [<spike_policy.bin>
//! <spike_value.bin>] [--dump-out PREFIX]. The batch size derives from the input
//! length.

const SAMPLE_BYTES: usize = 4 * 9 * 9 * 4; // one 4×9×9 f32 plane set, LE

fn usage() -> ! {
    eprintln!(
        "usage: bench_burn <safetensors> <input.bin> \
         [<policy_ref.bin> <value_ref.bin>] [--dump-out PREFIX]"
    );
    std::process::exit(2);
}

struct Args {
    weights: String,
    input: String,
    refs: Option<(String, String)>,
    dump: Option<String>,
}

fn parse_args() -> Args {
    let mut dump: Option<String> = None;
    let mut pos: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--dump-out" {
            dump = Some(args.next().unwrap_or_else(|| {
                eprintln!("--dump-out needs a PREFIX value");
                std::process::exit(2);
            }));
        } else {
            pos.push(a);
        }
    }
    let refs = match pos.len() {
        2 => None,
        4 => Some((pos[2].clone(), pos[3].clone())),
        _ => usage(),
    };
    if refs.is_none() && dump.is_none() {
        usage();
    }
    Args {
        weights: pos[0].clone(),
        input: pos[1].clone(),
        refs,
        dump,
    }
}

#[cfg(feature = "vulkan")]
fn main() {
    use sba_core::read_f32s;
    let args = parse_args();
    let t0 = std::time::Instant::now();
    let mut net =
        sba_core::vulkan::VulkanNet::from_safetensors(&std::fs::read(&args.weights).unwrap())
            .unwrap_or_else(|e| panic!("vulkan init failed: {e}"));
    println!("device: vulkan ({})", net.device_name());
    println!("weights loaded in {:?}", t0.elapsed());
    let profile = std::env::var("SBA_VK_PROFILE").is_ok();
    if profile {
        net.set_profile(true);
    }

    let raw = std::fs::read(&args.input).unwrap();
    let n = raw.len() / SAMPLE_BYTES;
    assert!(
        n > 0 && raw.len().is_multiple_of(SAMPLE_BYTES),
        "input must hold n×{SAMPLE_BYTES} f32 LE bytes ({} = {n} samples)",
        raw.len()
    );
    let input = read_f32s(&raw);

    let (p, v) = net
        .forward_flat(&input)
        .unwrap_or_else(|e| panic!("vulkan forward failed: {e}"));

    if let Some(prefix) = &args.dump {
        let mut probs = vec![0.0f32; n * 81];
        for row in 0..n {
            let logits = &p[row * 81..(row + 1) * 81];
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (i, &l) in logits.iter().enumerate() {
                let e = (l - m).exp();
                probs[row * 81 + i] = e;
                sum += e;
            }
            if sum > 0.0 {
                for x in &mut probs[row * 81..(row + 1) * 81] {
                    *x /= sum;
                }
            }
        }
        let mut pb = Vec::with_capacity(probs.len() * 4);
        for x in &probs {
            pb.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(format!("{prefix}_policy.bin"), pb).unwrap();
        let mut vb = Vec::with_capacity(v.len() * 4);
        for x in &v {
            vb.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(format!("{prefix}_value.bin"), vb).unwrap();
    }

    if let Some((policy_ref, value_ref)) = &args.refs {
        let want_p = read_f32s(&std::fs::read(policy_ref).unwrap());
        let want_v = read_f32s(&std::fs::read(value_ref).unwrap());
        assert_eq!(p.len(), want_p.len(), "policy ref length mismatch");
        assert_eq!(v.len(), want_v.len(), "value ref length mismatch");
        let err_p = p
            .iter()
            .zip(&want_p)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err_v = v
            .iter()
            .zip(&want_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("parity: policy_max_err={err_p:.2e} value_max_err={err_v:.2e}");
        for _ in 0..5 {
            let _ = net.forward_flat(&input).unwrap();
        }
        if profile {
            let mut sums: std::collections::BTreeMap<String, (f64, usize)> =
                std::collections::BTreeMap::new();
            let iters = 10;
            for _ in 0..iters {
                let _ = net.forward_flat(&input).unwrap();
                for (name, ms) in net.profile_ms() {
                    let e = sums.entry(name.clone()).or_insert((0.0, 0));
                    e.0 += *ms;
                    e.1 += 1;
                }
            }
            let total: f64 = sums.values().map(|(v, _)| *v).sum::<f64>() / iters as f64;
            for (name, (v, cnt)) in &sums {
                let ms = *v / *cnt as f64;
                println!(
                    "  profile {name:<14} {ms:8.3} ms ({:.1}%)",
                    ms / total * 100.0
                );
            }
            println!("  profile total          {total:8.3} ms");
        }
        let mut samples = Vec::with_capacity(50);
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            let s = std::time::Instant::now();
            let _ = net.forward_flat(&input).unwrap();
            samples.push(s.elapsed().as_secs_f64() * 1000.0);
        }
        let avg = t0.elapsed().as_secs_f64() / 50.0 * 1000.0;
        samples.sort_by(f64::total_cmp);
        let median = (samples[24] + samples[25]) / 2.0;
        println!("vulkan batch{n} (synced): {avg:.2} ms/batch");
        println!(
            "vulkan batch{n} stats: min={:.2} median={median:.2} max={:.2} ms",
            samples[0], samples[49]
        );
    }
}

#[cfg(all(not(feature = "vulkan"), feature = "simd"))]
fn main() {
    use sba_core::read_f32s;
    let args = parse_args();
    let t0 = std::time::Instant::now();
    let mut net =
        sba_core::cpu_simd::SimdNet::from_safetensors(&std::fs::read(&args.weights).unwrap())
            .unwrap_or_else(|e| panic!("simd init failed: {e}"));
    println!("device: cpu_simd ({})", net.device_name());
    println!("weights loaded in {:?}", t0.elapsed());
    let profile =
        std::env::var("SBA_SIMD_PROFILE").is_ok() || std::env::var("SBA_VK_PROFILE").is_ok();
    if profile {
        net.set_profile(true);
    }

    let raw = std::fs::read(&args.input).unwrap();
    let n = raw.len() / SAMPLE_BYTES;
    assert!(
        n > 0 && raw.len().is_multiple_of(SAMPLE_BYTES),
        "input must hold n×{SAMPLE_BYTES} f32 LE bytes ({} = {n} samples)",
        raw.len()
    );
    let input = read_f32s(&raw);

    let (p, v) = net
        .forward_flat(&input)
        .unwrap_or_else(|e| panic!("simd forward failed: {e}"));

    if let Some(prefix) = &args.dump {
        let mut probs = vec![0.0f32; n * 81];
        for row in 0..n {
            let logits = &p[row * 81..(row + 1) * 81];
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (i, &l) in logits.iter().enumerate() {
                let e = (l - m).exp();
                probs[row * 81 + i] = e;
                sum += e;
            }
            if sum > 0.0 {
                for x in &mut probs[row * 81..(row + 1) * 81] {
                    *x /= sum;
                }
            }
        }
        let mut pb = Vec::with_capacity(probs.len() * 4);
        for x in &probs {
            pb.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(format!("{prefix}_policy.bin"), pb).unwrap();
        let mut vb = Vec::with_capacity(v.len() * 4);
        for x in &v {
            vb.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(format!("{prefix}_value.bin"), vb).unwrap();
    }

    if let Some((policy_ref, value_ref)) = &args.refs {
        let want_p = read_f32s(&std::fs::read(policy_ref).unwrap());
        let want_v = read_f32s(&std::fs::read(value_ref).unwrap());
        assert_eq!(p.len(), want_p.len(), "policy ref length mismatch");
        assert_eq!(v.len(), want_v.len(), "value ref length mismatch");
        let err_p = p
            .iter()
            .zip(&want_p)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err_v = v
            .iter()
            .zip(&want_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("parity: policy_max_err={err_p:.2e} value_max_err={err_v:.2e}");
        for _ in 0..3 {
            let _ = net.forward_flat(&input).unwrap();
        }
        if profile {
            let mut sums: std::collections::BTreeMap<String, (f64, usize)> =
                std::collections::BTreeMap::new();
            let iters = 5;
            for _ in 0..iters {
                let _ = net.forward_flat(&input).unwrap();
                for (name, ms) in net.profile_ms() {
                    let e = sums.entry(name.clone()).or_insert((0.0, 0));
                    e.0 += *ms;
                    e.1 += 1;
                }
            }
            let total: f64 = sums.values().map(|(v, _)| *v).sum::<f64>() / iters as f64;
            for (name, (v, cnt)) in &sums {
                let ms = *v / *cnt as f64;
                println!(
                    "  profile {name:<14} {ms:8.3} ms ({:.1}%)",
                    ms / total * 100.0
                );
            }
            println!("  profile total          {total:8.3} ms");
        }
        let iters = 20usize;
        let mut samples = Vec::with_capacity(iters);
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let s = std::time::Instant::now();
            let _ = net.forward_flat(&input).unwrap();
            samples.push(s.elapsed().as_secs_f64() * 1000.0);
        }
        let avg = t0.elapsed().as_secs_f64() / iters as f64 * 1000.0;
        samples.sort_by(f64::total_cmp);
        let median = (samples[iters / 2 - 1] + samples[iters / 2]) / 2.0;
        println!("cpu_simd batch{n}: {avg:.2} ms/batch");
        println!(
            "cpu_simd batch{n} stats: min={:.2} median={median:.2} max={:.2} ms",
            samples[0],
            samples[iters - 1]
        );
    }
}

#[cfg(all(not(feature = "vulkan"), not(feature = "simd")))]
fn main() {
    use burn::tensor::{Tensor, TensorData};
    use sba_core::{default_device, infer_arch, read_f32s, shape, AzNet, DefaultBackend};
    type B = DefaultBackend;

    let args = parse_args();
    let device = default_device();
    println!("device: {device:?}");

    let t0 = std::time::Instant::now();
    let weights_bytes = std::fs::read(&args.weights).unwrap();
    let (channels, blocks) =
        infer_arch(&weights_bytes).unwrap_or_else(|e| panic!("weights load failed: {e}"));
    let mut model = AzNet::<B>::new(&device, channels, blocks);
    model.load_safetensors(&weights_bytes, &device);
    println!("weights loaded in {:?}", t0.elapsed());

    let raw = std::fs::read(&args.input).unwrap();
    let n = raw.len() / SAMPLE_BYTES;
    assert!(
        n > 0 && raw.len().is_multiple_of(SAMPLE_BYTES),
        "input must hold n×{SAMPLE_BYTES} f32 LE bytes ({} = {n} samples)",
        raw.len()
    );
    let x = Tensor::<B, 4>::from_data(
        TensorData::new(read_f32s(&raw), shape(&[n, 4, 9, 9])),
        &device,
    );

    let (p, v) = model.forward(x.clone());

    if let Some(prefix) = &args.dump {
        let probs = burn::tensor::activation::softmax(p.clone(), 1);
        std::fs::write(format!("{prefix}_policy.bin"), probs.into_data().as_bytes()).unwrap();
        std::fs::write(
            format!("{prefix}_value.bin"),
            v.clone().into_data().as_bytes(),
        )
        .unwrap();
    }

    if let Some((policy_ref, value_ref)) = &args.refs {
        let got_p = p.into_data().to_vec::<f32>().unwrap();
        let got_v = v.into_data().to_vec::<f32>().unwrap();
        let want_p = read_f32s(&std::fs::read(policy_ref).unwrap());
        let want_v = read_f32s(&std::fs::read(value_ref).unwrap());
        assert_eq!(got_p.len(), want_p.len(), "policy ref length mismatch");
        assert_eq!(got_v.len(), want_v.len(), "value ref length mismatch");
        let err_p = got_p
            .iter()
            .zip(&want_p)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err_v = got_v
            .iter()
            .zip(&want_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("parity: policy_max_err={err_p:.2e} value_max_err={err_v:.2e}");

        for _ in 0..5 {
            let (p, _) = model.forward(x.clone());
            p.into_data();
        }
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            let (p, _) = model.forward(x.clone());
            p.into_data();
        }
        println!(
            "burn/wgpu batch{n} (synced): {:.2} ms/batch",
            t0.elapsed().as_secs_f64() / 50.0 * 1000.0
        );
    }
}
