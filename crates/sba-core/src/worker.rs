// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! Batched inference worker: game threads send leaf requests over mpsc; one thread
//! owns the model, packs requests into buckets {16, 64, 256} (or a multiple of 256)
//! and flushes when a bucket fills or the 2 ms deadline expires. Padded rows are
//! split back to their requests over a reply channel. A request may carry many rows.
//! CONTRACT: replies are RAW LOGITS; softmax happens in search, never here.
//!
//! The worker is backend-agnostic: it drives any [`BatchNet`] (the burn/wgpu
//! model via [`BurnNet`], or the native Vulkan engine via `vulkan::VulkanNet`).
//! Pooling and the bucket schedule live here so every backend gets the same
//! cross-game batching; the backend itself decides whether to pad rows.

#[cfg(any(feature = "wgpu", feature = "cpu"))]
use crate::net::AzNet;
use crate::search;
#[cfg(any(feature = "wgpu", feature = "cpu"))]
use crate::shape;
#[cfg(any(feature = "wgpu", feature = "cpu"))]
use burn::tensor::backend::Backend;
#[cfg(any(feature = "wgpu", feature = "cpu"))]
use burn::tensor::{Tensor, TensorData};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Bucket sizes for padded batched inference (spec §3).
pub const BUCKETS: [usize; 3] = [16, 64, 256];

/// Largest nominal bucket; beyond it batches round up to multiples of 256.
const MAX_BUCKET: usize = BUCKETS[2];

/// Longest a partially-filled bucket is held before flushing (spec §3).
const MAX_WAIT: Duration = Duration::from_millis(2);

/// Batch counters for the exe's batch_stats events.
pub struct WorkerStats {
    pub batches: AtomicU64,
    pub real_rows: AtomicU64,
}

/// One backend reply: a raw `(logits[81], value)` row per input plane.
/// Fixed-size `[f32; 81]` avoids a separate heap allocation per row in every wave.
pub type NetRows = Vec<([f32; 81], f32)>;

/// Inference backend owned by the worker thread. One call runs one forward
/// over `planes` (in input order) and returns one raw `(logits[81], value)`
/// row per plane. Implementations decide their own row padding: [`BurnNet`]
/// pads to the {16, 64, 256} bucket schedule, while the Vulkan engine tiles
/// over the real rows (`forward_batch` takes the exact count).
pub trait BatchNet: Send + 'static {
    fn forward(&mut self, planes: &[[f32; 324]]) -> Result<NetRows, String>;

    /// Whether this backend supports two overlapping in-flight slots (0 and 1)
    /// so GPU execution overlaps with CPU MCTS tree search across game threads.
    fn supports_pipeline(&self) -> bool {
        false
    }

    fn submit_slot(&mut self, _slot: usize, _planes: &[[f32; 324]]) -> Result<(), String> {
        Err(String::from("pipeline not supported"))
    }

    fn slot_ready(&self, _slot: usize) -> bool {
        true
    }

    fn collect_slot(&mut self, _slot: usize) -> Result<NetRows, String> {
        Err(String::from("pipeline not supported"))
    }
}

/// burn-backed model (wgpu / cpu): pads `planes` to the next inference bucket
/// before the forward, matching the original worker's fixed-shape batching.
#[cfg(any(feature = "wgpu", feature = "cpu"))]
pub struct BurnNet<B: Backend> {
    model: AzNet<B>,
    device: B::Device,
}

#[cfg(any(feature = "wgpu", feature = "cpu"))]
impl<B: Backend> BurnNet<B> {
    pub fn new(model: AzNet<B>, device: B::Device) -> Self {
        Self { model, device }
    }
}

#[cfg(any(feature = "wgpu", feature = "cpu"))]
impl<B: Backend> BatchNet for BurnNet<B>
where
    AzNet<B>: Send,
    B::Device: Send,
{
    fn forward(&mut self, planes: &[[f32; 324]]) -> Result<NetRows, String> {
        let n = planes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        forward_rows(&self.model, &self.device, planes, next_bucket(n))
    }
}

struct Request {
    /// k leaf rows riding ONE channel message: `evaluate` sends k = 1; the
    /// wave search's `evaluate_batch` submits a whole wave so the worker's
    /// bucket fills in a single send (mirrors python mcts_search's one
    /// batched forward per round).
    planes: Vec<[f32; 324]>,
    reply: SyncSender<Result<NetRows, String>>,
}

/// Cloneable per-game-thread handle: sends one request to the worker and
/// waits on a per-request rendezvous channel for the reply.
#[derive(Clone)]
pub struct WorkerHandle {
    tx: Sender<Request>,
}

impl search::Evaluator for WorkerHandle {
    fn evaluate(&mut self, planes: [f32; 324]) -> Result<([f32; 81], f32), String> {
        let mut rows = self.evaluate_batch(vec![planes])?;
        if rows.len() != 1 {
            return Err(format!(
                "worker replied {} rows for a 1-row submit",
                rows.len()
            ));
        }
        // Contract: the reply row is the network's RAW logit row (no softmax).
        Ok(rows.remove(0))
    }

    /// Bulk path: ALL k rows ride one channel message into the worker's
    /// bucket (a full 256-row wave flushes immediately; a partial wave
    /// still answers within the 2 ms deadline), one padded forward, the
    /// reply split back per row in input order. RAW LOGITS contract as in
    /// evaluate — search applies softmax.
    fn evaluate_batch(&mut self, planes: Vec<[f32; 324]>) -> Result<NetRows, String> {
        if planes.is_empty() {
            return Ok(Vec::new());
        }
        let (rtx, rrx) = sync_channel(0); // rendezvous: the reply send IS the hand-off
        self.tx
            .send(Request { planes, reply: rtx })
            .map_err(|_| "worker gone")?;
        rrx.recv()
            .map_err(|_| String::from("worker dropped reply"))?
    }
}

/// Spawn the worker thread owning a burn `model`. Returns a cloneable handle
/// for the game threads plus the shared batch counters. Dropping every handle
/// shuts the worker down cleanly.
#[cfg(any(feature = "wgpu", feature = "cpu"))]
pub fn spawn<B: Backend>(model: AzNet<B>, device: B::Device) -> (WorkerHandle, Arc<WorkerStats>)
where
    AzNet<B>: Send,
    B::Device: Send,
{
    spawn_net(BurnNet::new(model, device))
}

/// Spawn the worker thread owning any [`BatchNet`] backend (the Vulkan engine
/// uses this; `spawn` is the burn convenience wrapper).
pub fn spawn_net<N: BatchNet>(net: N) -> (WorkerHandle, Arc<WorkerStats>) {
    let (tx, rx) = channel::<Request>();
    let stats = Arc::new(WorkerStats {
        batches: AtomicU64::new(0),
        real_rows: AtomicU64::new(0),
    });
    let st2 = Arc::clone(&stats);
    std::thread::Builder::new()
        .name("sba-inference".into())
        .spawn(move || worker_loop(net, rx, st2))
        .expect("spawn inference worker");
    (WorkerHandle { tx }, stats)
}

/// Single-caller direct Evaluator: owns `model` and `device` on the calling
/// thread and runs exact `planes.len()` forward passes with zero 2 ms timer
/// wait and zero 1->16 bucket padding. Used by single-stream `sba_debug`.
#[cfg(any(feature = "wgpu", feature = "cpu"))]
pub struct DirectEvaluator<B: Backend> {
    model: AzNet<B>,
    device: B::Device,
}

#[cfg(any(feature = "wgpu", feature = "cpu"))]
impl<B: Backend> DirectEvaluator<B> {
    pub fn new(model: AzNet<B>, device: B::Device) -> Self {
        Self { model, device }
    }
}

#[cfg(any(feature = "wgpu", feature = "cpu"))]
impl<B: Backend> search::Evaluator for DirectEvaluator<B> {
    fn evaluate(&mut self, planes: [f32; 324]) -> Result<([f32; 81], f32), String> {
        let mut rows = forward_rows(&self.model, &self.device, &[planes], 1)?;
        if rows.len() != 1 {
            return Err(format!("direct forward returned {} rows for 1", rows.len()));
        }
        Ok(rows.remove(0))
    }

    fn evaluate_batch(&mut self, planes: Vec<[f32; 324]>) -> Result<NetRows, String> {
        let n = planes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        forward_rows(&self.model, &self.device, &planes, n)
    }
}

/// Pack `planes` (zero-padded to `batch_rows >= planes.len()`), run one forward,
/// and return raw `(logits[81], value)` pairs for `planes.len()` real rows.
#[cfg(any(feature = "wgpu", feature = "cpu"))]
fn forward_rows<B: Backend>(
    model: &AzNet<B>,
    device: &B::Device,
    planes: &[[f32; 324]],
    batch_rows: usize,
) -> Result<NetRows, String> {
    let n_real = planes.len();
    debug_assert!(batch_rows >= n_real);
    let mut flat = vec![0.0f32; batch_rows * 324];
    for (row, p) in planes.iter().enumerate() {
        flat[row * 324..(row + 1) * 324].copy_from_slice(p);
    }
    let x = Tensor::<B, 4>::from_data(TensorData::new(flat, shape(&[batch_rows, 4, 9, 9])), device);
    // RAW LOGITS contract: no softmax here — search applies softmax after forward.
    let (logits, values) = model.forward(x);
    let logits = logits
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| format!("f32 policy logits readback failed: {e:?}"))?;
    let values = values
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| format!("f32 values readback failed: {e:?}"))?;
    if logits.len() < n_real * 81 || values.len() < n_real {
        return Err(format!(
            "model output shape mismatch: logits={}, values={}, expected at least {} rows",
            logits.len(),
            values.len(),
            n_real
        ));
    }
    Ok((0..n_real)
        .map(|row| {
            let mut arr = [0.0f32; 81];
            arr.copy_from_slice(&logits[row * 81..(row + 1) * 81]);
            (arr, values[row])
        })
        .collect())
}

/// Smallest bucket >= n; beyond the buckets, round up to a multiple of 256.
fn next_bucket(n: usize) -> usize {
    for &b in &BUCKETS {
        if n <= b {
            return b;
        }
    }
    n.div_ceil(256) * 256
}

fn worker_loop<N: BatchNet>(mut net: N, rx: Receiver<Request>, stats: Arc<WorkerStats>) {
    if net.supports_pipeline() {
        worker_loop_pipelined(net, rx, stats);
        return;
    }
    let mut pending: Vec<Request> = Vec::new();
    let mut held_rows = 0usize; // total REAL rows across pending (a bulk request carries many)
    loop {
        // Idle: block for the first request of the next batch — no busy-spin.
        // A disconnect with an empty queue means every handle is dropped and
        // nothing is owed a reply: shut down.
        while pending.is_empty() {
            match rx.recv() {
                Ok(r) => {
                    held_rows += r.planes.len();
                    pending.push(r);
                }
                Err(_) => return,
            }
        }
        // Accumulate toward the next bucket but never wait past the 2 ms deadline once
        // holding a row; a full bucket flushes at once, and queued requests survive a
        // disconnect until the queue drains.
        let deadline = Instant::now() + MAX_WAIT;
        while held_rows < MAX_BUCKET {
            if held_rows >= next_bucket(held_rows) {
                break; // bucket filled exactly — run it now
            }
            let budget = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(budget) {
                Ok(r) => {
                    held_rows += r.planes.len();
                    pending.push(r);
                }
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        run_batch(&mut net, &mut pending, &stats);
        held_rows = 0; // run_batch drained every request it was handed
    }
}

struct InFlight {
    slot: usize,
    reqs: Vec<Request>,
    counts: Vec<usize>,
    n_real: usize,
}

fn deliver_result(
    reqs: &mut Vec<Request>,
    counts: &[usize],
    n_real: usize,
    result: Result<NetRows, String>,
    stats: &WorkerStats,
) {
    let checked = match result {
        Ok(rows) if rows.len() == n_real => Ok(rows),
        Ok(rows) => Err(format!(
            "inference backend returned {} rows for {n_real} real rows",
            rows.len()
        )),
        Err(e) => Err(e),
    };
    stats.batches.fetch_add(1, Ordering::Release);
    stats.real_rows.fetch_add(n_real as u64, Ordering::Release);
    match checked {
        Ok(rows) => {
            let mut all_rows = rows.into_iter();
            for (r, &count) in reqs.drain(..).zip(counts) {
                let slice: NetRows = all_rows.by_ref().take(count).collect();
                let _ = r.reply.send(Ok(slice));
            }
        }
        Err(e) => {
            for r in reqs.drain(..) {
                let _ = r.reply.send(Err(e.clone()));
            }
        }
    }
}

fn submit_pending<N: BatchNet>(
    net: &mut N,
    slot: usize,
    pending: &mut Vec<Request>,
    planes: &mut Vec<[f32; 324]>,
    stats: &WorkerStats,
) -> Option<InFlight> {
    let n_real: usize = pending.iter().map(|r| r.planes.len()).sum();
    planes.clear();
    planes.reserve(n_real);
    let mut counts = Vec::with_capacity(pending.len());
    for r in pending.iter() {
        counts.push(r.planes.len());
        planes.extend_from_slice(&r.planes);
    }
    let mut reqs = std::mem::take(pending);
    match net.submit_slot(slot, planes) {
        Ok(()) => Some(InFlight {
            slot,
            reqs,
            counts,
            n_real,
        }),
        Err(e) => {
            deliver_result(&mut reqs, &counts, n_real, Err(e), stats);
            None
        }
    }
}

/// Double-buffered async worker loop: keeps up to two batches in flight on
/// alternating slots (0/1) so the GPU can execute batch A while game threads
/// assemble batch B on CPU, and wakes batch A's callers while batch B runs.
fn worker_loop_pipelined<N: BatchNet>(mut net: N, rx: Receiver<Request>, stats: Arc<WorkerStats>) {
    const OVERLAP_MIN_ROWS: usize = 64;
    let mut pending: Vec<Request> = Vec::new();
    let mut planes_buf: Vec<[f32; 324]> = Vec::with_capacity(MAX_BUCKET);
    let mut held_rows = 0usize;
    let mut in_flight: Option<InFlight> = None;
    let mut next_slot = 0usize;
    let mut disconnected = false;

    loop {
        if let Some(mut flight) = in_flight.take() {
            // While `flight` runs on the GPU, opportunistically collect the next
            // batch without delaying `flight`'s completion. Avoid `recv_timeout`
            // here: on Windows short timeouts quantize to the 1-15.6 ms OS timer
            // tick and stall every batch. Spin non-blocking on `try_recv` +
            // `slot_ready` for up to 2 ms before falling through to collect.
            let spin_deadline = Instant::now() + MAX_WAIT;
            while !disconnected && !net.slot_ready(flight.slot) {
                while held_rows < MAX_BUCKET {
                    match rx.try_recv() {
                        Ok(r) => {
                            held_rows += r.planes.len();
                            pending.push(r);
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }
                if held_rows >= MAX_BUCKET || Instant::now() >= spin_deadline {
                    break;
                }
                std::hint::spin_loop();
            }
            // If a sizeable batch is already ready while `flight` is still running,
            // submit it to the other slot BEFORE collecting `flight` so the GPU
            // transitions back-to-back while `flight`'s callers wake up on CPU.
            if held_rows >= OVERLAP_MIN_ROWS && !pending.is_empty() {
                let slot = flight.slot ^ 1;
                in_flight = submit_pending(&mut net, slot, &mut pending, &mut planes_buf, &stats);
                held_rows = 0;
                next_slot = slot ^ 1;
            }
            let res = net.collect_slot(flight.slot);
            deliver_result(&mut flight.reqs, &flight.counts, flight.n_real, res, &stats);
            if in_flight.is_some() {
                continue;
            }
        }

        // Idle (no batch in flight): wait for the first request, then accumulate.
        while pending.is_empty() {
            if disconnected {
                return;
            }
            match rx.recv() {
                Ok(r) => {
                    held_rows += r.planes.len();
                    pending.push(r);
                }
                Err(_) => return,
            }
        }
        let deadline = Instant::now() + MAX_WAIT;
        while !disconnected && held_rows < MAX_BUCKET {
            if held_rows >= next_bucket(held_rows) {
                break;
            }
            let budget = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(budget) {
                Ok(r) => {
                    held_rows += r.planes.len();
                    pending.push(r);
                }
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        let slot = next_slot;
        in_flight = submit_pending(&mut net, slot, &mut pending, &mut planes_buf, &stats);
        held_rows = 0;
        next_slot = slot ^ 1;
    }
}

/// Run one forward over `pending`, reply per row, count stats. A request may
/// carry many rows (the bulk wave path) — its reply carries the same rows
/// back, in order. A backend error (or a row-count mismatch) is delivered to
/// every request in this batch as `Err`; the worker stays alive for the next
/// batch rather than leaving callers blocked on a dropped reply.
fn run_batch<N: BatchNet>(net: &mut N, pending: &mut Vec<Request>, stats: &WorkerStats) {
    let n_real: usize = pending.iter().map(|r| r.planes.len()).sum(); // BEFORE the drain
    let mut planes = Vec::with_capacity(n_real);
    let mut counts = Vec::with_capacity(pending.len());
    for r in pending.iter() {
        counts.push(r.planes.len());
        planes.extend_from_slice(&r.planes);
    }
    let result = match net.forward(&planes) {
        Ok(rows) if rows.len() == n_real => Ok(rows),
        Ok(rows) => Err(format!(
            "inference backend returned {} rows for {n_real} real rows",
            rows.len()
        )),
        Err(e) => Err(e),
    };
    // Publish batch stats BEFORE waking callers via reply.send so callers
    // observing the reply always see the completed batch and row counts.
    stats.batches.fetch_add(1, Ordering::Release);
    stats.real_rows.fetch_add(n_real as u64, Ordering::Release);
    match result {
        Ok(rows) => {
            let mut all_rows = rows.into_iter();
            for (r, count) in pending.drain(..).zip(counts) {
                let rows: NetRows = all_rows.by_ref().take(count).collect();
                // A requester that died before recv makes this send fail — nothing to
                // do; the worker must keep serving the rest regardless.
                let _ = r.reply.send(Ok(rows));
            }
        }
        Err(e) => {
            for r in pending.drain(..) {
                let _ = r.reply.send(Err(e.clone()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(feature = "wgpu", feature = "cpu"))]
    mod burn_tests {
        use super::*;
        use crate::net::AzNet;
        use crate::{default_device, DefaultBackend};

        #[test]
        fn replies_match_direct_forward() {
            type B = DefaultBackend;
            let device = default_device();
            let model = AzNet::<B>::new(&device, 8, 1); // small random net
            let (mut handle, _stats) = spawn(model.clone(), device.clone());
            // Direct single-row forward for comparison. RAW LOGITS on both sides:
            // the worker replies with the network's raw logit row (no softmax) —
            // search applies softmax81 to the evaluator's return itself.
            let direct = |planes: [f32; 324]| -> (Vec<f32>, f32) {
                let x = Tensor::<B, 4>::from_data(
                    TensorData::new(planes.to_vec(), shape(&[1, 4, 9, 9])),
                    &device,
                );
                let (p, v) = model.forward(x);
                (
                    p.into_data().to_vec::<f32>().unwrap(),
                    v.into_data().to_vec::<f32>().unwrap()[0],
                )
            };
            let mut planes = [0.0f32; 324];
            planes[0] = 1.0;
            planes[100] = 0.7;
            planes[323] = 0.2;
            let (wp, wv) = search::Evaluator::evaluate(&mut handle, planes).unwrap();
            let (dp, dv) = direct(planes);
            let err = wp
                .iter()
                .zip(&dp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-5, "policy err {err}");
            assert!((wv - dv).abs() < 1e-5);
        }

        #[test]
        fn concurrent_requests_all_answered() {
            type B = DefaultBackend;
            let device = default_device();
            let model = AzNet::<B>::new(&device, 8, 1);
            let (handle, stats) = spawn(model, device);
            std::thread::scope(|s| {
                for t in 0..4u64 {
                    let mut h = handle.clone();
                    s.spawn(move || {
                        for i in 0..75u64 {
                            let seed = t * 1000 + i;
                            let planes = std::array::from_fn(|j| {
                                ((seed * 31 + j as u64) % 97) as f32 / 97.0
                            });
                            let (p, v) = search::Evaluator::evaluate(&mut h, planes).unwrap();
                            assert_eq!(p.len(), 81);
                            assert!((-1.0..=1.0).contains(&v));
                        }
                    });
                }
            });
            assert!(stats.real_rows.load(Ordering::Acquire) >= 300);
            assert!(stats.batches.load(Ordering::Acquire) >= 2);
        }

        #[test]
        fn bulk_wave_is_one_message_one_forward() {
            // The wave search's submit shape: a full-bucket bulk (256 rows) rides
            // ONE channel message and runs ONE padded forward — no bucket
            // splitting, no deadline wait — and the replies align per row with
            // the direct single-row forwards (RAW LOGITS on both sides).
            type B = DefaultBackend;
            let device = default_device();
            let model = AzNet::<B>::new(&device, 8, 1);
            let (mut handle, stats) = spawn(model.clone(), device.clone());
            let planes: Vec<[f32; 324]> = (0..256u32)
                .map(|i| std::array::from_fn(|j| ((i * 31 + j as u32) % 97) as f32 / 97.0))
                .collect();
            let rows = search::Evaluator::evaluate_batch(&mut handle, planes.clone()).unwrap();
            assert_eq!(rows.len(), 256);
            assert_eq!(stats.batches.load(Ordering::Acquire), 1);
            assert_eq!(stats.real_rows.load(Ordering::Acquire), 256);
            for i in [0usize, 1, 127, 255] {
                let x = Tensor::<B, 4>::from_data(
                    TensorData::new(planes[i].to_vec(), shape(&[1, 4, 9, 9])),
                    &device,
                );
                let (p, v) = model.forward(x);
                let (dp, dv) = (
                    p.into_data().to_vec::<f32>().unwrap(),
                    v.into_data().to_vec::<f32>().unwrap()[0],
                );
                let err = rows[i]
                    .0
                    .iter()
                    .zip(&dp)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-5, "row {i} policy err {err}");
                assert!((rows[i].1 - dv).abs() < 1e-5);
            }
        }

        #[test]
        fn bulk_subbucket_stays_one_forward() {
            // A partial wave (100 rows < the 256 bucket) still rides ONE message
            // and lands in exactly ONE padded forward after the deadline — the
            // bucket logic counts ROWS now, not requests.
            type B = DefaultBackend;
            let device = default_device();
            let model = AzNet::<B>::new(&device, 8, 1);
            let (mut handle, stats) = spawn(model, device);
            let planes: Vec<[f32; 324]> = (0..100u32)
                .map(|i| std::array::from_fn(|j| ((i * 17 + j as u32) % 89) as f32 / 89.0))
                .collect();
            let rows = search::Evaluator::evaluate_batch(&mut handle, planes).unwrap();
            assert_eq!(rows.len(), 100);
            assert_eq!(stats.batches.load(Ordering::Acquire), 1);
            assert_eq!(stats.real_rows.load(Ordering::Acquire), 100);
        }

        #[test]
        fn direct_evaluator_matches_forward_single_and_batch() {
            type B = DefaultBackend;
            let device = default_device();
            let model = AzNet::<B>::new(&device, 8, 1);
            let mut direct = DirectEvaluator::new(model.clone(), device.clone());
            let planes: Vec<[f32; 324]> = (0..5u32)
                .map(|i| std::array::from_fn(|j| ((i * 29 + j as u32) % 83) as f32 / 83.0))
                .collect();

            let (sp, sv) = search::Evaluator::evaluate(&mut direct, planes[0]).unwrap();
            let batch = search::Evaluator::evaluate_batch(&mut direct, planes.clone()).unwrap();
            assert_eq!(batch.len(), 5);
            for (i, row) in batch.iter().enumerate() {
                let x = Tensor::<B, 4>::from_data(
                    TensorData::new(planes[i].to_vec(), shape(&[1, 4, 9, 9])),
                    &device,
                );
                let (p, v) = model.forward(x);
                let (dp, dv) = (
                    p.into_data().to_vec::<f32>().unwrap(),
                    v.into_data().to_vec::<f32>().unwrap()[0],
                );
                let err = row
                    .0
                    .iter()
                    .zip(&dp)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-5, "row {i} err {err}");
                assert!((row.1 - dv).abs() < 1e-5);
            }
            // single-row evaluate() vs exact 1-row forward matches to 1e-5
            let err_single = sp
                .iter()
                .zip(&batch[0].0)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_single < 1e-5, "single vs batch[0] err {err_single}");
            assert!((sv - batch[0].1).abs() < 1e-5);
        }
    }

    /// Scripted backend that echoes its input rows: the logits are the first
    /// plane value repeated, the value is the second plane value. Lets the
    /// tests observe exactly which rows reach the backend.
    struct EchoNet;
    impl BatchNet for EchoNet {
        fn forward(&mut self, planes: &[[f32; 324]]) -> Result<NetRows, String> {
            Ok(planes.iter().map(|p| ([p[0]; 81], p[1])).collect())
        }
    }

    struct FailingNet;
    impl BatchNet for FailingNet {
        fn forward(&mut self, _planes: &[[f32; 324]]) -> Result<NetRows, String> {
            Err(String::from("backend exploded"))
        }
    }

    #[test]
    fn spawn_net_delivers_exact_rows_to_any_backend() {
        // No bucket padding is added before the backend sees the rows: a
        // 3-row bulk arrives as exactly 3 rows, in order, and each reply row
        // lands back on its own caller.
        let (mut handle, stats) = spawn_net(EchoNet);
        let planes: Vec<[f32; 324]> = (0..3u32)
            .map(|i| {
                let mut p = [0.0f32; 324];
                p[0] = i as f32;
                p[1] = 10.0 + i as f32;
                p
            })
            .collect();
        let rows = search::Evaluator::evaluate_batch(&mut handle, planes).unwrap();
        assert_eq!(rows.len(), 3);
        for (i, (logits, value)) in rows.iter().enumerate() {
            assert_eq!(logits.len(), 81);
            assert!(logits.iter().all(|&x| x == i as f32));
            assert_eq!(*value, 10.0 + i as f32);
        }
        assert_eq!(stats.real_rows.load(Ordering::Acquire), 3);
    }

    #[test]
    fn backend_error_reaches_every_caller_and_worker_keeps_serving() {
        let (mut handle, _stats) = spawn_net(FailingNet);
        let planes = vec![[0.0f32; 324]; 2];
        for _ in 0..2 {
            let err = search::Evaluator::evaluate_batch(&mut handle, planes.clone())
                .expect_err("backend failure must surface as Err, not a hang");
            assert!(err.contains("backend exploded"), "unexpected error: {err}");
        }
    }

    struct PipelinedEchoNet {
        slots: [Option<NetRows>; 2],
    }

    impl PipelinedEchoNet {
        fn new() -> Self {
            Self {
                slots: [None, None],
            }
        }
    }

    impl BatchNet for PipelinedEchoNet {
        fn forward(&mut self, planes: &[[f32; 324]]) -> Result<NetRows, String> {
            Ok(planes.iter().map(|p| ([p[0]; 81], p[1])).collect())
        }

        fn supports_pipeline(&self) -> bool {
            true
        }

        fn submit_slot(&mut self, slot: usize, planes: &[[f32; 324]]) -> Result<(), String> {
            assert!(slot < 2, "invalid slot {slot}");
            assert!(self.slots[slot].is_none(), "slot {slot} overwritten");
            self.slots[slot] = Some(self.forward(planes)?);
            Ok(())
        }

        fn slot_ready(&self, slot: usize) -> bool {
            self.slots[slot].is_some()
        }

        fn collect_slot(&mut self, slot: usize) -> Result<NetRows, String> {
            self.slots[slot]
                .take()
                .ok_or_else(|| format!("slot {slot} empty"))
        }
    }

    #[test]
    fn pipelined_backend_delivers_exact_rows_across_callers() {
        let (handle, stats) = spawn_net(PipelinedEchoNet::new());
        let mut threads = Vec::new();
        for t in 0..4u32 {
            let mut h = handle.clone();
            threads.push(std::thread::spawn(move || {
                let planes: Vec<[f32; 324]> = (0..64u32)
                    .map(|i| {
                        let mut p = [0.0f32; 324];
                        p[0] = (t * 100 + i) as f32;
                        p[1] = t as f32 + 0.5;
                        p
                    })
                    .collect();
                let rows = search::Evaluator::evaluate_batch(&mut h, planes).unwrap();
                assert_eq!(rows.len(), 64);
                for (i, (logits, value)) in rows.iter().enumerate() {
                    let expected = (t * 100 + i as u32) as f32;
                    assert!(logits.iter().all(|&x| x == expected));
                    assert_eq!(*value, t as f32 + 0.5);
                }
            }));
        }
        drop(handle);
        for th in threads {
            th.join().unwrap();
        }
        assert_eq!(stats.real_rows.load(Ordering::Acquire), 256);
    }

    #[test]
    fn next_bucket_rounds_up() {
        // first bucket >= n; beyond 256, round up to a multiple of 256
        assert_eq!(next_bucket(0), 16);
        assert_eq!(next_bucket(1), 16);
        assert_eq!(next_bucket(15), 16);
        assert_eq!(next_bucket(16), 16);
        assert_eq!(next_bucket(17), 64);
        assert_eq!(next_bucket(64), 64);
        assert_eq!(next_bucket(65), 256);
        assert_eq!(next_bucket(256), 256);
        assert_eq!(next_bucket(257), 512);
        assert_eq!(next_bucket(300), 512);
    }
}
