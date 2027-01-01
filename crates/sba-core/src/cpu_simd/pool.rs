// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! 64-byte aligned f32 buffer and spin-park worker pool for [super::SimdNet].

use super::ALIGN;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

// ---------------------------------------------------------------------------
// 64-byte aligned f32 buffer (zero cache-line splits for AVX2/AVX-512/NEON)
// ---------------------------------------------------------------------------

pub(super) struct AlignedVec {
    pub(super) ptr: NonNull<f32>,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedVec` exclusively owns its heap allocation, just like `Vec<f32>`.
unsafe impl Send for AlignedVec {}
unsafe impl Sync for AlignedVec {}

impl AlignedVec {
    pub(super) fn checked_len(dimensions: &[usize]) -> Option<usize> {
        let len = dimensions
            .iter()
            .try_fold(1usize, |len, &dim| len.checked_mul(dim))?;
        Self::layout(len)?;
        Some(len)
    }

    pub(super) fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
        }
    }

    pub(super) fn zeroed(len: usize) -> Self {
        let mut v = Self::new();
        v.resize_zeroed(len);
        v
    }

    pub(super) fn resize_zeroed(&mut self, new_len: usize) {
        if new_len <= self.cap {
            if new_len > 0 {
                // SAFETY: `new_len <= self.cap` and `self.ptr` is valid for `self.cap` f32s.
                unsafe {
                    std::ptr::write_bytes(self.ptr.as_ptr(), 0, new_len);
                }
            }
            self.len = new_len;
            return;
        }
        let cap = new_len
            .checked_add(15)
            .expect("aligned f32 buffer capacity overflow")
            / 16
            * 16;
        let layout = Self::layout(cap).expect("aligned f32 buffer layout overflow");
        self.dealloc_buf();
        // SAFETY: `cap > 0` and `ALIGN` is a power of two >= align_of::<f32>().
        let raw = unsafe { alloc_zeroed(layout) as *mut f32 };
        let Some(ptr) = NonNull::new(raw) else {
            std::alloc::handle_alloc_error(layout);
        };
        self.ptr = ptr;
        self.len = new_len;
        self.cap = cap;
    }

    pub(super) fn ensure_len(&mut self, new_len: usize) {
        if new_len <= self.cap {
            self.len = new_len;
            return;
        }
        self.resize_zeroed(new_len);
    }

    #[inline]
    pub(super) fn layout(cap: usize) -> Option<Layout> {
        let bytes = cap.checked_mul(std::mem::size_of::<f32>())?;
        Layout::from_size_align(bytes, ALIGN).ok()
    }

    pub(super) fn dealloc_buf(&mut self) {
        if self.cap > 0 {
            let layout = Self::layout(self.cap).expect("allocated buffer layout remains valid");
            // SAFETY: `self.ptr` was allocated with `Self::layout(self.cap)`.
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
            self.ptr = NonNull::dangling();
            self.cap = 0;
            self.len = 0;
        }
    }
}

impl Drop for AlignedVec {
    fn drop(&mut self) {
        self.dealloc_buf();
    }
}

impl Deref for AlignedVec {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is valid for `self.len` initialized f32s.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl DerefMut for AlignedVec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` is uniquely owned and valid for `self.len` f32s.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency spin-park ThreadPool
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct TaskDesc {
    func: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    active_threads: usize,
}

// SAFETY: `parallel_for` blocks until all workers finish the task before
// returning, guaranteeing `ctx` outlives every worker invocation.
unsafe impl Send for TaskDesc {}

struct WorkerGate {
    epoch: AtomicU64,
    mu: Mutex<u64>,
    cv: Condvar,
}

struct PoolShared {
    task: UnsafeCell<Option<TaskDesc>>,
    gates: Vec<WorkerGate>,
    done_mu: Mutex<()>,
    cv_done: Condvar,
    remaining: AtomicUsize,
    shutdown: AtomicBool,
}

// SAFETY: `task` is written exclusively by the coordinator before releasing each
// active worker's `WorkerGate::epoch`, and read only by woken workers before
// decrementing `remaining` to 0.
unsafe impl Sync for PoolShared {}

pub(super) struct ThreadPool {
    shared: Arc<PoolShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    num_threads: usize,
}

impl ThreadPool {
    pub(super) fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let gates = (1..num_threads)
            .map(|_| WorkerGate {
                epoch: AtomicU64::new(0),
                mu: Mutex::new(0),
                cv: Condvar::new(),
            })
            .collect();
        let shared = Arc::new(PoolShared {
            task: UnsafeCell::new(None),
            gates,
            done_mu: Mutex::new(()),
            cv_done: Condvar::new(),
            remaining: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(num_threads - 1);
        for tid in 1..num_threads {
            let s = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("sba-simd-{tid}"))
                .spawn(move || Self::worker_loop(s, tid))
                .expect("spawn simd worker thread");
            workers.push(handle);
        }
        Self {
            shared,
            workers,
            num_threads,
        }
    }

    fn worker_loop(shared: Arc<PoolShared>, tid: usize) {
        let gate = &shared.gates[tid - 1];
        let mut my_epoch = 0u64;
        loop {
            // Short spin before entering kernel wait keeps back-to-back layer
            // dispatch latency under ~1 us while idling at 0% CPU between waves.
            let mut next_epoch = my_epoch;
            for _ in 0..1024 {
                let cur = gate.epoch.load(Ordering::Acquire);
                if cur != my_epoch || shared.shutdown.load(Ordering::Acquire) {
                    next_epoch = cur;
                    break;
                }
                std::hint::spin_loop();
            }
            if next_epoch == my_epoch {
                let mut g = gate.mu.lock().unwrap();
                while *g == my_epoch && !shared.shutdown.load(Ordering::Acquire) {
                    g = gate.cv.wait(g).unwrap();
                }
                next_epoch = *g;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            my_epoch = next_epoch;
            // SAFETY: `gate.epoch` Acquire pairs with coordinator's Release after
            // writing `task`; coordinator waits for `remaining == 0` before returning.
            let task = unsafe { *shared.task.get() };
            if let Some(t) = task {
                unsafe {
                    (t.func)(t.ctx, tid, t.active_threads);
                }
            }
            if shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = shared.done_mu.lock().unwrap();
                shared.cv_done.notify_one();
            }
        }
    }

    #[inline]
    pub(super) fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Execute `f(tid, active_threads)` concurrently on `active_threads` threads
    /// (including the calling thread as `tid = 0`) and wait until all finish.
    pub(super) fn parallel_for<F: Fn(usize, usize) + Sync>(&self, max_useful: usize, f: F) {
        let active = max_useful.clamp(1, self.num_threads);
        if active == 1 || self.workers.is_empty() {
            f(0, 1);
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            active: usize,
        ) {
            let func = &*(ctx as *const F);
            func(tid, active);
        }

        let wake_workers = active - 1;
        // SAFETY: No workers are running until their per-worker gate epoch is bumped below.
        unsafe {
            *self.shared.task.get() = Some(TaskDesc {
                func: trampoline::<F>,
                ctx: (&f as *const F) as *const (),
                active_threads: active,
            });
        }
        self.shared.remaining.store(wake_workers, Ordering::Release);
        for gate in &self.shared.gates[..wake_workers] {
            let mut g = gate.mu.lock().unwrap();
            *g = g.wrapping_add(1);
            gate.epoch.store(*g, Ordering::Release);
            gate.cv.notify_one();
        }

        // Calling thread executes slice 0 immediately.
        f(0, active);

        // Spin briefly, then park until all woken background workers complete.
        for _ in 0..512 {
            if self.shared.remaining.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut guard = self.shared.done_mu.lock().unwrap();
        while self.shared.remaining.load(Ordering::Acquire) > 0 {
            guard = self.shared.cv_done.wait(guard).unwrap();
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        for gate in &self.shared.gates {
            let mut g = gate.mu.lock().unwrap();
            *g = g.wrapping_add(1);
            gate.epoch.store(*g, Ordering::Release);
            gate.cv.notify_one();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
