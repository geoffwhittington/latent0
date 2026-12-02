//! Exact GPU backend (WGSL via wgpu: Vulkan, Metal, DX12) for the 16-bit per-row share kernel
//! `y = W·s mod p`, p = 2^61 − 1.
//!
//! WGSL has no 64-bit integers, and f64 is optional and slow on most GPUs. Exactness is kept
//! with f32 FMAs on small integers:
//! - each 61-bit share element is split (on the host) into eight 8-bit limbs, sent as f32;
//! - each i16 weight is split in the shader into an unsigned low byte `wl ∈ [0,255]` and a
//!   signed high byte `wh ∈ [-128,127]` (w = 256·wh + wl);
//! - a thread owns one row and one segment of ≤ 256 columns and accumulates `wl·limb` and
//!   `wh·limb` in f32. Each product is < 2^16 in magnitude and a segment adds ≤ 256 of them,
//!   so every partial sum is an integer < 2^24 and therefore exact in f32 (no rounding ever
//!   happens; see `SEG_PAIRS`);
//! - the two halves are regrouped by power of two: group g (weight 2^(8g), g = 0..8) is
//!   `L_g + H_(g−1)`, < 2^25, written as i32 per segment;
//! - a second pass sums the segments of each output in emulated 64-bit (u32 pairs);
//! - the host folds `Σ_g V_g·2^(8g) mod p`.
//!
//! The result is bit-identical to the CPU kernel (tests compare every output). The GPU sees
//! exactly what the worker CPU sees — public weights and one share — so it adds no party to
//! the trust model; device memory belongs to the worker's trust domain. Party outputs remain
//! Freivalds-checked by the client, so a faulty device is caught, not trusted.

pub mod phase14_accel;
pub mod phase14_planner;
pub mod phase15_gpu_fhe;
pub mod phase18_hw_adaptive;

use anyhow::{Context, Result, ensure};
use latent0_field::{add, mul, reduce_i128};
use latent0_kernel::{Accel, QMatrix};
use std::sync::Mutex;
use std::time::Instant;
use wgpu::util::DeviceExt;

/// column pairs per thread segment: 2·128 = 256 products per accumulator.
/// Bound: 256 · 255 · 255 = 16 646 400 < 2^24 (largest f32 range of exact integers).
const SEG_PAIRS: u32 = 128;
/// tokens per thread
const TB: u32 = 4;
const WG: u32 = 64;
/// groups of equal power of two per output (2^0 … 2^64)
const G: usize = 9;
/// sanity bound on columns (segments are summed in 64-bit, so this is not an exactness limit)
pub const MAX_COLS: usize = 1 << 22;
/// Below this many weights·tokens per submission the CPU kernel is faster than a GPU round
/// trip (measured on Intel HD 630: ~1 ms per submission). Override: `LATENT0_GPU_MIN_WORK`.
pub const DEFAULT_MIN_WORK: usize = 4_000_000;

fn main_shader() -> String {
    let mut decl = String::new();
    let mut body = String::new();
    let mut tail = String::new();
    for t in 0..TB {
        decl += &format!("  var l{t}a = vec4<f32>(0.0); var l{t}b = vec4<f32>(0.0); var h{t}a = vec4<f32>(0.0); var h{t}b = vec4<f32>(0.0);\n");
        body += &format!(
            "    if (t0 + {t}u < P.n) {{
      let b = ((t0 + {t}u) * P.cols2 + k) * 4u;
      let a0 = s[b]; let a1 = s[b + 1u]; let c0 = s[b + 2u]; let c1 = s[b + 3u];
      l{t}a = fma(vec4<f32>(wl1), c0, fma(vec4<f32>(wl0), a0, l{t}a));
      l{t}b = fma(vec4<f32>(wl1), c1, fma(vec4<f32>(wl0), a1, l{t}b));
      h{t}a = fma(vec4<f32>(wh1), c0, fma(vec4<f32>(wh0), a0, h{t}a));
      h{t}b = fma(vec4<f32>(wh1), c1, fma(vec4<f32>(wh0), a1, h{t}b));
    }}
"
        );
        tail += &format!(
            "  if (t0 + {t}u < P.n) {{
    let o = (((t0 + {t}u) * P.rows_total + P.row_off + r) * P.segs + seg) * 9u;
    part[o] = i32(l{t}a.x);
    part[o + 1u] = i32(l{t}a.y) + i32(h{t}a.x);
    part[o + 2u] = i32(l{t}a.z) + i32(h{t}a.y);
    part[o + 3u] = i32(l{t}a.w) + i32(h{t}a.z);
    part[o + 4u] = i32(l{t}b.x) + i32(h{t}a.w);
    part[o + 5u] = i32(l{t}b.y) + i32(h{t}b.x);
    part[o + 6u] = i32(l{t}b.z) + i32(h{t}b.y);
    part[o + 7u] = i32(l{t}b.w) + i32(h{t}b.z);
    part[o + 8u] = i32(h{t}b.w);
  }}
"
        );
    }
    format!(
        "struct Params {{ rows: u32, cols2: u32, n: u32, segs: u32, rows_total: u32, row_off: u32, _a: u32, _b: u32 }}
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> part: array<i32>;
@group(0) @binding(3) var<uniform> P: Params;

@compute @workgroup_size({WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  let r = gid.x;
  let seg = gid.y;
  let t0 = gid.z * {TB}u;
  if (r >= P.rows) {{ return; }}
  let k0 = seg * {SEG_PAIRS}u;
  let k1 = min(k0 + {SEG_PAIRS}u, P.cols2);
{decl}  for (var k = k0; k < k1; k++) {{
    let wv = w[k * P.rows + r];
    let wl0 = f32(wv & 255u);
    let wh0 = f32(bitcast<i32>(wv << 16u) >> 24u);
    let wl1 = f32((wv >> 16u) & 255u);
    let wh1 = f32(bitcast<i32>(wv) >> 24u);
{body}  }}
{tail}}}
"
    )
}

fn reduce_shader() -> String {
    format!(
        "struct Params {{ total: u32, segs: u32, _a: u32, _b: u32 }}
@group(0) @binding(0) var<storage, read> part: array<i32>;
@group(0) @binding(1) var<storage, read_write> o: array<vec2<u32>>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size({WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  let i = gid.x + gid.y * 65535u * {WG}u;
  if (i >= P.total) {{ return; }}
  for (var g = 0u; g < 9u; g++) {{
    var lo = 0u;
    var hi = 0u;
    for (var sg = 0u; sg < P.segs; sg++) {{
      let v = part[(i * P.segs + sg) * 9u + g];
      let x = bitcast<u32>(v);
      let nlo = lo + x;
      hi = hi + select(0u, 0xffffffffu, v < 0) + select(0u, 1u, nlo < lo);
      lo = nlo;
    }}
    o[i * 9u + g] = vec2<u32>(lo, hi);
  }}
}}
"
    )
}

fn ring32_shader() -> String {
    let mut decl = String::new();
    let mut body = String::new();
    let mut tail = String::new();
    for t in 0..TB {
        decl += &format!("  var a{t} = 0u;\n");
        body += &format!(
            "    if (t0 + {t}u < P.n) {{
      let b = (t0 + {t}u) * P.cols_pad + k * 2u;
      a{t} = a{t} + w0 * s[b] + w1 * s[b + 1u];
    }}
"
        );
        tail += &format!(
            "  if (t0 + {t}u < P.n) {{
    out[(t0 + {t}u) * P.rows_total + P.row_off + r] = a{t};
  }}
"
        );
    }
    format!(
        "struct Params {{ rows: u32, cols2: u32, cols_pad: u32, n: u32, rows_total: u32, row_off: u32, _a: u32, _b: u32 }}
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> s: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<uniform> P: Params;

@compute @workgroup_size({WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  let r = gid.x;
  let t0 = gid.y * {TB}u;
  if (r >= P.rows) {{ return; }}
{decl}  for (var k = 0u; k < P.cols2; k++) {{
    let wv = w[k * P.rows + r];
    let w0 = bitcast<u32>(bitcast<i32>(wv << 16u) >> 16u);
    let w1 = bitcast<u32>(bitcast<i32>(wv) >> 16u);
{body}  }}
{tail}}}
"
    )
}

/// Device copy of one matrix: row chunks (each fits a storage binding), each stored
/// column-pair-major `[cols2][rows]` so that neighbouring threads (rows) read neighbouring words.
struct GpuWeights {
    cols2: u32,
    chunks: Vec<(u32, u32, wgpu::Buffer)>,
}

#[derive(Default)]
struct Pool {
    shares: Option<wgpu::Buffer>,
    part: Option<wgpu::Buffer>,
    out: Option<wgpu::Buffer>,
    staging: Option<wgpu::Buffer>,
    ring32_in: Option<wgpu::Buffer>,
    ring32_out: Option<wgpu::Buffer>,
    ring32_staging: Option<wgpu::Buffer>,
}

pub struct Gpu {
    pub info: wgpu::AdapterInfo,
    pub display_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    main: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    reduce: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    ring32: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    max_binding: u64,
    max_buffer: u64,
    /// bytes per weight buffer (row chunking); the binding limit unless a test lowers it
    weight_chunk: u64,
    pool: Mutex<Vec<Pool>>,
    /// matrices with fewer weights·tokens than this stay on the CPU (dispatch overhead)
    pub min_work: usize,
    pub stats: Mutex<Stats>,
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub calls: u64,
    pub declined: u64,
    pub uploaded_bytes: u64,
    pub gpu_s: f64,
}

/// Adapters visible to this process.
pub fn list_adapters() -> Vec<wgpu::AdapterInfo> {
    pollster::block_on(instance().enumerate_adapters(wgpu::Backends::all()))
        .into_iter()
        .map(|a| a.get_info())
        .collect()
}

fn instance() -> wgpu::Instance {
    let mut d = wgpu::InstanceDescriptor::new_without_display_handle();
    d.backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
    wgpu::Instance::new(d)
}

fn pipeline(
    device: &wgpu::Device,
    src: String,
    kinds: &[wgpu::BufferBindingType],
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let entries: Vec<_> = kinds
        .iter()
        .enumerate()
        .map(|(b, ty)| wgpu::BindGroupLayoutEntry {
            binding: b as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: *ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        })
        .collect();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    (p, layout)
}

impl Gpu {
    /// Open an adapter. `select` is a case-insensitive substring of the adapter name
    /// (e.g. "intel", "quadro", "llvmpipe"); `None` takes the first hardware GPU
    /// (discrete before integrated before software).
    pub fn new(select: Option<&str>) -> Result<Self> {
        let adapters = pollster::block_on(instance().enumerate_adapters(wgpu::Backends::all()));
        ensure!(!adapters.is_empty(), "no GPU adapter (Vulkan/Metal/DX12) is visible to this process");
        let pick = match select {
            Some(sel) => {
                let sel = sel.to_lowercase();
                adapters
                    .into_iter()
                    .find(|a| a.get_info().name.to_lowercase().contains(&sel))
                    .with_context(|| format!("no adapter matching {sel:?} (is the user in the render group?)"))?
            }
            None => {
                let mut v: Vec<_> = adapters
                    .into_iter()
                    .filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
                    .collect();
                ensure!(
                    !v.is_empty(),
                    "no hardware GPU adapter (Vulkan/Metal/DX12) is visible; refusing software CPU rasterizer in auto mode"
                );
                v.sort_by_key(|a| match a.get_info().device_type {
                    wgpu::DeviceType::DiscreteGpu => 0,
                    wgpu::DeviceType::IntegratedGpu => 1,
                    wgpu::DeviceType::VirtualGpu => 2,
                    wgpu::DeviceType::Other => 3,
                    wgpu::DeviceType::Cpu => 4,
                });
                v.into_iter().next().unwrap()
            }
        };
        let info = pick.get_info();
        let limits = pick.limits();
        let mut desc = wgpu::DeviceDescriptor::default();
        desc.label = Some("latent0-gpu");
        desc.required_limits = limits.clone();
        let (device, queue) = pollster::block_on(pick.request_device(&desc)).context("request_device")?;
        use wgpu::BufferBindingType as B;
        let ro = B::Storage { read_only: true };
        let rw = B::Storage { read_only: false };
        let main = pipeline(&device, main_shader(), &[ro, ro, rw, B::Uniform]);
        let reduce = pipeline(&device, reduce_shader(), &[ro, rw, B::Uniform]);
        let ring32 = pipeline(&device, ring32_shader(), &[ro, ro, rw, B::Uniform]);
        let max_binding = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let display_name = format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type);
        // Apple Silicon Metal uses unified memory with ~10x lower dispatch overhead than discrete PCIe GPUs.
        let min_work = if info.backend == wgpu::Backend::Metal {
            500_000
        } else {
            DEFAULT_MIN_WORK
        };
        Ok(Self {
            info,
            display_name,
            device,
            queue,
            main,
            reduce,
            ring32,
            max_binding,
            max_buffer: limits.max_buffer_size,
            weight_chunk: max_binding,
            pool: Mutex::new(Vec::new()),
            min_work,
            stats: Mutex::new(Stats::default()),
        })
    }

    /// From the environment: `LATENT0_GPU` = adapter substring, or "1"/"auto" for the first
    /// hardware GPU. `LATENT0_GPU_MIN_WORK` sets [`Gpu::min_work`].
    pub fn from_env() -> Option<Result<Self>> {
        let v = std::env::var("LATENT0_GPU").ok()?;
        Self::from_selector(&v)
    }

    /// `selector`: adapter name substring, or "auto"/"1"; ""/"0"/"none"/"cpu"/"off" = CPU only.
    pub fn from_selector(v: &str) -> Option<Result<Self>> {
        let v = v.trim();
        if v.is_empty()
            || v == "0"
            || v.eq_ignore_ascii_case("none")
            || v.eq_ignore_ascii_case("cpu")
            || v.eq_ignore_ascii_case("off")
        {
            return None;
        }
        let sel = if v == "1" || v.eq_ignore_ascii_case("auto") { None } else { Some(v) };
        Some(Self::new(sel).map(|mut g| {
            if let Some(m) = std::env::var("LATENT0_GPU_MIN_WORK").ok().and_then(|s| s.parse().ok()) {
                g.min_work = m;
            }
            g
        }))
    }

    /// Limit the bytes per weight buffer (tests use it to exercise row chunking).
    pub fn set_max_binding(&mut self, bytes: u64) {
        self.weight_chunk = bytes.max(1024).min(self.max_binding);
    }

    /// Every device buffer one batch needs fits the device's binding and buffer limits.
    /// (`ensure_buf` rounds allocations up to a power of two, but only the used prefix is bound.)
    pub fn fits(&self, jobs: &[(&QMatrix, &[u64])], n: usize) -> bool {
        let lim = self.max_binding.min(self.max_buffer);
        jobs.iter().all(|(m, _)| {
            let cols2 = m.cols.div_ceil(2) as u64;
            let segs = cols2.div_ceil(SEG_PAIRS as u64);
            let total = (n * m.rows) as u64;
            let shares = n as u64 * cols2 * 64;
            let part = total * segs * G as u64 * 4;
            let out = total * G as u64 * 8;
            m.rows > 0
                && m.cols > 0
                && cols2 * 4 <= lim // one weight row per chunk at least
                && [shares, part, out].iter().all(|b| b.next_power_of_two() <= self.max_buffer && *b <= lim)
        })
    }

    fn upload(&self, m: &QMatrix) -> Result<GpuWeights> {
        ensure!(m.rows > 0 && m.cols > 0, "empty matrix");
        let cols2 = m.cols.div_ceil(2);
        let max_rows = (self.weight_chunk / (cols2 as u64 * 4)).max(1) as usize;
        let is_packed = m.w16.is_packed4x8();
        let mut chunks = Vec::new();
        let mut r0 = 0usize;
        while r0 < m.rows {
            let nr = max_rows.min(m.rows - r0);
            let mut packed = vec![0u32; nr * cols2];
            for i in 0..nr {
                if is_packed {
                    let r = r0 + i;
                    for k in 0..cols2 {
                        let a = (m.weight_at(r, 2 * k) as i16) as u16 as u32;
                        let b = if 2 * k + 1 < m.cols {
                            (m.weight_at(r, 2 * k + 1) as i16) as u16 as u32
                        } else {
                            0
                        };
                        packed[k * nr + i] = a | (b << 16);
                    }
                } else {
                    let row = &m.w16[(r0 + i) * m.cols..(r0 + i + 1) * m.cols];
                    for k in 0..cols2 {
                        let a = row[2 * k] as u16 as u32;
                        let b = row.get(2 * k + 1).map(|v| *v as u16 as u32).unwrap_or(0);
                        packed[k * nr + i] = a | (b << 16);
                    }
                }
            }
            let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("w16"),
                contents: as_bytes(&packed),
                usage: wgpu::BufferUsages::STORAGE,
            });
            self.stats.lock().unwrap_or_else(|e| e.into_inner()).uploaded_bytes += (packed.len() * 4) as u64;
            chunks.push((r0 as u32, nr as u32, buf));
            r0 += nr;
        }
        Ok(GpuWeights { cols2: cols2 as u32, chunks })
    }

    fn weights<'a>(&self, m: &'a QMatrix) -> Result<&'a GpuWeights> {
        if m.accel.0.get().is_none() {
            let w = self.upload(m)?;
            let _ = m.accel.0.set(Box::new(w));
        }
        m.accel
            .0
            .get()
            .and_then(|b| b.downcast_ref::<GpuWeights>())
            .context("accelerator slot holds another backend's data")
    }

    fn ensure_buf(dev: &wgpu::Device, slot: &mut Option<wgpu::Buffer>, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        if slot.as_ref().map(|b| b.size() < size).unwrap_or(true) {
            *slot = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size.next_power_of_two().max(256),
                usage,
                mapped_at_creation: false,
            }));
        }
        slot.clone().unwrap()
    }

    /// Exact `W·s mod p` on the device.
    pub fn apply16(&self, m: &QMatrix, s: &[u64], n: usize) -> Result<Vec<u64>> {
        Ok(self.apply_many(&[(m, s)], n)?.pop().unwrap())
    }

    /// Several independent products `W_i·s_i mod p` (same token count) in one submission:
    /// one queue round trip instead of one per matrix.
    pub fn apply_many(&self, jobs: &[(&QMatrix, &[u64])], n: usize) -> Result<Vec<Vec<u64>>> {
        ensure!(n > 0, "empty batch");
        let t_start = Instant::now();
        use wgpu::BufferUsages as U;
        let mut pools = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if pools.len() < jobs.len() {
            pools.resize_with(jobs.len(), Pool::default);
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        let mut keep = Vec::new();
        let mut plan = Vec::new();
        for (ji, (m, s)) in jobs.iter().enumerate() {
            ensure!(m.row_frac.is_some(), "only the 16-bit per-row kernel runs on the GPU");
            ensure!(s.len() == n * m.cols, "share size");
            ensure!(m.cols <= MAX_COLS, "cols {} exceed {MAX_COLS}", m.cols);
            let gw = self.weights(m)?;
            let cols2 = gw.cols2 as usize;
            let segs = gw.cols2.div_ceil(SEG_PAIRS);
            // shares as f32 limbs: [n][cols2][col 0: limbs 0..7][col 1: limbs 0..7]
            let mut sv = vec![0f32; n * cols2 * 16];
            for t in 0..n {
                for (c, v) in s[t * m.cols..(t + 1) * m.cols].iter().enumerate() {
                    let o = (t * cols2 + c / 2) * 16 + 8 * (c % 2);
                    for j in 0..8 {
                        sv[o + j] = ((v >> (8 * j)) & 255) as f32;
                    }
                }
            }
            let total = n * m.rows;
            let part_bytes = (total * segs as usize * G * 4) as u64;
            let out_bytes = (total * G * 8) as u64;
            ensure!(self.fits(&[(*m, *s)], n), "batch exceeds the device's buffer limits");
            let pool = &mut pools[ji];
            let sb = Self::ensure_buf(&self.device, &mut pool.shares, (sv.len() * 4) as u64, U::STORAGE | U::COPY_DST);
            let pb = Self::ensure_buf(&self.device, &mut pool.part, part_bytes, U::STORAGE);
            let ob = Self::ensure_buf(&self.device, &mut pool.out, out_bytes, U::STORAGE | U::COPY_SRC);
            let st = Self::ensure_buf(&self.device, &mut pool.staging, out_bytes, U::MAP_READ | U::COPY_DST);
            self.queue.write_buffer(&sb, 0, as_bytes(&sv));
            let uniform = |data: &[u32]| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: as_bytes(data),
                    usage: U::UNIFORM,
                })
            };
            let tz = (n as u32).div_ceil(TB);
            for (r0, nr, wb) in &gw.chunks {
                let ub = uniform(&[*nr, gw.cols2, n as u32, segs, m.rows as u32, *r0, 0, 0]);
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.main.1,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: bind(&sb, (sv.len() * 4) as u64) },
                        wgpu::BindGroupEntry { binding: 2, resource: bind(&pb, part_bytes) },
                        wgpu::BindGroupEntry { binding: 3, resource: ub.as_entire_binding() },
                    ],
                });
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.main.0);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(nr.div_ceil(WG), segs, tz);
                }
                keep.push((ub, bg));
            }
            let ub = uniform(&[total as u32, segs, 0, 0]);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.reduce.1,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: bind(&pb, part_bytes) },
                    wgpu::BindGroupEntry { binding: 1, resource: bind(&ob, out_bytes) },
                    wgpu::BindGroupEntry { binding: 2, resource: ub.as_entire_binding() },
                ],
            });
            {
                let groups = (total as u32).div_ceil(WG);
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.reduce.0);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
            }
            keep.push((ub, bg));
            enc.copy_buffer_to_buffer(&ob, 0, &st, 0, out_bytes);
            plan.push((st, out_bytes, total));
        }
        let idx = self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        for (k, (st, bytes, _)) in plan.iter().enumerate() {
            let tx = tx.clone();
            st.slice(0..*bytes).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send((k, r));
            });
        }
        drop(tx);
        self.device
            .poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None })
            .map_err(|e| anyhow::anyhow!("gpu poll: {e:?}"))?;
        let mut mapped = vec![false; plan.len()];
        let mut failure = None;
        for _ in 0..plan.len() {
            match rx.recv() {
                Ok((k, Ok(()))) => mapped[k] = true,
                Ok((k, Err(e))) => failure = Some(anyhow::anyhow!("gpu map {k}: {e:?}")),
                Err(_) => failure = Some(anyhow::anyhow!("gpu map callback dropped")),
            }
        }
        if let Some(e) = failure {
            for (k, (st, _, _)) in plan.iter().enumerate() {
                if mapped[k] {
                    st.unmap();
                }
            }
            return Err(e);
        }
        let mut pow = [1u64; G];
        for g in 1..G {
            pow[g] = mul(pow[g - 1], 256);
        }
        let mut results = Vec::with_capacity(plan.len());
        for (st, bytes, total) in &plan {
            let pw: Result<Vec<u32>> = st
                .slice(0..*bytes)
                .get_mapped_range()
                .map(|data| data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
                .map_err(|e| anyhow::anyhow!("gpu mapped range: {e:?}"));
            st.unmap();
            let pw = pw?;
            // fold the nine 64-bit group sums of every output: Σ_g V_g·2^(8g) mod p
            let mut out = vec![0u64; *total];
            for (i, o) in out.iter_mut().enumerate() {
                let mut acc = 0u64;
                for g in 0..G {
                    let lo = pw[(i * G + g) * 2] as u64;
                    let hi = pw[(i * G + g) * 2 + 1] as u64;
                    acc = add(acc, mul(reduce_i128((lo | (hi << 32)) as i64 as i128), pow[g]));
                }
                *o = acc;
            }
            results.push(out);
        }
        drop(pools);
        let mut stt = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        stt.calls += 1;
        stt.gpu_s += t_start.elapsed().as_secs_f64();
        Ok(results)
    }

    /// True when the single-pass exact `Z_{2^32}` Ring32 batch fits the device's buffer limits.
    pub fn fits_ring32(&self, m: &QMatrix, n: usize) -> bool {
        let lim = self.max_binding.min(self.max_buffer);
        let cols2 = m.cols.div_ceil(2) as u64;
        let in_bytes = (n as u64) * (cols2 * 2) * 4;
        let out_bytes = (n * m.rows) as u64 * 4;
        m.rows > 0
            && m.cols > 0
            && cols2 * 4 <= lim
            && [in_bytes, out_bytes]
                .iter()
                .all(|b| b.next_power_of_two() <= self.max_buffer && *b <= lim)
    }

    /// Single-pass exact `y = W · s (mod 2^32)` on the GPU (zero float approximation, zero
    /// reduction pass). Used for client-aided private GPU inference where `s = x + r mod 2^32`.
    pub fn apply_ring32_exact(&self, m: &QMatrix, s: &[u32], n: usize) -> Result<Vec<u32>> {
        ensure!(n > 0, "empty ring32 batch");
        ensure!(m.row_frac.is_some() && m.q4.is_none(), "only i16 per-row matrices run on GPU ring32");
        ensure!(s.len() == n * m.cols, "ring32 share size mismatch");
        ensure!(m.cols <= MAX_COLS, "cols {} exceed {MAX_COLS}", m.cols);
        ensure!(self.fits_ring32(m, n), "ring32 batch exceeds GPU buffer limits");
        let t_start = Instant::now();
        use wgpu::BufferUsages as U;
        let gw = self.weights(m)?;
        let cols2 = gw.cols2 as usize;
        let cols_pad = cols2 * 2;
        let in_u32: std::borrow::Cow<'_, [u32]> = if cols_pad == m.cols {
            std::borrow::Cow::Borrowed(s)
        } else {
            let mut pad = vec![0u32; n * cols_pad];
            for t in 0..n {
                pad[t * cols_pad..t * cols_pad + m.cols]
                    .copy_from_slice(&s[t * m.cols..(t + 1) * m.cols]);
            }
            std::borrow::Cow::Owned(pad)
        };
        let in_bytes = (in_u32.len() * 4) as u64;
        let total = n * m.rows;
        let out_bytes = (total * 4) as u64;

        let mut pools = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if pools.is_empty() {
            pools.push(Pool::default());
        }
        let pool = &mut pools[0];
        let sb = Self::ensure_buf(&self.device, &mut pool.ring32_in, in_bytes, U::STORAGE | U::COPY_DST);
        let ob = Self::ensure_buf(&self.device, &mut pool.ring32_out, out_bytes, U::STORAGE | U::COPY_SRC);
        let st = Self::ensure_buf(&self.device, &mut pool.ring32_staging, out_bytes, U::MAP_READ | U::COPY_DST);
        self.queue.write_buffer(&sb, 0, as_bytes(&in_u32));

        let mut enc = self.device.create_command_encoder(&Default::default());
        let mut keep = Vec::new();
        let ty = (n as u32).div_ceil(TB);
        for (r0, nr, wb) in &gw.chunks {
            let ub = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: as_bytes(&[*nr, gw.cols2, cols_pad as u32, n as u32, m.rows as u32, *r0, 0, 0]),
                usage: U::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.ring32.1,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: bind(&sb, in_bytes) },
                    wgpu::BindGroupEntry { binding: 2, resource: bind(&ob, out_bytes) },
                    wgpu::BindGroupEntry { binding: 3, resource: ub.as_entire_binding() },
                ],
            });
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.ring32.0);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(nr.div_ceil(WG), ty, 1);
            }
            keep.push((ub, bg));
        }
        enc.copy_buffer_to_buffer(&ob, 0, &st, 0, out_bytes);
        let idx = self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        st.slice(0..out_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None })
            .map_err(|e| anyhow::anyhow!("gpu ring32 poll: {e:?}"))?;
        rx.recv()
            .map_err(|_| anyhow::anyhow!("gpu ring32 map callback dropped"))?
            .map_err(|e| anyhow::anyhow!("gpu ring32 map: {e:?}"))?;
        let out: Result<Vec<u32>> = st
            .slice(0..out_bytes)
            .get_mapped_range()
            .map(|data| data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
            .map_err(|e| anyhow::anyhow!("gpu ring32 mapped range: {e:?}"));
        st.unmap();
        drop(pools);
        let mut stt = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        stt.calls += 1;
        stt.gpu_s += t_start.elapsed().as_secs_f64();
        out
    }
}

impl Accel for Gpu {
    fn name(&self) -> &str {
        &self.display_name
    }

    fn apply16(&self, m: &QMatrix, s: &[u64], n: usize) -> Option<Result<Vec<u64>>> {
        self.apply16_many(&[(m, s)], n).map(|r| r.map(|mut v| v.pop().unwrap()))
    }

    /// Declines (CPU kernel runs) for small or oversized work, and falls back to the CPU on
    /// any device error: the GPU is an accelerator, never a reason to fail a job.
    fn apply16_many(&self, jobs: &[(&QMatrix, &[u64])], n: usize) -> Option<Result<Vec<Vec<u64>>>> {
        let work: usize = jobs.iter().map(|(m, _)| m.rows * m.cols * n).sum();
        if n == 0
            || jobs.iter().any(|(m, _)| m.cols > MAX_COLS || m.row_frac.is_none())
            || work < self.min_work
            || !self.fits(jobs, n)
        {
            self.stats.lock().unwrap_or_else(|e| e.into_inner()).declined += 1;
            return None;
        }
        match self.apply_many(jobs, n) {
            Ok(r) => Some(Ok(r)),
            Err(e) => {
                eprintln!("GPU kernel failed, using the CPU kernel for this batch: {e:#}");
                self.stats.lock().unwrap_or_else(|e| e.into_inner()).declined += 1;
                None
            }
        }
    }

    fn apply_ring32(&self, m: &QMatrix, s: &[u32], n: usize) -> Option<Result<Vec<u32>>> {
        let work = m.rows.saturating_mul(m.cols).saturating_mul(n);
        // Ring32 has 8x less transfer & 1 pass vs F_P's 2 passes, so a lower threshold pays off.
        let r32_min = (self.min_work / 2).max(250_000);
        if n == 0
            || m.cols > MAX_COLS
            || m.row_frac.is_none()
            || m.q4.is_some()
            || work < r32_min
            || !self.fits_ring32(m, n)
        {
            self.stats.lock().unwrap_or_else(|e| e.into_inner()).declined += 1;
            return None;
        }
        match self.apply_ring32_exact(m, s, n) {
            Ok(r) => Some(Ok(r)),
            Err(e) => {
                eprintln!("GPU ring32 kernel failed, falling back to CPU AVX2: {e:#}");
                self.stats.lock().unwrap_or_else(|e| e.into_inner()).declined += 1;
                None
            }
        }
    }
}

/// Hardware GPU capability tags for worker registration (claimed hardware traits; never implies TEE).
pub fn adapter_capabilities() -> Vec<String> {
    let mut caps = Vec::new();
    let adapters = list_adapters();
    let hw = adapters
        .into_iter()
        .filter(|a| a.device_type != wgpu::DeviceType::Cpu)
        .min_by_key(|a| match a.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        });
    if let Some(info) = hw {
        let lower = info.name.to_ascii_lowercase();
        let vendor = if lower.contains("nvidia") || info.vendor == 0x10DE {
            "nvidia"
        } else if lower.contains("amd") || lower.contains("radeon") || info.vendor == 0x1002 {
            "amd"
        } else if lower.contains("apple") || info.vendor == 0x106B {
            "apple"
        } else if lower.contains("intel") || info.vendor == 0x8086 {
            "intel"
        } else {
            "other"
        };
        let backend = match info.backend {
            wgpu::Backend::Metal => "metal",
            wgpu::Backend::Vulkan => "vulkan",
            wgpu::Backend::Dx12 => "dx12",
            _ => "wgpu",
        };
        let kind = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => "discrete",
            wgpu::DeviceType::IntegratedGpu => "integrated",
            wgpu::DeviceType::VirtualGpu => "virtual",
            _ => "other",
        };
        caps.push(format!("gpu:{vendor}"));
        caps.push(format!("gpu_backend:{backend}"));
        caps.push(format!("gpu_type:{kind}"));
        if vendor == "apple" && backend == "metal" {
            caps.push("gpu_api:metal".into());
        } else if vendor == "nvidia" {
            caps.push("gpu_api:vulkan-cuda-class".into());
        } else if vendor == "amd" {
            caps.push("gpu_api:vulkan-rocm-class".into());
        }
    }
    if latent0_kernel::accel_installed() {
        caps.push("ring:u32-gpu".into());
    }
    caps
}

#[cfg(test)]
mod ring32_gpu_tests {
    use super::*;
    use latent0_kernel::{W16, apply_matrix_ring32};

    fn test_gpu() -> Option<Gpu> {
        // Prefer any hardware GPU first, then fall back to llvmpipe/software Vulkan for CI/laptop parity testing.
        if let Ok(g) = Gpu::new(None) {
            return Some(g);
        }
        for name in ["llvmpipe", "lavapipe", "swiftshader", "intel", "amd", "nvidia", "apple"] {
            if let Ok(g) = Gpu::new(Some(name)) {
                return Some(g);
            }
        }
        None
    }

    #[test]
    fn gpu_ring32_is_bit_exact_for_owned_packed_chunked_and_client_aided_mask() {
        let Some(mut gpu) = test_gpu() else {
            eprintln!("SKIP: no Vulkan/Metal/DX12 adapter (not even llvmpipe) visible on this host");
            return;
        };
        eprintln!("Testing exact GPU Ring32 kernel on: {}", gpu.display_name);
        // Exercise row chunking cleanly too.
        gpu.set_max_binding(2048);

        let mut st = 0xCAFE_BABE_1234_5678u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };

        for &(rows, cols) in &[(17usize, 24usize), (64, 96), (33, 45)] {
            let mut w16: Vec<i16> = (0..rows * cols).map(|_| next() as i16).collect();
            for c in 0..cols {
                w16[c] = i16::MIN;
                if rows > 1 {
                    w16[cols + c] = i16::MAX;
                }
            }
            let q_owned = QMatrix {
                rows,
                cols,
                frac: 0,
                w: Vec::new(),
                w16: W16::Owned(w16.clone()),
                q4: None,
                row_frac: Some(vec![0; rows]),
                align_delta: None,
                accel: Default::default(),
            };
            let mut q_packed = QMatrix {
                rows,
                cols,
                frac: 0,
                w: Vec::new(),
                w16: W16::Owned(w16.clone()),
                q4: None,
                row_frac: Some(vec![0; rows]),
                align_delta: None,
                accel: Default::default(),
            };
            q_packed.pack4x8();

            for &n in &[1usize, 3, 5] {
                // Client-aided masked GPU protocol:
                // x in [-1000, 1000], fresh uniform mask r in Z_{2^32}.
                // Helper party computes y_0 = W * (-r) mod 2^32 on CPU.
                // Untrusted GPU computes z = W * (x + r) mod 2^32 on GPU.
                // Client reconstructs y = (z + y_0) as i32 == exact W * x!
                let x: Vec<i32> = (0..n * cols).map(|_| (next() % 2001) as i32 - 1000).collect();
                let r: Vec<u32> = (0..n * cols).map(|_| next() as u32).collect();
                let neg_r: Vec<u32> = r.iter().map(|&v| v.wrapping_neg()).collect();
                let x_masked: Vec<u32> = x
                    .iter()
                    .zip(&r)
                    .map(|(&xi, &ri)| (xi as u32).wrapping_add(ri))
                    .collect();

                let z_cpu = apply_matrix_ring32(&q_owned, &x_masked, n).unwrap();
                let z_gpu_owned = gpu.apply_ring32_exact(&q_owned, &x_masked, n).unwrap();
                let z_gpu_packed = gpu.apply_ring32_exact(&q_packed, &x_masked, n).unwrap();
                assert_eq!(z_gpu_owned, z_cpu, "GPU owned ring32 != CPU (rows={rows} cols={cols} n={n})");
                assert_eq!(z_gpu_packed, z_cpu, "GPU packed ring32 != CPU (rows={rows} cols={cols} n={n})");

                // Verify client-aided reconstruction y = (W*(x+r) + W*(-r)) as i32 == exact W*x
                let y0_helper = apply_matrix_ring32(&q_owned, &neg_r, n).unwrap();
                for t in 0..n {
                    for row in 0..rows {
                        let rec = z_gpu_packed[t * rows + row].wrapping_add(y0_helper[t * rows + row]) as i32;
                        let mut exact = 0i64;
                        for c in 0..cols {
                            exact += (w16[row * cols + c] as i64) * (x[t * cols + c] as i64);
                        }
                        assert_eq!(rec as i64, exact, "client-aided GPU reconstruction mismatch");
                    }
                }
            }
        }
    }
}

fn bind(b: &wgpu::Buffer, size: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: 0, size: std::num::NonZeroU64::new(size) })
}

/// Install the GPU named by `LATENT0_GPU` as the process-wide accelerator. Errors (no device,
/// no permission) are returned; the caller decides whether a missing GPU is fatal.
pub fn install_from_env() -> Result<Option<String>> {
    install_gpu(Gpu::from_env())
}

/// Install the GPU chosen by `selector` (see [`Gpu::from_selector`]).
pub fn install(selector: &str) -> Result<Option<String>> {
    install_gpu(Gpu::from_selector(selector))
}

fn install_gpu(found: Option<Result<Gpu>>) -> Result<Option<String>> {
    match found {
        None => Ok(None),
        Some(Err(e)) => Err(e),
        Some(Ok(g)) => {
            let name = format!("{} ({:?}, {:?})", g.info.name, g.info.backend, g.info.device_type);
            ensure!(latent0_kernel::install_accel(Box::new(g)), "an accelerator is already installed");
            Ok(Some(name))
        }
    }
}

fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain-old-data (u32/f32) slices; the byte length is exact
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
