//! Resource and accelerator inventory (`latent0-sysinfo`).
//!
//! Used by benchmarks (recorded with every result) and by workers to report capabilities to
//! the scheduler. It never reads user data: only hardware, OS and library facts.
//!
//! Detection is conservative: an accelerator is reported `usable` only when its runtime is
//! actually present (e.g. a CUDA driver device node and `libcuda`), not merely because a PCI
//! device exists.

use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Default)]
pub struct Cpu {
    pub arch: String,
    pub model: String,
    pub logical_cpus: usize,
    pub physical_cores: usize,
    pub numa_nodes: usize,
    /// x86: avx2/fma/avx512f; aarch64: neon/sve
    pub simd: Vec<String>,
    pub governor: Option<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Memory {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub swap_total_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Disk {
    pub path: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Gpu {
    pub vendor: String,
    pub name: String,
    /// kernel driver in use (nvidia, nouveau, amdgpu, i915, ...)
    pub driver: String,
    pub vram_bytes: Option<u64>,
    /// backends whose runtime is present for this device: "cuda", "rocm", "metal", "vulkan"
    pub backends: Vec<String>,
    /// this process may open the device's render node (Linux: membership of `render`)
    pub accessible: bool,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Accel {
    pub cuda: bool,
    pub rocm: bool,
    pub metal: bool,
    pub vulkan_icds: Vec<String>,
    pub blas: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Net {
    pub name: String,
    pub up: bool,
    pub speed_mbps: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Inventory {
    pub os: String,
    pub kernel: String,
    pub cpu: Cpu,
    pub memory: Memory,
    pub disks: Vec<Disk>,
    pub gpus: Vec<Gpu>,
    pub accel: Accel,
    pub net: Vec<Net>,
}

fn read(p: impl AsRef<Path>) -> Option<String> {
    std::fs::read_to_string(p).ok().map(|s| s.trim().to_owned())
}

#[cfg(unix)]
pub fn disk(path: &Path) -> Option<Disk> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: valid NUL-terminated path and an out-pointer to a zeroed struct.
    if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
        return None;
    }
    Some(Disk {
        path: path.display().to_string(),
        total_bytes: st.f_blocks as u64 * st.f_frsize as u64,
        available_bytes: st.f_bavail as u64 * st.f_frsize as u64,
    })
}

#[cfg(target_os = "windows")]
pub fn disk(path: &Path) -> Option<Disk> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            path: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let path_wide: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    let (mut available_bytes, mut total_bytes) = (0, 0);
    // SAFETY: terminated UTF-16 path and valid out-pointers; total free space is optional.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            path_wide.as_ptr(), &mut available_bytes, &mut total_bytes, std::ptr::null_mut(),
        )
    };
    (ok != 0).then(|| Disk { path: path.display().to_string(), total_bytes, available_bytes })
}

#[cfg(not(any(unix, target_os = "windows")))]
pub fn disk(_: &Path) -> Option<Disk> {
    None
}

fn cpu() -> Cpu {
    let mut c = Cpu { arch: std::env::consts::ARCH.into(), ..Default::default() };
    c.logical_cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    if let Some(info) = read("/proc/cpuinfo") {
        let mut cores = std::collections::BTreeSet::new();
        let (mut phys, mut core) = (String::new(), String::new());
        for line in info.lines() {
            let (k, v) = match line.split_once(':') {
                Some((k, v)) => (k.trim(), v.trim()),
                None => continue,
            };
            match k {
                "model name" | "Model" if c.model.is_empty() => c.model = v.into(),
                "physical id" => phys = v.into(),
                "core id" => {
                    core = v.into();
                    cores.insert((phys.clone(), core.clone()));
                }
                "flags" | "Features" if c.simd.is_empty() => {
                    for f in ["avx2", "fma", "avx512f", "avx512_vnni", "neon", "asimd", "sve"] {
                        if v.split_whitespace().any(|x| x == f) {
                            c.simd.push(f.into());
                        }
                    }
                }
                _ => {}
            }
        }
        let _ = core;
        c.physical_cores = cores.len().max(1);
    }
    if c.physical_cores == 0 {
        c.physical_cores = c.logical_cpus;
    }
    c.numa_nodes = std::fs::read_dir("/sys/devices/system/node")
        .map(|d| d.flatten().filter(|e| e.file_name().to_string_lossy().starts_with("node")).count())
        .unwrap_or(0)
        .max(1);
    c.governor = read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    #[cfg(target_os = "macos")]
    {
        c.model = sysctl("machdep.cpu.brand_string").unwrap_or_default();
        c.physical_cores = sysctl("hw.physicalcpu").and_then(|v| v.parse().ok()).unwrap_or(c.logical_cpus);
    }
    c
}

#[cfg(target_os = "macos")]
fn sysctl(name: &str) -> Option<String> {
    let o = std::process::Command::new("sysctl").arg("-n").arg(name).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_owned())
}

fn memory() -> Memory {
    let mut m = Memory::default();
    if let Some(info) = read("/proc/meminfo") {
        for line in info.lines() {
            let mut it = line.split_whitespace();
            let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
            let v: u64 = v.parse::<u64>().unwrap_or(0) * 1024;
            match k {
                "MemTotal:" => m.total_bytes = v,
                "MemAvailable:" => m.available_bytes = v,
                "SwapTotal:" => m.swap_total_bytes = v,
                _ => {}
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        m.total_bytes = sysctl("hw.memsize").and_then(|v| v.parse().ok()).unwrap_or(0);
    }
    m
}

fn lib_present(names: &[&str]) -> bool {
    let dirs = ["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/local/lib", "/usr/lib/aarch64-linux-gnu", "/usr/local/cuda/lib64", "/opt/rocm/lib", "/usr/lib/wsl/lib"];
    dirs.iter().any(|d| names.iter().any(|n| Path::new(d).join(n).exists()))
}

fn accel() -> Accel {
    let mut a = Accel::default();
    // CUDA: proprietary driver loaded (device nodes) and the user-space driver library
    a.cuda = Path::new("/proc/driver/nvidia/version").exists() && lib_present(&["libcuda.so.1", "libcuda.so"]);
    // ROCm: KFD device node and the HIP runtime
    a.rocm = Path::new("/dev/kfd").exists() && lib_present(&["libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5"]);
    a.metal = cfg!(target_os = "macos") && Path::new("/System/Library/Frameworks/Metal.framework").exists();
    for dir in ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"] {
        if let Ok(d) = std::fs::read_dir(dir) {
            for e in d.flatten() {
                a.vulkan_icds.push(e.file_name().to_string_lossy().into_owned());
            }
        }
    }
    a.vulkan_icds.sort();
    for (name, libs) in [
        ("openblas", &["libopenblas.so.0", "libopenblas.so"][..]),
        ("mkl", &["libmkl_rt.so", "libmkl_rt.so.2"][..]),
        ("blis", &["libblis.so.4", "libblis.so"][..]),
        ("cublas", &["libcublas.so", "libcublas.so.12", "libcublas.so.13"][..]),
        ("rocblas", &["librocblas.so", "librocblas.so.4"][..]),
    ] {
        if lib_present(libs) {
            a.blas.push(name.into());
        }
    }
    a
}

fn gpus(a: &Accel) -> Vec<Gpu> {
    let mut out = Vec::new();
    let Ok(d) = std::fs::read_dir("/sys/class/drm") else {
        if a.metal {
            out.push(Gpu { vendor: "apple".into(), name: "Apple GPU (unified memory)".into(), driver: "metal".into(), vram_bytes: None, backends: vec!["metal".into()], accessible: true });
        }
        return out;
    };
    let mut seen = std::collections::BTreeSet::new();
    for e in d.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if !n.starts_with("card") || n.contains('-') {
            continue;
        }
        let dev = e.path().join("device");
        let Ok(real) = std::fs::canonicalize(&dev) else { continue };
        if !seen.insert(real.clone()) {
            continue;
        }
        let vendor_id = read(dev.join("vendor")).unwrap_or_default();
        let vendor = match vendor_id.as_str() {
            "0x10de" => "nvidia",
            "0x1002" => "amd",
            "0x8086" => "intel",
            _ => "other",
        };
        let driver = std::fs::read_link(dev.join("driver"))
            .ok()
            .and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned()))
            .unwrap_or_default();
        let vram_bytes = read(dev.join("mem_info_vram_total")).and_then(|v| v.parse().ok());
        let mut backends = Vec::new();
        if vendor == "nvidia" && driver == "nvidia" && a.cuda {
            backends.push("cuda".into());
        }
        if vendor == "amd" && driver == "amdgpu" && a.rocm {
            backends.push("rocm".into());
        }
        let icd = |k: &str| a.vulkan_icds.iter().any(|f| f.contains(k));
        let vk = match (vendor, driver.as_str()) {
            ("intel", _) => icd("intel"),
            ("amd", "amdgpu") => icd("radeon"),
            ("nvidia", "nvidia") => icd("nvidia"),
            ("nvidia", "nouveau") => icd("nouveau"),
            _ => false,
        };
        if vk && Path::new("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists() | lib_present(&["libvulkan.so.1"]) {
            backends.push("vulkan".into());
        }
        let pci = real.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        // a backend is only usable if this process can open the render node
        let render = std::fs::read_dir(dev.join("drm")).ok().and_then(|d| {
            d.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).find(|n| n.starts_with("renderD"))
        });
        let accessible = render.is_some_and(|r| std::fs::OpenOptions::new().read(true).write(true).open(Path::new("/dev/dri").join(r)).is_ok());
        if !accessible {
            backends.clear();
        }
        out.push(Gpu { vendor: vendor.into(), name: format!("{vendor} {} @ {pci}", read(dev.join("device")).unwrap_or_default()), driver, vram_bytes, backends, accessible });
    }
    out
}

fn net() -> Vec<Net> {
    let Ok(d) = std::fs::read_dir("/sys/class/net") else { return Vec::new() };
    let mut v: Vec<Net> = d
        .flatten()
        .map(|e| {
            let p = e.path();
            Net {
                name: e.file_name().to_string_lossy().into_owned(),
                up: read(p.join("operstate")).is_some_and(|s| s == "up" || s == "unknown"),
                speed_mbps: read(p.join("speed")).and_then(|s| s.parse::<i64>().ok()).filter(|s| *s > 0).map(|s| s as u64),
            }
        })
        .filter(|n| !n.name.starts_with("veth") && !n.name.starts_with("br-") && n.name != "docker0")
        .collect();
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

/// Full inventory; `disk_paths` are the directories whose free space matters (model cache,
/// worker cache, temp).
pub fn inventory(disk_paths: &[&Path]) -> Inventory {
    let accel = accel();
    Inventory {
        os: std::env::consts::OS.into(),
        kernel: read("/proc/sys/kernel/osrelease").unwrap_or_default(),
        cpu: cpu(),
        memory: memory(),
        disks: disk_paths.iter().filter_map(|p| disk(p)).collect(),
        gpus: gpus(&accel),
        accel,
        net: net(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn inventory_is_plausible() {
        let i = super::inventory(&[std::path::Path::new(".")]);
        assert!(i.cpu.logical_cpus >= 1 && i.cpu.physical_cores >= 1);
        assert!(i.cpu.physical_cores <= i.cpu.logical_cpus);
        if cfg!(target_os = "linux") {
            assert!(i.memory.total_bytes > 0 && i.memory.available_bytes <= i.memory.total_bytes);
            assert_eq!(i.disks.len(), 1);
            assert!(i.disks[0].available_bytes <= i.disks[0].total_bytes);
        }
        // a backend is only listed with its runtime present
        for g in &i.gpus {
            if g.backends.iter().any(|b| b == "cuda") {
                assert!(i.accel.cuda);
            }
        }
    }
}
