//! §5 Experiment A Runtime: Compact IR interpreter + dlopen native compiled C `.so` executor.

use anyhow::{Context, Result, bail};
use half::f16;
use model_compiler::exp_a_arith::{ArithOp, CompiledArithProgram, emit_c_source};
use model_compiler::weights::Q4_BLOCK;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// Execute a compiled arithmetic IR via compact bytecode interpretation (f32 activations -> exact i32 blocks -> f32).
pub fn exec_arith_ir_interp(prog: &CompiledArithProgram, x: &[f32], y: &mut [f32]) {
    y.fill(0.0);
    // Quantize x per 32-element block into i32 (Q8_0 scale, exact integer inside block)
    let n_blocks = prog.blocks.len();
    let mut x_q = vec![0i32; prog.cols];
    let mut x_scales = vec![0.0f32; n_blocks];
    for b in 0..n_blocks {
        let c0 = b * Q4_BLOCK;
        let c1 = (c0 + Q4_BLOCK).min(prog.cols);
        let mut amax = 0.0f32;
        for &v in &x[c0..c1] {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        x_scales[b] = d;
        for c in c0..c1 {
            x_q[c] = (x[c] * inv).round().clamp(-127.0, 127.0) as i32;
        }
    }

    let max_regs = prog.blocks.iter().map(|b| b.num_regs).max().unwrap_or(0);
    let mut regs = vec![0i32; max_regs];

    for (bi, blk) in prog.blocks.iter().enumerate() {
        let xs = x_scales[bi];
        for &op in &blk.ops {
            match op {
                ArithOp::LoadInput { dst, col } => unsafe {
                    *regs.get_unchecked_mut(dst as usize) = *x_q.get_unchecked(col as usize);
                },
                ArithOp::Add { dst, a, b } => unsafe {
                    *regs.get_unchecked_mut(dst as usize) =
                        (*regs.get_unchecked(a as usize)).wrapping_add(*regs.get_unchecked(b as usize));
                },
                ArithOp::Sub { dst, a, b } => unsafe {
                    *regs.get_unchecked_mut(dst as usize) =
                        (*regs.get_unchecked(a as usize)).wrapping_sub(*regs.get_unchecked(b as usize));
                },
                ArithOp::Neg { dst, a } => unsafe {
                    *regs.get_unchecked_mut(dst as usize) = (*regs.get_unchecked(a as usize)).wrapping_neg();
                },
                ArithOp::ShiftLeft { dst, a, shift } => unsafe {
                    *regs.get_unchecked_mut(dst as usize) =
                        (*regs.get_unchecked(a as usize)).wrapping_shl(shift as u32);
                },
                ArithOp::MulConst { dst, a, c } => unsafe {
                    *regs.get_unchecked_mut(dst as usize) =
                        (*regs.get_unchecked(a as usize)).wrapping_mul(c as i32);
                },
                ArithOp::StoreOutput {
                    row,
                    src,
                    scale_bits,
                } => unsafe {
                    let s = f16::from_bits(scale_bits).to_f32() * xs;
                    *y.get_unchecked_mut(row as usize) += (*regs.get_unchecked(src as usize) as f32) * s;
                },
                ArithOp::Lookup { .. } | ArithOp::Fma { .. } => {}
            }
        }
    }
}

type FnMatvecI32 = unsafe extern "C" fn(*const i32, *const f32, *mut f32);
type FnMatmulB8 = unsafe extern "C" fn(*const i32, *const f32, *mut f32);

/// Loaded native compiled `.so` containing straight-line synthesized machine code for one matrix/tile.
pub struct NativeArithLib {
    handle: *mut libc::c_void,
    fn_b1: FnMatvecI32,
    fn_b8: FnMatmulB8,
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,
    pub c_path: PathBuf,
    pub so_path: PathBuf,
    pub c_compile_ms: f64,
    pub text_bytes: usize,
    pub rodata_bytes: usize,
    pub so_file_bytes: usize,
}

impl NativeArithLib {
    pub fn compile_and_load(prog: &CompiledArithProgram, out_dir: &Path, tag: &str) -> Result<Self> {
        std::fs::create_dir_all(out_dir)?;
        let c_path = out_dir.join(format!("{tag}.c"));
        let so_path = out_dir.join(format!("{tag}.so"));
        let src = emit_c_source(prog);
        std::fs::write(&c_path, &src)?;

        let t0 = Instant::now();
        // Use -O2 (faster compile on large straight-line DAGs, still full register allocation + AVX2/FMA)
        let status = Command::new("clang")
            .args([
                "-O2",
                "-march=native",
                "-shared",
                "-fPIC",
                "-o",
                so_path.to_str().unwrap(),
                c_path.to_str().unwrap(),
            ])
            .status()
            .context("failed to invoke clang")?;
        let c_compile_ms = t0.elapsed().as_secs_f64() * 1e3;
        if !status.success() {
            bail!("clang failed compiling {}", c_path.display());
        }

        let so_file_bytes = std::fs::metadata(&so_path)?.len() as usize;
        let (text_bytes, rodata_bytes) = read_elf_section_sizes(&so_path);

        let c_so = CString::new(so_path.to_str().unwrap())?;
        let handle = unsafe { libc::dlopen(c_so.as_ptr(), libc::RTLD_NOW) };
        if handle.is_null() {
            bail!("dlopen failed for {}", so_path.display());
        }
        let sym1 = CString::new("arith_matvec_i32_f32")?;
        let sym2 = CString::new("arith_matmul_b8_avx2")?;
        let p1 = unsafe { libc::dlsym(handle, sym1.as_ptr()) };
        let p2 = unsafe { libc::dlsym(handle, sym2.as_ptr()) };
        if p1.is_null() || p2.is_null() {
            unsafe { libc::dlclose(handle) };
            bail!("dlsym failed for {}", so_path.display());
        }
        let fn_b1: FnMatvecI32 = unsafe { std::mem::transmute(p1) };
        let fn_b8: FnMatmulB8 = unsafe { std::mem::transmute(p2) };

        Ok(Self {
            handle,
            fn_b1,
            fn_b8,
            rows: prog.rows,
            cols: prog.cols,
            n_blocks: prog.blocks.len(),
            c_path,
            so_path,
            c_compile_ms,
            text_bytes,
            rodata_bytes,
            so_file_bytes,
        })
    }

    pub fn run_b1(&self, x: &[f32], y: &mut [f32]) {
        let mut x_q = vec![0i32; self.cols];
        let mut x_scales = vec![0.0f32; self.n_blocks];
        for b in 0..self.n_blocks {
            let c0 = b * Q4_BLOCK;
            let c1 = (c0 + Q4_BLOCK).min(self.cols);
            let mut amax = 0.0f32;
            for &v in &x[c0..c1] {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
            x_scales[b] = d;
            for c in c0..c1 {
                x_q[c] = (x[c] * inv).round().clamp(-127.0, 127.0) as i32;
            }
        }
        unsafe {
            (self.fn_b1)(x_q.as_ptr(), x_scales.as_ptr(), y.as_mut_ptr());
        }
    }

    pub fn run_b8(&self, xs: &[&[f32]; 8], y8: &mut [f32]) {
        let mut x_q8 = vec![0i32; self.cols * 8];
        let mut x_scales8 = vec![0.0f32; self.n_blocks * 8];
        for lane in 0..8 {
            let x = xs[lane];
            for b in 0..self.n_blocks {
                let c0 = b * Q4_BLOCK;
                let c1 = (c0 + Q4_BLOCK).min(self.cols);
                let mut amax = 0.0f32;
                for &v in &x[c0..c1] {
                    amax = amax.max(v.abs());
                }
                let d = amax / 127.0;
                let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
                x_scales8[b * 8 + lane] = d;
                for c in c0..c1 {
                    x_q8[c * 8 + lane] = (x[c] * inv).round().clamp(-127.0, 127.0) as i32;
                }
            }
        }
        unsafe {
            (self.fn_b8)(x_q8.as_ptr(), x_scales8.as_ptr(), y8.as_mut_ptr());
        }
    }
}

impl Drop for NativeArithLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}

fn read_elf_section_sizes(so_path: &Path) -> (usize, usize) {
    let Ok(out) = Command::new("size").args(["-A", so_path.to_str().unwrap()]).output() else {
        return (0, 0);
    };
    let txt = String::from_utf8_lossy(&out.stdout);
    let mut text = 0usize;
    let mut rodata = 0usize;
    for line in txt.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 2 {
            if parts[0] == ".text" {
                text = parts[1].parse().unwrap_or(0);
            } else if parts[0] == ".rodata" {
                rodata = parts[1].parse().unwrap_or(0);
            }
        }
    }
    (text, rodata)
}
