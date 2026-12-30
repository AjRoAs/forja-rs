//! Kernels for DX12, compiled here because wgpu lets the compiler of HLSL reorder sums and forget NaN and -0.
//!
//! naga writes the HLSL with the options and the registers that wgpu gives it, and the compiler that comes with
//! Windows turns it into code with the arithmetic of IEEE. wgpu takes that code as it is, so the layout of the
//! bindings, which it can no longer read from the shader, is made here too. The code is kept on disk.

use super::super::cache::Entry;
use libloading::{Library, Symbol};
use std::borrow::Cow;
use std::collections::HashSet;
use std::ffi::{c_char, c_void};
use std::sync::OnceLock;
use wgpu::naga;

/// `D3DCOMPILE_ENABLE_STRICTNESS`, as wgpu, and `D3DCOMPILE_IEEE_STRICTNESS`.
const FLAGS: u32 = 1 << 11 | 1 << 13;
/// Functions that count on an `fma` rounded once: the numbers of a seed, and what is left of a variance in
/// `paired.rs`. Their shaders have it only for single numbers, not for vectors.
const ONCE: [&str; 2] = ["fn random_", "fn left("];

#[repr(C)]
struct Blob {
    methods: *const BlobMethods,
}

/// `ID3DBlob` of `d3dcommon.h`.
#[repr(C)]
struct BlobMethods {
    query: *const c_void,
    add: *const c_void,
    release: unsafe extern "system" fn(*mut Blob) -> u32,
    data: unsafe extern "system" fn(*mut Blob) -> *const u8,
    size: unsafe extern "system" fn(*mut Blob) -> usize,
}

/// `D3DCompile` of `d3dcompiler.h`.
type Compile = unsafe extern "system" fn(
    source: *const c_void,
    size: usize,
    name: *const c_char,
    macros: *const c_void,
    include: *const c_void,
    entry: *const c_char,
    target: *const c_char,
    flags: u32,
    effects: u32,
    code: *mut *mut Blob,
    errors: *mut *mut Blob,
) -> i32;

/// The bytes of a blob, which is released.
fn take(blob: *mut Blob) -> Vec<u8> {
    if blob.is_null() {
        return Vec::new();
    }
    // SAFETY: a blob that the compiler has just given, with its only reference.
    unsafe {
        let methods = &*(*blob).methods;
        let bytes = std::slice::from_raw_parts((methods.data)(blob), (methods.size)(blob)).to_vec();
        (methods.release)(blob);
        bytes
    }
}

fn compile(hlsl: &str) -> Result<Vec<u8>, String> {
    static LIBRARY: OnceLock<Result<Library, String>> = OnceLock::new();
    // SAFETY: a library of Windows, which wgpu loads too.
    let library = LIBRARY.get_or_init(|| unsafe { Library::new("d3dcompiler_47.dll") }.map_err(|e| e.to_string()));
    let library = library.as_ref().map_err(String::clone)?;
    let (mut code, mut errors) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: the signature is that of the header, and all that it reads outlives the call.
    let status = unsafe {
        let run: Symbol<Compile> = library.get(b"D3DCompile\0").map_err(|e| e.to_string())?;
        let none = std::ptr::null::<c_void>();
        let (source, entry, target) = (hlsl.as_ptr().cast(), c"main".as_ptr(), c"cs_5_1".as_ptr());
        run(source, hlsl.len(), none.cast(), none, none, entry, target, FLAGS, 0, &mut code, &mut errors)
    };
    let (code, errors) = (take(code), take(errors));
    if status < 0 {
        return Err(format!("{status:#x}: {}", String::from_utf8_lossy(&errors)));
    }
    Ok(code)
}

/// `a * b + c` rounded once, which `mad` does not promise: the error of the product and that of the sum are found
/// exactly, and added with the last bit telling whether something was lost (Boldo and Melquiond, "Emulation of
/// a FMA and correctly rounded sums"). Halves of 12 bits, so that it does not matter if the driver joins a product
/// and a sum. Not for results near the ends of the range, which are left to `mad`.
const FUSED: &str = "
float hidden(float x, uint hide) { return asfloat(asuint(x) ^ hide); }
float fused(float a, float b, float c)
{
    precise float p = a * b;
    if (!(abs(p) < 1e30 && abs(c) < 1e30)) { return mad(a, b, c); }
    // 0, but the drivers do not know. They take `(c + low) - c` for `low`, also where they are told not to.
    uint hide = asuint(p) == 0x7fc00001u ? 1u : 0u;
    p = hidden(p, hide);
    precise float ah = asfloat(asuint(a) & 0xfffff000u);
    precise float bh = asfloat(asuint(b) & 0xfffff000u);
    precise float al = a - ah;
    precise float bl = b - bh;
    precise float low = (((ah * bh - p) + ah * bl) + al * bh) + al * bl;
    precise float t = hidden(c + low, hide);
    precise float u = hidden(t - c, hide);
    precise float tl = (c - (t - u)) + (low - u);
    precise float v = hidden(p + t, hide);
    u = hidden(v - p, hide);
    precise float vl = (p - (v - u)) + (t - u);
    precise float z = hidden(tl + vl, hide);
    u = hidden(z - tl, hide);
    precise float rest = (tl - (z - u)) + (vl - u);
    if (rest != 0.0 && (asuint(z) & 1u) == 0u) {
        z = asfloat((rest > 0.0) == (z > 0.0) ? asuint(z) + 1u : asuint(z) - 1u);
    }
    return v + z;
}
";
/// That of NVIDIA, whose `mad` rounds once if it is of single numbers that the driver knows nothing about, and whose
/// driver breaks the sums above one time in thousands. Neither has an error in 8 million cases on its own card.
const NVIDIA: &str = "
float hidden(float x, uint hide) { return asfloat(asuint(x) ^ hide); }
float fused(float a, float b, float c)
{
    uint hide = asuint(b) == 0x7fc00001u ? 1u : 0u;
    precise float y = mad(hidden(a, hide), hidden(b, hide), hidden(c, hide));
    return y;
}
";

/// `f16tof32` with whole numbers. The driver of a Radeon joins that one with the product that follows as
/// `fma(x, y, +0)`, which makes 0 of a -0, and with a sum as an `fma` that the kernel did not ask for.
const HALF: &str = "
float half_value(uint x)
{
    uint a = x & 0x7fffu;
    uint wide = a < 0x400u ? asuint(float(a) * 5.9604645e-8) : (a << 13) + (a < 0x7c00u ? 0x38000000u : 0x70000000u);
    return asfloat(wide | (x & 0x8000u) << 16);
}
";

/// What naga wrote without what the compiler of Windows computes another way. It reads the element `i` of a vector
/// of floats as the product by a vector with a 1 there, where a NaN or an infinity beside it counts and -0 is 0,
/// but not that of a vector of integers. `once` is for the kernels that count on an `fma` rounded once.
fn exact(hlsl: &str, once: bool, nvidia: bool) -> String {
    let mut out = String::with_capacity(hlsl.len() + FUSED.len() + HALF.len());
    // The vectors of floats of the function.
    let mut vectors = HashSet::new();
    for line in hlsl.lines() {
        if line == "}" {
            vectors.clear();
        }
        for kind in ["float2 ", "float3 ", "float4 "] {
            for (at, _) in line.match_indices(kind) {
                let rest = &line[at + kind.len()..];
                let end = rest.find(|c: char| !c.is_alphanumeric() && c != '_').unwrap_or(rest.len());
                if !rest[end..].starts_with(['[', '(']) {
                    vectors.insert(&rest[..end]);
                }
            }
        }
        // Each load is a line of its own.
        let load = line.trim_start().starts_with("float ").then(|| line.split_once(" = ")).flatten();
        match load.and_then(|(to, from)| Some((to, from.split_once('[')?))) {
            Some((to, (name, index))) if vectors.contains(name) => {
                out += &format!("{to} = asfloat(asuint({name})[{});", index.trim_end_matches(';'));
            }
            _ => out += line,
        }
        out.push('\n');
    }
    if once {
        out = if nvidia { NVIDIA } else { FUSED }.to_string() + &out.replace("mad(", "fused(");
    }
    if !nvidia && out.contains("f16tof32(") {
        out = HALF.to_string() + &out.replace("f16tof32(", "half_value(");
    }
    out
}

/// The pipeline of a shader in WGSL whose bindings are buffers of group 0. `checked` keeps its indices inside and
/// its loops finite, `zeroed` clears the shared memory first, and `moving` is the binding with a dynamic offset.
pub(super) fn pipeline(
    device: &wgpu::Device,
    key: &str,
    source: &str,
    [checked, zeroed]: [bool; 2],
    moving: Option<u32>,
    cache: Option<Entry>,
) -> wgpu::ComputePipeline {
    use naga::back::hlsl;
    let wrong = |what: &str, e: &dyn std::fmt::Display| -> ! { panic!("{what} of {key}: {e}\n{source}") };
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| wrong("wgsl", &e.emit_to_string(source)));
    let mut buffers: Vec<_> = (module.global_variables.iter())
        .filter_map(|(_, v)| Some((v.binding?, v.space)))
        .collect();
    buffers.sort_by_key(|(at, _)| at.binding);
    let mut options = hlsl::Options {
        fake_missing_bindings: false,
        zero_initialize_workgroup_memory: zeroed,
        restrict_indexing: checked,
        force_loop_bounding: checked,
        ..Default::default()
    };
    // As wgpu-hal numbers them: a count for each kind of register, in the order of the bindings. A uniform with a
    // dynamic offset goes after the others.
    let [mut constants, mut read, mut written] = [0; 3];
    let mut entries = Vec::new();
    buffers.sort_by_key(|(at, _)| Some(at.binding) == moving);
    for (at, space) in buffers {
        let (ty, register) = match space {
            naga::AddressSpace::Uniform => (wgpu::BufferBindingType::Uniform, &mut constants),
            naga::AddressSpace::Storage { access } if access.contains(naga::StorageAccess::STORE) => {
                (wgpu::BufferBindingType::Storage { read_only: false }, &mut written)
            }
            _ => (wgpu::BufferBindingType::Storage { read_only: true }, &mut read),
        };
        let has_dynamic_offset = moving == Some(at.binding);
        let target = hlsl::BindTarget { register: *register, restrict_indexing: has_dynamic_offset, ..Default::default() };
        options.binding_map.insert(at, target);
        *register += 1;
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: at.binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset, min_binding_size: None },
            count: None,
        });
    }
    // Where wgpu writes the number of groups.
    options.special_constants_binding = Some(hlsl::BindTarget { register: constants, ..Default::default() });
    let code = cache.as_ref().and_then(Entry::load).unwrap_or_else(|| {
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
        let found = validator.validate(&module).unwrap_or_else(|e| wrong("shader", &format!("{e:?}")));
        let entry = hlsl::PipelineOptions {
            entry_point: Some((naga::ShaderStage::Compute, "main".into())),
            ..Default::default()
        };
        let mut text = String::new();
        let mut writer = hlsl::Writer::new(&mut text, &options, &entry);
        writer.write(&module, &found, None).unwrap_or_else(|e| wrong("hlsl", &e));
        let nvidia = device.adapter_info().vendor == 0x10de;
        let once = ONCE.iter().any(|f| source.contains(f));
        let code = compile(&exact(&text, once, nvidia)).unwrap_or_else(|e| wrong("code", &e));
        if let Some(cache) = &cache {
            cache.store(code.clone());
        }
        code
    });
    let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(key), entries: &entries });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(key),
        bind_group_layouts: &[Some(&group)],
        immediate_size: 0,
    });
    let desc = wgpu::ShaderModuleDescriptorPassthrough {
        label: Some(key),
        entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
            name: Cow::Borrowed("main"),
            workgroup_size: module.entry_points[0].workgroup_size.into(),
        }]),
        dxil: Some(Cow::Owned(code)),
        ..Default::default()
    };
    // SAFETY: code that the compiler of Windows made of a shader that naga has checked, for the layout above.
    let module = unsafe { device.create_shader_module_passthrough(desc) };
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(key),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_of_a_vector_are_read_as_bits() {
        let hlsl = "float f(float4 v, uint i)
{
    float4 r[2] = (float4[2])0;
    float4 y = v;
    float _e1 = y[min(uint(i), 3u)];
    float _e2 = v[i];
    float4 _e3 = r[i];
    float _e4 = mad(_e1, _e2, _e3.x);
    return _e4 + f16tof32(i);
}
float g(float y[4], uint i)
{
    float _e1 = y[i];
    return _e1;
}
";
        let want = hlsl.replace("y[min(uint(i), 3u)];", "asfloat(asuint(y)[min(uint(i), 3u)]);");
        let want = want.replace("= v[i];", "= asfloat(asuint(v)[i]);");
        assert_eq!(exact(hlsl, false, true), want);
        for nvidia in [false, true] {
            assert!(compile(&(exact(hlsl, true, nvidia) + "[numthreads(1, 1, 1)] void main() {}")).is_ok());
        }
    }
}
