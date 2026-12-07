//! Ours (Dec 8): oversized mesh output signatures linked against the paired
//! pixel program. Ported from Darner (`darner-shader/src/emit/mesh_link.rs`,
//! GPL-3, Darner PR #4672), adapted to this tree.
//!
//! The title declares 71 mesh programs (ped skin, fire, spatter, decal and
//! mirror transforms) with 128 vertices of 65 to 71 scalars. Its compiler
//! counts a 16-bit one as two bytes; D3D12 counts every one as four, so they
//! pass the 32 KiB of mesh outputs (the validator refuses them; NVIDIA's
//! driver takes them, at a cost in the outputs' on-chip room per group:
//! these are the skinned characters a fight is full of). The maxima cannot
//! come down instead: lane n writes vertex n of the title's own meshlet. What
//! can go is what the pixel program of the pipeline never reads: all 85 pairs
//! the title makes with these programs fit that way.
//!
//! Done after the original exports are translated, so the half packing and
//! all root bindings are the same for every use of the same title shader.
//! `LARP_MESH_LINK=0` turns it off.
use super::{
    HostShader,
    container::{self, SigElement},
    shader::Shader,
};
use crate::dxbc::u32_at;
use crate::{Container, FourCC, ShaderError};

/// Whether an oversized mesh program is linked to its pixel program: on,
/// `LARP_MESH_LINK=0` turns it off.
pub fn mesh_link_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MESH_LINK").is_none_or(|v| v != "0"))
}

/// Whether a translated mesh program's outputs pass D3D12's 32 KiB (so it is
/// to be linked to the pixel program of each pipeline).
pub fn mesh_requires_link(dxil: &[u8]) -> Result<bool, ShaderError> {
    let c = Container::parse(dxil)?;
    let Some(psv) = c.part(FourCC::PSV0) else {
        return Ok(false);
    };
    let limits = u32_at(psv.data, 16)?;
    let bytes = |tag, limit: u32| -> Result<u64, ShaderError> {
        let Some(part) = c.part(tag) else {
            return Ok(0);
        };
        let data = part.data;
        let count = u32_at(data, 0)? as usize;
        let start = u32_at(data, 4)? as usize;
        let rows = data
            .get(start..)
            .and_then(|s| s.get(..count.checked_mul(32)?))
            .ok_or(ShaderError::Malformed("truncated mesh signature"))?;
        let scalars: u64 = rows.chunks_exact(32).map(|r| u64::from(r[24].count_ones())).sum();
        Ok(4 * scalars * u64::from(limit).next_multiple_of(32))
    };
    Ok(bytes(FourCC::OSG1, limits & 0xffff)? + bytes(FourCC::PSG1, limits >> 16)? > container::MESH_OUTPUT_LIMIT)
}

/// The mesh program of `source` for a pipeline whose pixel program is the
/// translated `pixel` (None: a depth-only draw): its outputs pruned to what
/// that one reads. An error where it still passes the limit.
pub fn link_mesh(source: &[u8], pixel: Option<&[u8]>) -> Result<HostShader, ShaderError> {
    let mut inputs = Vec::new();
    if let Some(pixel) = pixel {
        let c = Container::parse(pixel)?;
        if let Some(part) = c.part(FourCC::ISG1) {
            inputs = super::signature(part.data)?;
            let base = u32_at(part.data, 4)? as usize;
            for (i, input) in inputs.iter_mut().enumerate() {
                let byte = *part.data.get(base + i * 32 + 25).ok_or(ShaderError::Malformed("truncated pixel signature"))?;
                input.usage = byte >> input.col;
            }
        }
    }
    let linked = scoped(inputs, || super::translate(source))?;
    if mesh_requires_link(&linked.dxil)? {
        return Err(ShaderError::Unsupported { offset: 0, what: "live mesh outputs exceed the 32 KiB limit" });
    }
    Ok(linked)
}

/// The pixel program of `source` for a linked pair: its unread generic
/// inputs removed and the rest narrowed to their live prefix, as on the
/// linked mesh program. With `quad_masked`, its quad mask variant.
pub fn link_pixel(source: &[u8], quad_masked: bool) -> Result<HostShader, ShaderError> {
    scoped(Vec::new(), || if quad_masked { super::translate_quad_masked(source) } else { super::translate(source) })
}

// Lowering may retry with another control-flow form: the link holds across
// those attempts, and the caller's is restored on the way out.
thread_local! {
    static INPUTS: std::cell::RefCell<Option<Vec<SigElement>>> = const { std::cell::RefCell::new(None) };
}

fn scoped<R>(inputs: Vec<SigElement>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Vec<SigElement>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            INPUTS.set(self.0.take());
        }
    }
    let _restore = Restore(INPUTS.replace(Some(inputs)));
    f()
}

/// At the end of lowering: a linked translation's signatures pruned
/// (nothing when no link is asked for).
pub(super) fn apply(shader: &mut Shader) {
    INPUTS.with_borrow(|scope| {
        let Some(inputs) = scope else { return };
        if shader.pixel {
            let mut map = Vec::with_capacity(shader.inputs.len());
            let mut next = 0;
            shader.inputs.retain_mut(|i| {
                if i.kind == 0 {
                    i.cols = i.cols.min((8 - i.usage.leading_zeros()) as u8);
                }
                let keep = i.cols != 0;
                map.push(keep.then_some((next, i.cols)));
                next += u32::from(keep);
                keep
            });
            shader.m.link_signature_ops(&[], &[], &map);
        } else if shader.mesh.is_some() {
            link_outputs(shader, inputs);
        }
    });
}

fn link_outputs(shader: &mut Shader, inputs: &[SigElement]) {
    let prune = |outputs: &mut Vec<SigElement>| {
        let mut map = Vec::with_capacity(outputs.len());
        let mut next = 0;
        outputs.retain_mut(|o| {
            if o.kind == 0 {
                let used = inputs
                    .iter()
                    .filter(|i| i.kind == 0 && i.index == o.index && i.name.eq_ignore_ascii_case(&o.name))
                    .map(|i| i.usage)
                    .fold(0u8, |a, b| a | b);
                o.cols = o.cols.min((8 - used.leading_zeros()) as u8);
                o.usage &= ((1u16 << o.cols) - 1) as u8;
            }
            let keep = o.cols != 0;
            map.push(keep.then_some((next, o.cols)));
            next += u32::from(keep);
            keep
        });
        map
    };
    let vertex = prune(&mut shader.outputs);
    let primitive = prune(&mut shader.prims);
    shader.m.link_signature_ops(&vertex, &primitive, &[]);
}
