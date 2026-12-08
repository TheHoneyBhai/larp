//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(
        device: *mut c_void,
        adapter: *mut c_void,
        block: u64,
        best_fit: i32,
        heaps: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
    fn larp_d3d12ma_where(
        heaps: *mut c_void,
        texture: *mut c_void,
        heap: *mut u64,
        used: *mut u64,
        size: *mut u64,
        len: *mut u64,
        fuller: *mut i32,
    ) -> i32;
}

/// Where a texture placed here lies (`d3d12ma/shim.cpp` `larp_d3d12ma_where`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Where {
    /// Its heap, as a number.
    pub(crate) heap: u64,
    /// The bytes taken in that heap, the heap's size, and its own piece's.
    pub(crate) used: u64,
    pub(crate) size: u64,
    pub(crate) len: u64,
    /// Another heap of its pool holds more and has its piece's room left
    /// (perhaps in pieces).
    pub(crate) fuller: bool,
}

/// Where `texture` lies, if in a heap of the pools (not one of its own, nor
/// a texture not placed here); with `fuller`, whether a fuller heap has its
/// room (a pass over the heaps), else that is false.
pub(crate) fn where_is(texture: &ID3D12Resource, fuller: bool) -> Option<Where> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let mut w = Where { heap: 0, used: 0, size: 0, len: 0, fuller: false };
    let mut found = 0;
    let asked: *mut i32 = if fuller { &mut found } else { std::ptr::null_mut() };
    // SAFETY: the allocator is live for the run; a live texture; the out
    // pointers are ours (`asked` null: no pass).
    let pooled = unsafe {
        larp_d3d12ma_where(allocator.0, texture.as_raw(), &mut w.heap, &mut w.used, &mut w.size, &mut w.len, asked)
    };
    w.fuller = found != 0;
    (pooled != 0).then_some(w)
}

thread_local! {
    /// Textures made on this thread now are placed in the heaps there are
    /// or not at all ([`strict`]).
    static STRICT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with the textures it makes placed in the heaps there are or not
/// at all: a move of a texture into a fuller heap (`crate::mips` `compact`)
/// must never make a heap.
pub(crate) fn strict<R>(f: impl FnOnce() -> R) -> R {
    /// Back to normal placement however `f` ends (a panic too).
    struct Normal;
    impl Drop for Normal {
        fn drop(&mut self) {
            STRICT.with(|s| s.set(false));
        }
    }
    STRICT.with(|s| s.set(true));
    let _normal = Normal;
    f()
}

/// The size of a heap of the pools': textures of up to this are cut from
/// such heaps (the allocator's own default size for its heaps).
pub(crate) const BLOCK: u64 = 64 << 20;

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR
        .get_or_init(|| {
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let mut allocator = std::ptr::null_mut();
                    // Best fit only with the packer (`LARP_TEX_COMPACT=1`).
                    let best_fit = crate::mips::packer_on().into();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), BLOCK, best_fit, &mut allocator)
                        .ok()?;
                    Ok(Allocator(allocator))
                })()
            };
            match made {
                Ok(allocator) => {
                    tracing::info!(
                        "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the \
                         layer's pools, a heap made while the card's budget allows",
                        BLOCK >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow: i32 = if STRICT.with(std::cell::Cell::get) { 2 } else { crate::cardmem::may_grow(BLOCK).into() };
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            grow,
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        // A move finding no room is no error ([`strict`]).
        if grow == 2 {
            return None;
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

#[cfg(test)]
mod tests {
    use super::{STRICT, strict};

    #[test]
    fn strict_placement_holds_only_inside_and_only_on_its_thread() {
        assert!(!STRICT.with(std::cell::Cell::get));
        let inside = strict(|| {
            // Another thread making textures now may still make a heap.
            let other = std::thread::spawn(|| STRICT.with(std::cell::Cell::get)).join().unwrap();
            (STRICT.with(std::cell::Cell::get), other)
        });
        assert_eq!(inside, (true, false));
        assert!(!STRICT.with(std::cell::Cell::get), "back to normal placement after");
        // A panic inside leaves it normal too.
        assert!(std::panic::catch_unwind(|| strict(|| panic!("making failed"))).is_err());
        assert!(!STRICT.with(std::cell::Cell::get), "back to normal placement after a panic");
    }

    unsafe extern "C" {
        fn larp_d3d12ma_test_count_fault() -> i32;
    }

    /// The shim's heap counts when their allocation fails (fault injected in
    /// `d3d12ma/shim.cpp`): no exception leaves the C++ side, nothing is
    /// counted, and the counts work again after.
    #[test]
    fn a_failing_heap_count_returns_cleanly_and_counts_nothing() {
        // SAFETY: a test function of the shim's with no arguments, no device.
        // A bit a step: failed, nothing counted, counts again, taken off.
        assert_eq!(unsafe { larp_d3d12ma_test_count_fault() }, 0b1111);
    }
}
