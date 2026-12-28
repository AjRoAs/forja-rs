//! Collective operations through NCCL and RCCL, the libraries of NVIDIA and AMD.
//!
//! They know the links between cards and add the values up on the way. RCCL copies the interface of
//! NCCL, names included, so one table covers both. Without the library, forja copies from card to
//! card and adds up in kernels of its own. Every rank uses one card; two ranks on the same one need
//! `NCCL_MULTI_RANK_GPU_ENABLE=1` and a recent NCCL.

use super::cuda_hip::rocm_library;
use super::*;
use crate::backend::dynlib::{self, api};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

/// What the ranks of a communicator share to find each other.
pub(crate) type Id = [u8; 128];
type Handle = *mut c_void;

/// `ncclUniqueId`, which goes by value.
#[repr(C)]
#[derive(Clone, Copy)]
struct UniqueId(Id);

api!(Functions {
    new_id = "ncclGetUniqueId": unsafe extern "C" fn(*mut UniqueId) -> c_int,
    join = "ncclCommInitRank": unsafe extern "C" fn(*mut Handle, c_int, UniqueId, c_int) -> c_int,
    leave = "ncclCommDestroy": unsafe extern "C" fn(Handle) -> c_int,
    begin = "ncclGroupStart": unsafe extern "C" fn() -> c_int,
    end = "ncclGroupEnd": unsafe extern "C" fn() -> c_int,
    all_reduce = "ncclAllReduce": unsafe extern "C" fn(u64, u64, usize, c_int, c_int, Handle, Handle) -> c_int,
    reduce_scatter = "ncclReduceScatter": unsafe extern "C" fn(u64, u64, usize, c_int, c_int, Handle, Handle) -> c_int,
    all_gather = "ncclAllGather": unsafe extern "C" fn(u64, u64, usize, c_int, Handle, Handle) -> c_int,
    broadcast = "ncclBroadcast": unsafe extern "C" fn(u64, u64, usize, c_int, c_int, Handle, Handle) -> c_int,
    error = "ncclGetErrorString": unsafe extern "C" fn(c_int) -> *const c_char,
});

pub struct Library(Functions);

impl Library {
    /// The one for an API, looked for once.
    pub(super) fn of(api: &str) -> Option<&'static Library> {
        static NCCL: OnceLock<Option<Library>> = OnceLock::new();
        static RCCL: OnceLock<Option<Library>> = OnceLock::new();
        let load = |lib| Functions::load(lib).map(Library).ok();
        let library = if api == "CUDA" {
            let names = ["libnccl.so.2", "libnccl.so"].map(PathBuf::from);
            NCCL.get_or_init(|| dynlib::open("NCCL", &names).ok().and_then(load))
        } else {
            let names = ["librccl.so.1", "librccl.so"];
            RCCL.get_or_init(|| rocm_library("RCCL", &names).ok().and_then(load))
        };
        library.as_ref()
    }

    fn check(&self, what: &str, status: c_int) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: a constant string for any number.
        let why = unsafe { CStr::from_ptr((self.0.error)(status)) }.to_string_lossy();
        Err(Error::Device(format!(
            "{what}: {why} (NCCL_DEBUG=INFO tells more)"
        )))
    }
}

/// A collective operation, seen from one rank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Exchange {
    /// The sum of the buffers of all.
    Sum(DType),
    /// The piece of that sum with the number of the rank.
    SumPiece(DType),
    /// The buffers of all, in order.
    Gather,
    /// The buffer of a rank.
    From(usize),
}

/// Words per element and the number of a type in the library.
fn kind(ty: DType) -> Option<(usize, c_int)> {
    match ty {
        DType::I32 => Some((1, 2)),
        DType::F32 => Some((1, 7)),
        DType::F64 => Some((2, 8)),
        _ => None,
    }
}

impl Exchange {
    /// Whether the library adds this type up.
    fn runs(self) -> bool {
        match self {
            Exchange::Sum(ty) | Exchange::SumPiece(ty) => kind(ty).is_some(),
            _ => true,
        }
    }
    fn out_words(self, words: usize, size: usize) -> usize {
        match self {
            Exchange::Sum(_) | Exchange::From(_) => words,
            Exchange::SumPiece(_) => words / size,
            Exchange::Gather => words * size,
        }
    }
}

/// The place of a card in a group of them.
pub(crate) struct Comm {
    lib: &'static Library,
    handle: Handle,
    stream: Handle,
    size: usize,
    /// Of the card, which must be current to leave.
    owner: Arc<Memory>,
}

// SAFETY: a communicator may move between threads, and only one at a time uses it.
unsafe impl Send for Comm {}

impl Drop for Comm {
    fn drop(&mut self) {
        // Waiting also makes the card current.
        if self.owner.driver.sync().is_ok() {
            // SAFETY: made by `join_group`, and nothing uses it any more.
            unsafe { (self.lib.0.leave)(self.handle) };
        }
    }
}

impl Native {
    /// The library, with the card current on this thread.
    fn ccl(&self) -> Result<&'static Library> {
        let missing = || Error::Device("no NCCL or RCCL on this machine".into());
        self.0.driver.ccl().ok_or_else(missing)
    }

    pub(crate) fn has_ccl(&self) -> bool {
        self.ccl().is_ok()
    }

    /// What tells the card of `rank` from those of others, also on other machines. Two ranks on one card
    /// have the same, unless they may share it. Without an answer of the driver, all have the same.
    pub(crate) fn place(&self, rank: usize) -> Vec<u8> {
        if cards_are_shared() {
            return format!("rank {rank}").into_bytes();
        }
        let machine = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap_or_default();
        let card = self.0.driver.address().map(|a| format!("{} {a}", machine.trim()));
        card.unwrap_or_default().into_bytes()
    }

    /// An identity for a new group, made by one of its ranks for all.
    pub(crate) fn new_group(&self) -> Result<Id> {
        let lib = self.ccl()?;
        let mut id = UniqueId([0; 128]);
        // SAFETY: a valid out pointer.
        lib.check("ncclGetUniqueId", unsafe { (lib.0.new_id)(&mut id) })?;
        Ok(id.0)
    }

    /// Waits for the other ranks to join too.
    pub(crate) fn join_group(&self, id: Id, rank: usize, size: usize) -> Result<Comm> {
        let lib = self.ccl()?;
        let stream = self.0.driver.stream()? as Handle;
        let mut handle = std::ptr::null_mut();
        // SAFETY: a valid out pointer, with the card current on this thread.
        let status =
            unsafe { (lib.0.join)(&mut handle, size as c_int, UniqueId(id), rank as c_int) };
        lib.check("ncclCommInitRank", status)?;
        Ok(Comm {
            lib,
            handle,
            stream,
            size,
            owner: self.0.clone(),
        })
    }

    /// Launches one operation over the first `words` of `a`. The other ranks have to launch the
    /// same one.
    pub(crate) fn exchange(
        &self,
        comm: &Comm,
        what: Exchange,
        a: &Buf,
        words: usize,
    ) -> Result<Buf> {
        let out = self.alloc(what.out_words(words, comm.size));
        // What the profiler holds back has to run first.
        let _free = self.0.driver.unheld();
        let f = &self.ccl()?.0;
        let (from, to, handle, stream) = (raw(a), out.mem, comm.handle, comm.stream);
        const SUM: c_int = 0;
        const WORD: c_int = 3;
        let of = |ty| kind(ty).ok_or_else(|| Error::Device(format!("no collective sum of {ty:?}")));
        // SAFETY: the signatures of nccl.h, and buffers of the lengths that the operations take.
        let status = unsafe {
            match what {
                Exchange::Sum(ty) => {
                    let (each, ty) = of(ty)?;
                    (f.all_reduce)(from, to, words / each, ty, SUM, handle, stream)
                }
                Exchange::SumPiece(ty) => {
                    let (each, ty) = of(ty)?;
                    (f.reduce_scatter)(from, to, words / each / comm.size, ty, SUM, handle, stream)
                }
                Exchange::Gather => (f.all_gather)(from, to, words, WORD, handle, stream),
                Exchange::From(root) => {
                    (f.broadcast)(from, to, words, WORD, root as c_int, handle, stream)
                }
            }
        };
        comm.lib.check("collective operation", status)?;
        Ok(Arc::new(out))
    }
}

/// Whether the user lets several ranks use one card. Otherwise NCCL refuses, and RCCL waits for ever.
fn cards_are_shared() -> bool {
    std::env::var("NCCL_MULTI_RANK_GPU_ENABLE").is_ok_and(|v| v == "1")
}

/// The groups that this program has made of its own cards; `None` where the library refused.
type Groups = HashMap<Vec<Peer>, Option<Vec<Comm>>>;

/// One operation among cards of this program, each with its buffer of `words`. `None` without the
/// library, or if two of them are the same card without `NCCL_MULTI_RANK_GPU_ENABLE=1`.
pub(crate) fn exchange_all(
    cards: &[&Native],
    bufs: &[Buf],
    what: Exchange,
    words: usize,
) -> Option<Vec<Buf>> {
    static GROUPS: OnceLock<Mutex<Groups>> = OnceLock::new();
    let peers: Vec<Peer> = cards.iter().filter_map(|c| c.0.driver.peer()).collect();
    let repeated = !cards_are_shared() && (1..peers.len()).any(|i| peers[..i].contains(&peers[i]));
    let alike = peers.len() == cards.len() && peers.iter().all(|p| p.api == peers[0].api);
    if cards.len() < 2 || repeated || !alike || !what.runs() || !cards[0].has_ccl() {
        return None;
    }
    let mut groups = lock(GROUPS.get_or_init(Default::default));
    let comms = groups.entry(peers).or_insert_with(|| {
        let id = cards[0].new_group().ok()?;
        // Joining waits for the others, so each does it in a thread.
        std::thread::scope(|s| {
            let threads: Vec<_> = (cards.iter().enumerate())
                .map(|(i, card)| s.spawn(move || card.join_group(id, i, cards.len())))
                .collect();
            threads.into_iter().map(|t| t.join().ok()?.ok()).collect()
        })
    });
    let comms = comms.as_ref()?;
    let lib = comms[0].lib;
    // SAFETY: closed below, on this thread.
    lib.check("ncclGroupStart", unsafe { (lib.0.begin)() })
        .ok()?;
    let ranks = cards.iter().zip(comms).zip(bufs);
    let out: Result<Vec<Buf>> = ranks
        .map(|((card, comm), buf)| card.exchange(comm, what, buf, words))
        .collect();
    // SAFETY: opened above.
    let ended = lib.check("ncclGroupEnd", unsafe { (lib.0.end)() });
    Some(
        out.and_then(|out| ended.map(|()| out))
            .unwrap_or_else(|e| fail(e)),
    )
}
