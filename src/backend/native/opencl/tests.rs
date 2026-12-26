//! A card without room, as the driver of NVIDIA behaves: a buffer gets its memory when it is first
//! used, and a launch that finds none returns 0 and does nothing. The rest is the real driver, so
//! nobody else's memory is filled.

use super::*;
use crate::{Device, Tensor, attempt};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Card {
    real: &'static Cl,
    /// Bytes of each buffer, and whether it has its memory.
    buffers: HashMap<usize, (usize, bool)>,
    /// Buffers of each kernel by argument.
    args: HashMap<(usize, c_uint), usize>,
    room: usize,
    dropped: usize,
    /// Kernels to refuse, as a card without room for their program does.
    refuse: usize,
}

static CARD: Mutex<Option<Card>> = Mutex::new(None);

fn card<T>(f: impl FnOnce(&mut Card) -> T) -> T {
    f(lock(&CARD)
        .as_mut()
        .expect("set before the device is opened"))
}

impl Card {
    /// Gives a buffer its memory. False if there is no room.
    fn back(&mut self, mem: usize) -> bool {
        let Some((bytes, backed)) = self.buffers.get_mut(&mem) else {
            return true;
        };
        if !*backed {
            if *bytes > self.room {
                return false;
            }
            self.room -= *bytes;
            *backed = true;
        }
        true
    }
}

unsafe extern "system" fn buffer(
    context: Handle,
    flags: u64,
    bytes: usize,
    host: Handle,
    status: *mut Status,
) -> Handle {
    // SAFETY: the arguments of the caller, here and below.
    let mem = unsafe { (card(|c| c.real.buffer))(context, flags, bytes, host, status) };
    card(|c| c.buffers.insert(mem as usize, (bytes, false)));
    mem
}

unsafe extern "system" fn release(mem: Handle) -> Status {
    let real = card(|c| {
        if let Some((bytes, true)) = c.buffers.remove(&(mem as usize)) {
            c.room += bytes;
        }
        c.real.release
    });
    unsafe { real(mem) }
}

unsafe extern "system" fn kernel(
    program: Handle,
    name: *const c_char,
    status: *mut Status,
) -> Handle {
    let real = card(|c| {
        let refused = c.refuse > 0;
        c.refuse -= refused as usize;
        (!refused).then_some(c.real.kernel)
    });
    match real {
        Some(real) => unsafe { real(program, name, status) },
        None => {
            unsafe { *status = NO_SUCH_KERNEL };
            std::ptr::null_mut()
        }
    }
}

unsafe extern "system" fn set_arg(
    kernel: Handle,
    at: c_uint,
    size: usize,
    value: *const c_void,
) -> Status {
    if size == size_of::<Handle>() {
        // SAFETY: that many bytes, as the caller says.
        let mem = unsafe { value.cast::<usize>().read_unaligned() };
        card(|c| c.args.insert((kernel as usize, at), mem));
    }
    unsafe { (card(|c| c.real.set_arg))(kernel, at, size, value) }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn run(
    queue: Handle,
    kernel: Handle,
    dims: c_uint,
    offset: *const usize,
    global: *const usize,
    local: *const usize,
    count: c_uint,
    wait: Handle,
    event: Handle,
) -> Status {
    let real = card(|c| {
        let of =
            |(&(k, _), &mem): (&(usize, c_uint), &usize)| (k == kernel as usize).then_some(mem);
        let mems: Vec<usize> = c.args.iter().filter_map(of).collect();
        let fits = mems.into_iter().all(|m| c.back(m));
        c.dropped += !fits as usize;
        fits.then_some(c.real.run)
    });
    real.map_or(0, |run| unsafe {
        run(
            queue, kernel, dims, offset, global, local, count, wait, event,
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn read(
    queue: Handle,
    mem: Handle,
    block: c_uint,
    at: usize,
    bytes: usize,
    to: *mut c_void,
    count: c_uint,
    wait: Handle,
    event: Handle,
) -> Status {
    match card(|c| c.back(mem as usize).then_some(c.real.read)) {
        Some(read) => unsafe { read(queue, mem, block, at, bytes, to, count, wait, event) },
        None => -4,
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn write(
    queue: Handle,
    mem: Handle,
    block: c_uint,
    at: usize,
    bytes: usize,
    from: *const c_void,
    count: c_uint,
    wait: Handle,
    event: Handle,
) -> Status {
    match card(|c| c.back(mem as usize).then_some(c.real.write)) {
        Some(write) => unsafe { write(queue, mem, block, at, bytes, from, count, wait, event) },
        None => -4,
    }
}

/// Eight threads with room for some of them: what does not fit is an error, and what gives values
/// gives the right ones.
#[test]
fn a_full_card_gives_errors_and_no_wrong_values() {
    let asked = std::env::var("FORJA_TEST_DEVICES").ok();
    if asked.as_ref().is_some_and(|a| !a.contains("opencl")) {
        return;
    }
    let real = match cl() {
        Ok(cl) if !gpus(cl).is_empty() => cl,
        _ => return assert!(asked.is_none(), "no OpenCL GPU"),
    };
    let start = Card {
        real,
        buffers: HashMap::new(),
        args: HashMap::new(),
        room: usize::MAX,
        dropped: 0,
        refuse: 0,
    };
    *lock(&CARD) = Some(start);
    let lazy = Box::leak(Box::new(Cl {
        buffer,
        release,
        kernel,
        set_arg,
        run,
        read,
        write,
        ..*real
    }));
    let dev = Device::external(open(lazy, 0).unwrap());
    // Kernels and constants, which all of them share.
    let compute = |len: usize, value: f32| {
        attempt(|| {
            let x = Tensor::from_vec(vec![value; len], &[len], &dev);
            let y = (&x * 2.0).reshape(&[len / 64, 64]).cumsum(1, false, false);
            let z = &y.sum_axis(0) + 1.0;
            (y.to_vec(), z.to_vec())
        })
    };
    compute(64, 1.0).unwrap();
    dev.release_memory().unwrap();
    card(|c| c.room = 40 << 20);

    let [right, wrong, full] = [(); 3].map(|()| AtomicUsize::new(0));
    std::thread::scope(|s| {
        for t in 0..8 {
            let (compute, right, wrong, full) = (&compute, &right, &wrong, &full);
            s.spawn(move || {
                for i in 0..12 {
                    // From 1 to 12 MiB for each of several buffers.
                    let (rows, value) = (((t + i) % 12 + 1) << 12, (t + 8 * i + 1) as f32);
                    let count = match compute(64 * rows, value) {
                        Ok((y, z)) => {
                            let sums = y
                                .iter()
                                .enumerate()
                                .all(|(j, &v)| v == 2.0 * value * (j % 64 + 1) as f32);
                            let want = |j: usize| 2.0 * value * (j + 1) as f32 * rows as f32 + 1.0;
                            let totals = z
                                .iter()
                                .enumerate()
                                .all(|(j, &v)| (v - want(j)).abs() <= 1e-4 * want(j));
                            if sums && totals { right } else { wrong }
                        }
                        Err(Error::OutOfMemory(_)) => full,
                        Err(e) => panic!("{e}"),
                    };
                    count.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    let counts = [right, wrong, full].map(|n| n.load(Ordering::Relaxed));
    let dropped = card(|c| c.dropped);
    assert!(
        counts[1] == 0 && dropped == 0,
        "right, wrong, full: {counts:?}; {dropped} launches dropped"
    );
    assert!(
        counts[0] > 0 && counts[2] > 0,
        "the room does not divide them: {counts:?}"
    );
    // The device goes on as before once there is room.
    card(|c| c.room = usize::MAX);
    assert_eq!(compute(64 << 14, 3.0).unwrap().0[..3], [6.0, 12.0, 18.0]);

    // A kernel that finds no room gets it from the idle buffers, or else it is the same error.
    let x = Tensor::from_vec(vec![1.0, 5.0, 3.0, 2.0], &[2, 2], &dev);
    let largest = || attempt(|| x.max_axis(1).to_vec());
    card(|c| c.refuse = usize::MAX);
    assert!(matches!(largest(), Err(Error::OutOfMemory(_))));
    card(|c| c.refuse = 1);
    assert_eq!(largest().unwrap(), [5.0, 3.0]);
    assert_eq!(card(|c| c.refuse), 0);
}
