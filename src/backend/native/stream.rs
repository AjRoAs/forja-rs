//! Products with packed weights on the GPUs of NVIDIA with tensor cores: `stream.c`. The others, and
//! the types and shapes that [`plan`] leaves out, go through `packed.rs`.

use super::packed::{type_name, types_source};
use super::*;

const SOURCE: &str = include_str!("stream.c");
/// PTX of [`all`] for `compute_80`, in the form of `packed.ptx`. The test `build_stream_ptx` makes it.
const PTX: &str = include_str!("../../../assets/cuda/stream.ptx");
/// Matrices of a launch at most.
pub(super) const MOST: usize = 3;
/// Weights, with up to 16 rows of activations, from which cutting the activations in digits, a launch of 3 us, pays off.
const WORTH: usize = 1 << 20;

/// The macros of `stream.c`, which say what each one is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Few,
    Lines,
    Split,
    Bytes,
    Tiles,
    /// `Tiles` with two bytes of each activation.
    Rounded,
}

/// The parameters of a kernel of `stream.c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Form {
    kind: Kind,
    /// Rows of activations of a tile.
    rows: usize,
    /// Tiles of rows of weights of 32 items: of 8 in `Few`, 16 in `Split`, `Tiles` and `Rounded`, and one in the others.
    tall: usize,
    /// Runs of 32 weights that are read together.
    runs: usize,
    /// Warps that share the runs of the same rows. In `Tiles`, those along the weights.
    shares: usize,
    /// Items of a group, and groups that a core of the GPU holds.
    group: usize,
    fit: usize,
}

const fn few(tall: usize, runs: usize, shares: usize, group: usize, fit: usize) -> Form {
    Form {
        kind: Kind::Few,
        rows: 1,
        tall,
        runs,
        shares,
        group,
        fit,
    }
}
const fn split(
    rows: usize,
    tall: usize,
    runs: usize,
    shares: usize,
    group: usize,
    fit: usize,
) -> Form {
    Form {
        kind: Kind::Split,
        rows,
        tall,
        runs,
        shares,
        group,
        fit,
    }
}

/// `Lines` for a row and `Bytes` for more.
const fn lines(rows: usize, tall: usize, shares: usize, group: usize, fit: usize) -> Form {
    let kind = if rows == 1 { Kind::Lines } else { Kind::Bytes };
    Form {
        kind,
        rows,
        tall,
        runs: 2,
        shares,
        group,
        fit,
    }
}

impl Form {
    fn name(&self, ty: &str) -> String {
        format!("{:?}_{ty}_{}_{}", self.kind, self.rows, self.tall).to_lowercase()
    }
    /// The kernel that prepares the activations.
    fn digits(&self) -> Option<&'static str> {
        match self.kind {
            Kind::Few | Kind::Lines => None,
            Kind::Split if self.rows < 32 => Some("digits"),
            Kind::Split | Kind::Tiles | Kind::Rounded => Some("digit_tiles"),
            Kind::Bytes => Some("digit_rows"),
        }
    }
    /// The program, without the prelude.
    fn source(&self, ty: &str) -> String {
        let (kind, rows) = match self.kind {
            Kind::Few => ("FEW", self.rows),
            Kind::Lines => ("LINES", self.rows),
            Kind::Split => ("SPLIT", self.rows / 8),
            Kind::Bytes => ("BYTES", self.rows),
            Kind::Tiles => ("TILES", self.rows),
            Kind::Rounded => ("ROUNDED", self.rows),
        };
        let Form {
            tall,
            runs,
            shares,
            group,
            fit,
            ..
        } = self;
        let name = self.name(ty);
        format!(
            "{}{SOURCE}\n{kind}({name}, T_{ty}, {rows}, {tall}, {runs}, {shares}, {group}, {fit})\n",
            types_source(ty)
        )
    }
    /// Rows of weights of a group.
    fn across(&self) -> usize {
        let tile = match self.kind {
            Kind::Few => 8,
            Kind::Split => 16,
            Kind::Lines | Kind::Bytes => 1,
            Kind::Tiles | Kind::Rounded => return self.shares * self.tall * 16,
        };
        self.group / 32 / self.shares * self.tall * tile
    }
}

/// The fastest kernels of a type for a row, up to 8, up to 32 and up to 64, by what was measured on an RTX 5060 Ti
/// with matrices of 2560x9728, 9728x2560 and 4096x4096. What decides is how much the registers hold:
/// short codes leave room for two tiles of weights. `Q8_0` with few rows is as fast as the memory in
/// `packed.c`, which cuts nothing.
fn forms(ty: DType) -> Option<[Option<Form>; 4]> {
    // Here only the products count, and the weights of all the types are read once for 32 rows.
    let many = Some(split(32, 2, 2, 4, 128, 2));
    Some(match ty {
        DType::F16 | DType::BF16 => return None,
        DType::Q8_0 => [
            Some(few(1, 2, 8, 256, 2)),
            None,
            Some(split(16, 1, 2, 8, 256, 2)),
            many,
        ],
        DType::Q6K => [
            Some(few(1, 4, 4, 128, 8)),
            Some(split(8, 1, 4, 4, 128, 5)),
            Some(split(16, 1, 4, 4, 128, 5)),
            many,
        ],
        _ => [
            Some(few(2, 2, 4, 128, 4)),
            Some(split(8, 1, 2, 4, 128, 4)),
            Some(split(16, 2, 2, 4, 128, 3)),
            many,
        ],
    })
}

/// Elements of a row of `Q8_0` from which an item reads whole blocks, and the kernels that do so for a row and for up to 4.
/// With rows of 2560 a single one gains nothing.
const LONG: usize = 4096;
const LONG_ROWS: [Form; 2] = [lines(1, 2, 4, 128, 4), lines(4, 2, 2, 64, 5)];

/// More than 64 rows, by 128 rows of weights.
const TILES: Form = Form {
    kind: Kind::Tiles,
    rows: 128,
    tall: 2,
    runs: 2,
    shares: 4,
    group: 512,
    fit: 1,
};
/// The same after [`Device::set_tf32`](crate::Device::set_tf32): less exact than F32, and more than TF32 unless a value of
/// a row is hundreds of times larger than the others.
const ROUNDED: Form = Form { kind: Kind::Rounded, ..TILES };
/// Rows of activations after the last whole tile up to which `forms` does them faster than another tile.
const FEWER: usize = 64;

/// Types that go in [`TILES`]. `Q2_K`, with two scales and two minima for each run, does not fit in the memory of a group.
fn tiled(ty: DType) -> bool {
    ty != DType::Q2K
}

/// Words of `Memory::arrived`: a counter for each tile whose sums several groups share, at most one per core.
const ARRIVED: usize = 1024;

/// How many of these tiles go to a group each, and in how many groups each of the others. With 80 tiles and 36 cores
/// the last 8 would keep 28 cores idle for as long as a tile takes: in 4 parts each they fill them all.
fn shared_out(tiles: usize, cores: usize, runs: usize) -> [usize; 2] {
    let rest = tiles % cores;
    if rest == 0 || rest > ARRIVED {
        return [tiles, 1];
    }
    // What the rest takes, in tiles, counting that each turn begins by waiting for the memory.
    let cost = |parts: usize| {
        let turns = (rest * parts).div_ceil(cores) as f64;
        turns / parts as f64 + 0.03 * turns
    };
    let most = (runs / 16).clamp(1, 8);
    let parts = (1..=most)
        .min_by(|a, b| cost(*a).total_cmp(&cost(*b)))
        .unwrap();
    if parts == 1 {
        [tiles, 1]
    } else {
        [tiles - rest, parts]
    }
}

fn plan(ty: DType, m: usize, k: usize, weights: usize) -> Option<Form> {
    if ty == DType::Q8_0
        && m <= 4
        && k >= LONG
        && k.is_multiple_of(64)
        && (m == 1 || weights >= WORTH)
    {
        return Some(LONG_ROWS[(m > 1) as usize]);
    }
    let form = forms(ty)?[match m {
        1 => 0,
        2..=8 => 1,
        9..=32 => 2,
        _ => 3,
    }]?;
    (k.is_multiple_of(32 * form.runs)
        && (form.digits().is_none() || weights.max(weights * m / 16) >= WORTH))
        .then_some(form)
}

/// The digits of some activations, for the next product that reads them: where these are, their rows
/// and columns, and the memory of the digits.
pub(super) struct Digits {
    of: u64,
    /// The kernel that made them, which decides their order.
    by: &'static str,
    shape: [usize; 2],
    size: usize,
    mem: u64,
}

impl Memory {
    /// Forgets the digits of a buffer that goes away, or that somebody may write to.
    pub(super) fn forget_digits(&self, of: u64) {
        if self.digits_of.load(Ordering::Relaxed) != of {
            return;
        }
        let old = lock(&self.digits).take_if(|h| h.of == of);
        if let Some(h) = old {
            self.digits_of.store(0, Ordering::Relaxed);
            let old = lock(&self.pool).keep(h.size, h.mem);
            old.into_iter().for_each(|m| self.driver.free(m));
        }
    }
}

impl Native {
    /// The digits of `a`, taken out of the memory while they are used.
    fn digits(&self, by: &'static str, a: u64, shape: [usize; 2]) -> Option<Digits> {
        if let Some(h) =
            lock(&self.0.digits).take_if(|h| h.of == a && h.by == by && h.shape == shape)
        {
            return Some(h);
        }
        let [m, k] = shape;
        let index = self.kernel_named(by, |name| Kernel {
            name: name.into(),
            c: Some(digits_source()),
            ptx: packed::embedded(PTX, name).map(String::from),
            ..Default::default()
        })?;
        // `digits` fills whole tiles and adds up the runs.
        let (rows, sums) = match by {
            "digits" => (m.next_multiple_of(16), k / 16),
            "digit_tiles" => (m.next_multiple_of(32), k / 16),
            _ => (m, 0),
        };
        let out = self.alloc(rows * (k / 4 * 3 + sums + 1));
        self.launch(index, &[out.mem, a], params([m, k]), rows);
        let out = std::mem::ManuallyDrop::new(out);
        // SAFETY: the owner is not used again; `Digits` gives the memory back.
        drop(unsafe { std::ptr::read(&out.owner) });
        Some(Digits {
            of: a,
            by,
            shape,
            size: out.size,
            mem: out.mem,
        })
    }

    fn keep_digits(&self, h: Digits) {
        let old = {
            let mut slot = lock(&self.0.digits);
            self.0.digits_of.store(h.of, Ordering::Relaxed);
            slot.replace(h)
        };
        if let Some(h) = old {
            let old = lock(&self.0.pool).keep(h.size, h.mem);
            old.into_iter().for_each(|m| self.0.driver.free(m));
        }
    }

    /// Whether [`Native::streamed`] multiplies `m` rows by so many weights. Then nobody has to open them
    /// first: that is slower with any number of rows.
    pub(super) fn streams(&self, ty: DType, m: usize, k: usize, weights: usize) -> bool {
        self.0.driver.streams() && plan(ty, m, k, weights).is_some()
    }

    /// The products of the same activations with up to [`MOST`] matrices, in one launch.
    pub(super) fn streamed(
        &self,
        a: &Buf,
        ws: &[&Buf],
        ty: DType,
        [m, k]: [usize; 2],
        rows: &[usize],
    ) -> Option<Vec<Buf>> {
        if !self.0.driver.streams() || rows.contains(&0) {
            return None;
        }
        let form = plan(ty, m, k, k * rows.iter().sum::<usize>())?;
        if m > FEWER && tiled(ty) {
            return self.in_tiles(a, ws, ty, [m, k], rows, false);
        }
        let index = self.streamer(form, ty)?;
        let from = a
            .downcast_ref::<NativeBuf>()
            .expect("a buffer of this device")
            .mem;
        let digits = match form.digits() {
            Some(by) => Some(self.digits(by, from, [m, k])?),
            None => None,
        };
        let from = digits.as_ref().map_or_else(|| raw(a), |h| h.mem);
        let along = m.div_ceil(form.rows);
        let done = match rows {
            [n] => vec![
                self.in_columns(m, *n, along, form.across(), |out, first, groups| {
                    let w = raw(ws[0]) + ty.bytes(first * k) as u64;
                    let p = params([m, k, *n, along, u32::MAX as usize, 0, u32::MAX as usize, 0]);
                    self.launch_of(
                        form.group,
                        index,
                        &[out, out, out, from, w, w, w],
                        p,
                        groups,
                    );
                }),
            ],
            _ => {
                let groups: Vec<usize> = rows
                    .iter()
                    .map(|n| along * n.div_ceil(form.across()))
                    .collect();
                let outs: Vec<NativeBuf> = rows.iter().map(|n| self.alloc(m * n)).collect();
                // Without a third one no group gets there, and its arguments are not read.
                let third = |of: &dyn Fn(usize) -> u64| of(if ws.len() == MOST { 2 } else { 0 });
                let (out, weight) = (|i: usize| outs[i].mem, |i: usize| raw(ws[i]));
                let mems = [
                    out(0),
                    out(1),
                    third(&out),
                    from,
                    weight(0),
                    weight(1),
                    third(&weight),
                ];
                let (start, n) = if ws.len() == MOST {
                    (groups[0] + groups[1], rows[2])
                } else {
                    (u32::MAX as usize, 0)
                };
                let p = params([m, k, rows[0], along, groups[0], rows[1], start, n]);
                self.launch_of(form.group, index, &mems, p, groups.iter().sum());
                outs.into_iter().map(|o| Arc::new(o) as Buf).collect()
            }
        };
        if let Some(h) = digits {
            self.keep_digits(h);
        }
        Some(done)
    }

    /// `silu(A G^T) * (A U^T)` for two matrices of `n` rows, in the launch that multiplies them. `None` unless all the rows
    /// of `a` go in [`TILES`]: the kernels for what is left do not know how.
    pub(super) fn streamed_swiglu(
        &self,
        a: &Buf,
        ws: [&Buf; 2],
        ty: DType,
        [m, k, n]: [usize; 3],
    ) -> Option<Buf> {
        let whole = m > FEWER && !(1..=FEWER).contains(&(m % TILES.rows));
        if !whole || !tiled(ty) || n == 0 || !self.streams(ty, m, k, 2 * n * k) {
            return None;
        }
        self.in_tiles(a, &ws, ty, [m, k], &[n], true)?.pop()
    }

    fn streamer(&self, form: Form, ty: DType) -> Option<usize> {
        let id = type_name(ty)?;
        self.kernel_named(&form.name(id), |name| Kernel {
            name: name.into(),
            c: Some(form.source(id)),
            ptx: packed::embedded(PTX, name).map(String::from),
            ..Default::default()
        })
    }

    /// [`Native::streamed`] with many rows: whole tiles of 128, and the rows that are left with the kernel for 32 if they are
    /// few. Nobody reads such results on the host while they are made, so each is a single launch. `gated`: one result of two
    /// matrices, as [`Native::streamed_swiglu`] says.
    fn in_tiles(
        &self,
        a: &Buf,
        ws: &[&Buf],
        ty: DType,
        [m, k]: [usize; 2],
        rows: &[usize],
        gated: bool,
    ) -> Option<Vec<Buf>> {
        let few = forms(ty)?[3]?;
        let (many, rest) = (self.streamer(if self.tf32() { ROUNDED } else { TILES }, ty)?, self.streamer(few, ty)?);
        let from = a
            .downcast_ref::<NativeBuf>()
            .expect("a buffer of this device")
            .mem;
        let digits = self.digits("digit_tiles", from, [m, k])?;
        let outs: Vec<NativeBuf> = rows.iter().map(|n| self.alloc(m * n)).collect();
        let out = |i: usize| outs[i.min(rows.len() - 1)].mem;
        let weight = |i: usize| raw(ws[i.min(ws.len() - 1)]);
        let mut mems = vec![
            out(0),
            out(1),
            out(2),
            digits.mem,
            weight(0),
            weight(1),
            weight(2),
        ];
        // The parameters of `PICK` for tiles of rows of `form` from row `first` on, and how many tiles there are.
        let tiles = |form: Form, first: usize, along: usize| {
            let across = form.across() / if gated { 2 } else { 1 };
            let each = |i: usize| rows.get(i).map_or(0, |n| along * n.div_ceil(across));
            let starts = [each(0), each(0) + each(1)];
            let start = |i: usize| {
                if i < rows.len() {
                    starts[i - 1]
                } else {
                    u32::MAX as usize
                }
            };
            let n = |i: usize| rows.get(i).copied().unwrap_or(0);
            let p = [m, k, n(0), along, start(1), n(1), start(2), n(2), first];
            (p, starts[1] + each(2))
        };
        let left = m % TILES.rows;
        let whole = if left > FEWER {
            m.div_ceil(TILES.rows)
        } else {
            m / TILES.rows
        };
        let (p, count) = tiles(TILES, 0, whole);
        let [alone, parts] = shared_out(count, self.0.driver.cores(), k / 32);
        let groups = alone + (count - alone) * parts;
        // The sums of a part: those of a tile.
        let sums = self.alloc(((groups - alone) * TILES.rows * TILES.across()).max(1));
        let arrived = *self.0.arrived.get_or_init(|| {
            let zeros = self.alloc(ARRIVED);
            self.launch(
                CLEAR,
                &[zeros.mem],
                params([ARRIVED]),
                ARRIVED.div_ceil(self.0.driver.group()),
            );
            let zeros = std::mem::ManuallyDrop::new(zeros);
            // SAFETY: the owner is not used again, and the memory stays taken for as long as the device is open.
            drop(unsafe { std::ptr::read(&zeros.owner) });
            zeros.mem
        });
        mems.extend([sums.mem, arrived]);
        self.launch_of(
            TILES.group,
            many,
            &mems,
            params(p.into_iter().chain([alone, parts, gated as usize])),
            groups,
        );
        if (1..=FEWER).contains(&left) {
            let (p, count) = tiles(few, m - left, left.div_ceil(few.rows));
            self.launch_of(few.group, rest, &mems[..7], params(p), count);
        }
        self.keep_digits(digits);
        Some(outs.into_iter().map(|o| Arc::new(o) as Buf).collect())
    }

    /// A result of `m x n` that `launch` computes in tiles of `across` columns, given where to write, the
    /// first column and the groups. Large ones are mostly read by the host, which can start with the first
    /// columns.
    pub(super) fn in_columns(
        &self,
        m: usize,
        n: usize,
        along: usize,
        across: usize,
        launch: impl Fn(u64, usize, usize),
    ) -> Buf {
        let out = self.alloc(m * n);
        let large = 4 * m * n >= early::LARGE && n.is_multiple_of(across) && self.0.driver.marks();
        let step = if large {
            n.div_ceil(early::PARTS).next_multiple_of(across)
        } else {
            n
        };
        let mut ends = Vec::new();
        for from in (0..n).step_by(step) {
            let to = (from + step).min(n);
            launch(
                out.mem + 4 * from as u64,
                from,
                along * (to - from).div_ceil(across),
            );
            if large {
                ends.push((to, self.check("a mark", self.0.driver.mark())));
            }
        }
        Arc::new(if ends.is_empty() {
            out
        } else {
            self.in_parts(out, m, n, ends)
        })
    }
}

fn digits_source() -> String {
    // Any type: the program of the kernel does not read weights.
    format!("{}{SOURCE}", types_source("Q8_0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer may change in place, or go away and leave its address to another one.
    #[test]
    fn digits_belong_to_what_the_buffer_holds_now() {
        let Ok(dev) = crate::Device::open("cuda:0") else {
            return;
        };
        let (m, k, n) = (16, 2560, 512);
        let words = DType::Q8_0.bytes(n * k) / 4;
        let w = dev.0.upload(vec![0x3C01_3C01; words]);
        let product = |a: &Buf| {
            dev.0.download(
                &dev.0.matmul_packed(a, &w, DType::Q8_0, [m, k, n]).unwrap(),
                m * n,
            )
        };
        let ones = |v: f32| vec![v.to_bits(); m * k];
        let mut a = dev.0.upload(ones(1.0));
        let one = product(&a);
        assert_eq!(product(&a), one);
        let two = dev.0.upload(ones(2.0));
        assert!(dev.0.write(&mut a, &two, &View::whole(m * k)));
        let twice = product(&a);
        assert_ne!(twice, one);
        assert_eq!(twice, product(&two));
        for v in [1.0, 2.0, 1.0, 1.0] {
            let b = dev.0.upload(ones(v));
            assert_eq!(
                product(&b),
                if v == 1.0 { one.clone() } else { twice.clone() }
            );
        }
    }

    #[test]
    fn the_last_tiles_fill_the_cores() {
        assert_eq!(shared_out(72, 36, 128), [72, 1]);
        assert_eq!(shared_out(80, 36, 128), [72, 4]);
        assert_eq!(shared_out(32, 36, 128), [32, 1]);
        for tiles in 1..400 {
            for cores in [1, 10, 36, 192] {
                let [alone, parts] = shared_out(tiles, cores, 80);
                assert!(alone <= tiles && tiles - alone <= ARRIVED && (1..=5).contains(&parts));
                assert!(alone == tiles || parts > 1);
            }
        }
    }

    /// Every kernel there is: name and program.
    fn all() -> Vec<(String, String)> {
        let digits = |name: &str| (name.into(), custom_source(&digits_source()));
        let mut all = ["digits", "digit_tiles", "digit_rows"].map(digits).to_vec();
        all.extend(LONG_ROWS.map(|form| (form.name("Q8_0"), custom_source(&form.source("Q8_0")))));
        for (ty, id) in packed::TYPES {
            let forms = forms(ty).into_iter().flatten().flatten();
            let whole = tiled(ty) && ty != DType::F16 && ty != DType::BF16;
            for form in forms.chain([TILES, ROUNDED].into_iter().filter(|_| whole)) {
                all.push((form.name(id), custom_source(&form.source(id))));
            }
        }
        all
    }

    fn fingerprint() -> String {
        let all: Vec<String> = all().into_iter().map(|(_, source)| source).collect();
        format!("// stream.c {:016x}\n", hash(&all.concat()))
    }

    #[test]
    fn embedded_stream_ptx_is_current() {
        assert!(PTX.starts_with(&fingerprint()), "run build_stream_ptx");
        for (name, _) in all() {
            let ptx = packed::embedded(PTX, &name).unwrap_or_else(|| panic!("no PTX for {name}"));
            assert!(ptx.contains(&format!(".entry {name}(")), "{name}");
        }
    }

    /// After a change in `stream.c` or the storage types of `kernels.c`:
    /// `FORJA_NVRTC_LIB=/path/libnvrtc.so.12 cargo test build_stream_ptx -- --ignored`.
    #[test]
    #[ignore = "writes assets/cuda/stream.ptx; needs NVRTC"]
    fn build_stream_ptx() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/stream.ptx");
        std::fs::write(path, fingerprint() + &packed::programs(80, &all())).unwrap();
    }
}
