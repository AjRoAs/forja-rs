use forja::{DType, Device, Status, Tensor, Tolerance};

pub fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let all = Device::list().into_iter();
            let usable = all.filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids
        .iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

#[track_caller]
pub fn close(what: &str, got: &Tensor, want: &Tensor, absolute: f64, relative: f64) {
    let mut tolerance = Tolerance::absolute(absolute);
    tolerance.relative = relative;
    if let Err(e) = got
        .to_dtype(DType::F64)
        .check_close(&want.to_dtype(DType::F64), tolerance)
    {
        panic!("{what} on {}: {e}", got.device().id());
    }
}
