//! What the links between devices, memories and files say. No test looks at how fast they are.
#![cfg(not(target_arch = "wasm32"))]

use forja::links::{Link, Links, Route};
use forja::{Device, Status};

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let all = Device::list().into_iter();
            all.filter(|d| d.status != Status::DetectedOnly)
                .map(|d| d.id)
                .collect()
        }
    };
    let mut all = vec![Device::cpu()];
    for id in ids {
        let device = Device::open(&id).unwrap();
        if !all.contains(&device) {
            all.push(device);
        }
    }
    all
}

fn check(link: &Link) {
    assert!(link.latency >= 0.0 && link.bandwidth > 0.0 && link.bandwidth.is_finite());
    assert!(link.samples.len() >= 2 && link.samples.iter().all(|s| s.1 > 0.0));
    assert!(link.seconds(1 << 20) < link.seconds(1 << 30));
}

#[test]
fn every_device_has_links() {
    let devices = devices();
    for d in &devices {
        let own = Link::memory(d).unwrap();
        check(&own);
        assert_eq!(own.route, Route::Memory);
        // No CPU gets near it: a copy left for later would.
        assert!(*d != Device::cpu() || own.bandwidth < 1e12, "{own}");
        assert_eq!(Link::measure(d, d).unwrap().route, Route::Memory);
    }
    let links = Links::measure(&devices).unwrap();
    for a in 0..devices.len() {
        assert_eq!(links.position(&devices[a]), Some(a));
        assert_eq!((links.between(a, a), links.seconds(a, a, 1000)), (None, 0.0));
        for b in (0..devices.len()).filter(|&b| b != a) {
            let link = links.between(a, b).unwrap();
            check(link);
            let near = a == 0 || b == 0 || devices[a].is_peer(&devices[b]);
            assert_eq!(link.route == Route::Direct, near);
        }
    }
    assert_eq!(links.slowest(1).is_some(), devices.len() > 1);
    assert!(links.to_string().contains(&devices[0].name()));
    assert!(Links::measure(&[Device::cpu(), Device::cpu()]).is_err());
}

#[test]
fn files() {
    let path = |name: &str| {
        std::env::temp_dir().join(format!("forja-links-{name}-{}", std::process::id()))
    };
    let (long, short) = (path("long"), path("short"));
    // Not a multiple of the 4 KiB that a disk is read by.
    std::fs::write(&long, vec![7u8; (3 << 20) + 5]).unwrap();
    std::fs::write(&short, [7u8; 100]).unwrap();
    let (measured, refused) = (Link::disk(&long), Link::disk(&short));
    std::fs::remove_file(&long).unwrap();
    std::fs::remove_file(&short).unwrap();
    let link = measured.unwrap();
    check(&link);
    assert!(matches!(link.route, Route::Disk | Route::Cached));
    // 4 KiB, 64 KiB and 1 MiB, unless the second already took long.
    assert!(link.samples.len() <= 3);
    assert!(refused.unwrap_err().to_string().contains("too short"));
    assert!(Link::disk(&long).is_err());
}
