//! Speed of the loop and state of the machine: CPU use and temperature, memory and GPU.
//!
//! These take no input. Counters are read at most every 200 ms; over an epoch they give the mean of
//! the readings. A counter that the system does not have gives no value: see
//! [`forja::Device::telemetry`]. The memory of the host is read on Linux only.

use crate::{Context, Mean, Metric, Reading};
use forja::{Device, Tensor};
use std::time::{Duration, Instant};

const REFRESH: Duration = Duration::from_millis(200);

/// Batches per second since the split began. Its name is `Iteration speed`.
#[derive(Clone, Debug, Default)]
pub struct IterationSpeed(Option<f64>);

impl IterationSpeed {
    /// Without batches yet.
    pub fn new() -> IterationSpeed {
        IterationSpeed::default()
    }
}

impl Metric for IterationSpeed {
    type Input = ();
    fn name(&self) -> String {
        "Iteration speed".into()
    }
    fn unit(&self) -> Option<String> {
        Some("it/s".into())
    }
    fn measure(&self, _: (), _: &Context) -> Vec<Tensor> {
        Vec::new()
    }
    fn update(&mut self, _: &[Tensor], ctx: &Context) -> Option<Reading> {
        self.0 = (ctx.seconds > 0.0).then(|| ctx.iteration as f64 / ctx.seconds);
        self.0.map(|value| Reading { value, weight: 1.0 })
    }
    fn value(&self) -> Option<f64> {
        self.0
    }
    fn reset(&mut self) {
        self.0 = None;
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Counter {
    CpuUse,
    CpuTemperature,
    HostMemory,
    DeviceUse(String),
    DeviceMemory(String),
    DeviceTemperature(String),
    DevicePower(String),
}

/// A counter of the machine. Devices are named as in [`Device::list`], such as `cuda:0`.
#[derive(Clone, Debug)]
pub struct System {
    counter: Counter,
    mean: Mean,
    read: Option<(Instant, Option<f64>)>,
}

impl System {
    fn new(counter: Counter) -> System {
        System {
            counter,
            mean: Mean::default(),
            read: None,
        }
    }
    /// Share of all the cores in use, in percent.
    pub fn cpu_use() -> System {
        System::new(Counter::CpuUse)
    }
    /// The temperature of the processor, in °C, where the system tells it.
    pub fn cpu_temperature() -> System {
        System::new(Counter::CpuTemperature)
    }
    /// Memory of the host in use by all programs, in GB.
    pub fn host_memory() -> System {
        System::new(Counter::HostMemory)
    }
    /// Share of the time that the device is busy, in percent.
    pub fn device_use(id: &str) -> System {
        System::new(Counter::DeviceUse(id.into()))
    }
    /// Memory of the card in use by all programs, in GB.
    pub fn device_memory(id: &str) -> System {
        System::new(Counter::DeviceMemory(id.into()))
    }
    /// The temperature of the card, in °C.
    pub fn device_temperature(id: &str) -> System {
        System::new(Counter::DeviceTemperature(id.into()))
    }
    /// What the card draws, in watts.
    pub fn device_power(id: &str) -> System {
        System::new(Counter::DevicePower(id.into()))
    }

    fn sample(&self) -> Option<f64> {
        let cpu = || Device::telemetry("cpu");
        match &self.counter {
            Counter::CpuUse => cpu().usage.map(|u| 100.0 * f64::from(u)),
            Counter::CpuTemperature => cpu().temperature.map(f64::from),
            Counter::HostMemory => {
                let info = std::fs::read_to_string("/proc/meminfo").ok()?;
                used_memory(&info).map(|bytes| bytes as f64 / 1e9)
            }
            Counter::DeviceUse(id) => Device::telemetry(id).usage.map(|u| 100.0 * f64::from(u)),
            Counter::DeviceMemory(id) => Device::telemetry(id)
                .memory_used
                .map(|bytes| bytes as f64 / 1e9),
            Counter::DeviceTemperature(id) => Device::telemetry(id).temperature.map(f64::from),
            Counter::DevicePower(id) => Device::telemetry(id).power.map(f64::from),
        }
    }
}

/// Bytes of `MemTotal` that are not in `MemAvailable`.
fn used_memory(meminfo: &str) -> Option<u64> {
    let kib = |key: &str| -> Option<u64> {
        let line = meminfo.lines().find_map(|l| l.strip_prefix(key))?;
        line.split_whitespace().next()?.parse().ok()
    };
    Some(kib("MemTotal:")?.saturating_sub(kib("MemAvailable:")?) * 1024)
}

impl Metric for System {
    type Input = ();
    fn name(&self) -> String {
        match &self.counter {
            Counter::CpuUse => "CPU use".into(),
            Counter::CpuTemperature => "CPU temperature".into(),
            Counter::HostMemory => "CPU memory".into(),
            Counter::DeviceUse(id) => format!("{id} use"),
            Counter::DeviceMemory(id) => format!("{id} memory"),
            Counter::DeviceTemperature(id) => format!("{id} temperature"),
            Counter::DevicePower(id) => format!("{id} power"),
        }
    }
    fn unit(&self) -> Option<String> {
        let unit = match &self.counter {
            Counter::CpuUse | Counter::DeviceUse(_) => "%",
            Counter::CpuTemperature | Counter::DeviceTemperature(_) => "°C",
            Counter::HostMemory | Counter::DeviceMemory(_) => "GB",
            Counter::DevicePower(_) => "W",
        };
        Some(unit.into())
    }
    fn higher_is_better(&self) -> bool {
        false
    }
    fn measure(&self, _: (), _: &Context) -> Vec<Tensor> {
        Vec::new()
    }
    fn update(&mut self, _: &[Tensor], _: &Context) -> Option<Reading> {
        let value = match self.read {
            Some((at, value)) if at.elapsed() < REFRESH => value,
            _ => {
                let value = self.sample();
                self.read = Some((Instant::now(), value));
                value
            }
        }?;
        Some(self.mean.update(value, 1.0))
    }
    fn value(&self) -> Option<f64> {
        self.mean.value()
    }
    fn reset(&mut self) {
        self.mean = Mean::default();
    }
    fn state(&self) -> Vec<f64> {
        self.mean.state()
    }
    fn load_state(&mut self, state: &[f64]) {
        self.mean.load_state(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Split;

    #[test]
    fn memory_from_meminfo() {
        let text = "MemTotal:       1000 kB\nMemFree:  10 kB\nMemAvailable:    250 kB\n";
        assert_eq!(used_memory(text), Some(750 * 1024));
        assert_eq!(used_memory("MemTotal: 5 kB"), None);
    }

    #[test]
    fn counters_and_speed() {
        let ctx = Context {
            split: Split::Train,
            epoch: 1,
            iteration: 30,
            step: 30,
            items: 1,
            lr: None,
            seconds: 2.0,
        };
        let mut speed = IterationSpeed::new();
        assert_eq!(speed.value(), None);
        speed.update(&[], &ctx);
        assert_eq!(speed.value(), Some(15.0));

        if cfg!(target_os = "linux") {
            let mut memory = System::host_memory();
            let got = memory.update(&[], &ctx).unwrap().value;
            assert!(got > 0.0 && got < 1e5, "{got} GB");
            assert_eq!(memory.value(), Some(got));
            memory.reset();
            assert_eq!(memory.value(), None);
        }
        // A device that does not exist has no counters, and that is not a number.
        let mut none = System::device_power("cuda:99");
        assert!(none.update(&[], &ctx).is_none() && none.value().is_none());
    }
}
