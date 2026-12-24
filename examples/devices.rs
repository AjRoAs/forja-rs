//! Lists the hardware forja can see: every card with the ways to reach it, and its counters.

use forja::Device;

fn main() {
    // The first reading of the CPU only starts the count.
    Device::telemetry("cpu");
    for card in Device::physical() {
        println!("{}", card.pci.as_deref().unwrap_or("-"));
        for d in &card.devices {
            println!(
                "  {:<13} {:<14} {:<13} {}",
                d.id,
                format!("{:?}", d.kind),
                format!("{:?}", d.status),
                d.name
            );
            let about = [&d.driver, &d.architecture].map(String::as_str);
            let about: Vec<&str> = about.into_iter().filter(|s| !s.is_empty()).collect();
            if !about.is_empty() {
                println!("  {:<13} {}", "", about.join(", "));
            }
        }
        let t = Device::telemetry(&card.devices[0].id);
        let parts = [
            t.usage.map(|u| format!("{:.0} % busy", 100.0 * u)),
            t.temperature.map(|c| format!("{c:.0} °C")),
            t.power.map(|w| format!("{w:.0} W")),
            t.memory_used.map(|b| format!("{} MiB in use", b >> 20)),
        ];
        let parts: Vec<String> = parts.into_iter().flatten().collect();
        if !parts.is_empty() {
            println!("  now: {}", parts.join(", "));
        }
    }
}
