//! The servers of several machines as one.

use crate::{Host, Options};
use forja::links::Links;
use forja::{Device, Result};
use std::fmt;

/// Connections to the servers of several machines, to use the devices of all of them in one program.
///
/// ```no_run
/// use forja::flow::{Flow, Goal};
/// use forja_remote::{Cluster, Options, Token};
/// # fn main() -> forja::Result<()> {
/// # let graph = forja::graph::Graph::load_onnx("model.onnx")?;
/// let options = Options::new().token(Token::new(std::fs::read_to_string("token")?)?);
/// let cluster = Cluster::connect(&["gpu-a", "gpu-b:7718"], &options)?;
/// println!("{cluster}");
/// let links = cluster.links()?;
/// let flow = Flow::graph(&graph, links.devices())?;
/// println!("{}", flow.best(&links, Goal::Latency)?);
/// # Ok(())
/// # }
/// ```
///
/// Copies from a server to another pass through this program unless each has the other in its
/// [list](crate::Server::peer), by the same address as here. The table of [`Cluster::links`] shows
/// which ones do.
#[derive(Clone, Debug)]
pub struct Cluster {
    hosts: Vec<(String, Host)>,
}

impl Cluster {
    /// Connects to every server, given as `HOST`, for the [usual port](crate::PORT), or `HOST:PORT`.
    /// An error if one of them does not answer or is twice.
    pub fn connect(addresses: &[impl AsRef<str>], options: &Options) -> Result<Cluster> {
        let mut hosts: Vec<(String, Host)> = Vec::new();
        for address in addresses {
            // As in the id of a device, whose number does not matter here.
            let (address, _) = crate::parse(&format!("{}:0", address.as_ref()))?;
            if hosts.iter().any(|(a, _)| *a == address) {
                let why = format!("{address} is twice in the cluster");
                return Err(forja::Error::Device(why));
            }
            let host = Host::connect(&address, options)?;
            hosts.push((address, host));
        }
        Ok(Cluster { hosts })
    }

    /// The machines, in the order given, by their addresses with the port.
    pub fn hosts(&self) -> impl Iterator<Item = (&str, &Host)> {
        self.hosts.iter().map(|(a, h)| (a.as_str(), h))
    }

    /// The devices of all of them.
    pub fn devices(&self) -> Vec<Device> {
        let all = self.hosts.iter().flat_map(|(_, h)| h.devices());
        all.cloned().collect()
    }

    /// Measures the links between the CPU of this program, which is the first, and the devices of
    /// all the machines. It takes a while: see [`Links::measure`].
    pub fn links(&self) -> Result<Links> {
        let all: Vec<Device> = [Device::cpu()].into_iter().chain(self.devices()).collect();
        Links::measure(&all)
    }
}

/// Each machine with the time of a trip there and back, and its devices with their free memory.
impl fmt::Display for Cluster {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (address, host)) in self.hosts.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            match host.round_trip() {
                Ok(t) => write!(f, "{address}, {:.2} ms away", 1e3 * t.as_secs_f64())?,
                Err(e) => write!(f, "{address}: {e}")?,
            }
            for (offer, device) in host.offers().iter().zip(host.devices()) {
                let free = device.free_memory().map_or("unknown memory".into(), |m| {
                    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                    format!("{:.1} of {:.1} GiB free", gib(m.free), gib(m.total))
                });
                write!(f, "\n  {:<10} {}, {free}", offer.id, offer.name)?;
            }
        }
        Ok(())
    }
}
