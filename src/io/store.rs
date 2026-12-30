//! Loading weights whose names or layouts differ from the model's: [`Remap`].

use super::{BurnPack, PtFile};
use crate::nn::Param;
use crate::{Device, Error, Result, Tensor};
use regex_lite::Regex;
use std::collections::{BTreeMap, BTreeSet};

/// Named tensors that [`Remap`] reads one at a time: a map of tensors or an open file.
pub trait TensorSource {
    /// The names of all the tensors.
    fn names(&self) -> Vec<String>;
    /// Reads one tensor to `device`. An error if there is none of that name.
    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor>;
}

impl TensorSource for BTreeMap<String, Tensor> {
    fn names(&self) -> Vec<String> {
        self.keys().cloned().collect()
    }
    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let t = self
            .get(name)
            .ok_or_else(|| Error::Format(format!("no tensor {name}")))?;
        Ok(t.to_device(device))
    }
}

impl TensorSource for PtFile {
    fn names(&self) -> Vec<String> {
        PtFile::names(self).map(str::to_string).collect()
    }
    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        PtFile::tensor(self, name, device)
    }
}

impl TensorSource for BurnPack {
    fn names(&self) -> Vec<String> {
        BurnPack::names(self).map(str::to_string).collect()
    }
    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        BurnPack::tensor(self, name, device)
    }
}

/// What [`Remap::load`] did. Names are those after renaming, except `skipped`.
#[derive(Debug, Default, PartialEq)]
pub struct Report {
    /// Parameters that took a tensor.
    pub loaded: Vec<String>,
    /// Parameters without a tensor.
    pub missing: Vec<String>,
    /// Tensors without a parameter.
    pub unused: Vec<String>,
    /// Tensors that the filters left out, by their names in the source.
    pub skipped: Vec<String>,
    /// Parameters left alone because the shape differs: name, the tensor's and the model's.
    pub mismatched: Vec<(String, Vec<usize>, Vec<usize>)>,
}

type Change = Box<dyn Fn(Tensor) -> Tensor + Send + Sync>;

/// How to turn the tensors of a source into those of a model. The names are changed first (the
/// renames in order, then the index numbering), then the filters pick among the new names, and
/// last the values are transposed and mapped.
///
/// It serves to load ([`Remap::load`]) and to convert, for example before saving
/// ([`Remap::apply`] on a map of the parameters of a model).
///
/// ```no_run
/// # fn main() -> forja::Result<()> {
/// # let params = Vec::new();
/// let file = forja::io::PtFile::open("checkpoint.pt")?;
/// let report = forja::io::Remap::new()
///     .rename(r"^state_dict\.module\.", "")?
///     .exclude("^head\\.")?
///     .allow_partial()
///     .load(&file, &params)?;
/// println!("missing: {:?}", report.missing);
/// # Ok(()) }
/// ```
#[derive(Default)]
pub struct Remap {
    renames: Vec<(Regex, String)>,
    renumber: bool,
    keep_indices: Vec<Regex>,
    include: Vec<Regex>,
    exclude: Vec<Regex>,
    transpose: Vec<Regex>,
    changes: Vec<(Regex, Change)>,
    partial: bool,
    keep_dtype: bool,
}

fn regex(pattern: &str) -> Result<Regex> {
    Regex::new(pattern).map_err(|e| Error::Format(format!("bad pattern {pattern:?}: {e}")))
}

fn any(patterns: &[Regex], name: &str) -> bool {
    patterns.iter().any(|r| r.is_match(name))
}

impl Remap {
    /// Leaves every tensor as it is, until it gets rules.
    pub fn new() -> Remap {
        Remap::default()
    }

    /// Replaces every match in every name. `$1` and `${name}` in `to` stand for captures.
    pub fn rename(mut self, pattern: &str, to: &str) -> Result<Remap> {
        self.renames.push((regex(pattern)?, to.to_string()));
        Ok(self)
    }

    /// Renumbers the indices in names so that each list has no gaps: `fc.0, fc.2, fc.4` become
    /// `fc.0, fc.1, fc.2`, for a `Sequential` with layers that have no parameters.
    pub fn contiguous_indices(mut self) -> Remap {
        self.renumber = true;
        self
    }

    /// [`Remap::contiguous_indices`] except for the lists whose path (such as `flows` in
    /// `flows.2.weight`) matches.
    pub fn contiguous_indices_except(mut self, pattern: &str) -> Result<Remap> {
        self.keep_indices.push(regex(pattern)?);
        Ok(self.contiguous_indices())
    }

    /// Keeps only the names that match this or another `include`.
    pub fn include(mut self, pattern: &str) -> Result<Remap> {
        self.include.push(regex(pattern)?);
        Ok(self)
    }

    /// Leaves out the names that match.
    pub fn exclude(mut self, pattern: &str) -> Result<Remap> {
        self.exclude.push(regex(pattern)?);
        Ok(self)
    }

    /// Transposes the matching matrices, for weights stored as `[input, output]`.
    pub fn transpose(mut self, pattern: &str) -> Result<Remap> {
        self.transpose.push(regex(pattern)?);
        Ok(self)
    }

    /// Passes the matching tensors through `change`.
    pub fn map(
        mut self,
        pattern: &str,
        change: impl Fn(Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Result<Remap> {
        self.changes.push((regex(pattern)?, Box::new(change)));
        Ok(self)
    }

    /// Lets [`Remap::load`] succeed when parameters are missing or differ in shape.
    pub fn allow_partial(mut self) -> Remap {
        self.partial = true;
        self
    }

    /// Makes [`Remap::load`] give each parameter the type of its tensor, instead of converting
    /// the tensor to the type of the parameter.
    pub fn keep_file_dtype(mut self) -> Remap {
        self.keep_dtype = true;
        self
    }

    /// New name to name in the source, and the names left out.
    pub(super) fn plan(&self, names: Vec<String>) -> Result<(BTreeMap<String, String>, Vec<String>)> {
        let mut renamed: Vec<(String, String)> = names
            .into_iter()
            .map(|old| {
                let new = self.renames.iter().fold(old.clone(), |name, (r, to)| {
                    r.replace_all(&name, to.as_str()).into_owned()
                });
                (new, old)
            })
            .collect();
        if self.renumber {
            self.renumber_indices(&mut renamed);
        }
        let (mut out, mut skipped) = (BTreeMap::new(), Vec::new());
        for (new, old) in renamed {
            let wanted = self.include.is_empty() || any(&self.include, &new);
            if !wanted || any(&self.exclude, &new) {
                skipped.push(old);
            } else if let Some(other) = out.insert(new.clone(), old.clone()) {
                return Err(Error::Format(format!(
                    "{other} and {old} would both be named {new}"
                )));
            }
        }
        Ok((out, skipped))
    }

    fn renumber_indices(&self, names: &mut [(String, String)]) {
        // The indices used in each list, by its path before renumbering.
        let mut lists: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
        for (name, _) in names.iter() {
            let parts: Vec<&str> = name.split('.').collect();
            for (i, part) in parts.iter().enumerate() {
                if let Ok(index) = part.parse() {
                    lists.entry(parts[..i].join(".")).or_default().insert(index);
                }
            }
        }
        for (name, _) in names.iter_mut() {
            let parts: Vec<&str> = name.split('.').collect();
            let new: Vec<String> = parts
                .iter()
                .enumerate()
                .map(|(i, part)| {
                    let path = parts[..i].join(".");
                    match part.parse::<u64>() {
                        Ok(index) if !any(&self.keep_indices, &path) => {
                            lists[&path].range(..index).count().to_string()
                        }
                        _ => part.to_string(),
                    }
                })
                .collect();
            *name = new.join(".");
        }
    }

    fn value(
        &self,
        source: &dyn TensorSource,
        new: &str,
        old: &str,
        device: &Device,
    ) -> Result<Tensor> {
        self.change(new, source.tensor(old, device)?)
    }

    /// Whether [`Remap::change`] does anything to a tensor, by its new name.
    pub(super) fn changes(&self, new: &str) -> bool {
        any(&self.transpose, new) || self.changes.iter().any(|(r, _)| r.is_match(new))
    }

    /// Transposes and maps the values of a tensor.
    pub(super) fn change(&self, new: &str, mut t: Tensor) -> Result<Tensor> {
        if any(&self.transpose, new) {
            if t.shape().len() != 2 {
                return Err(Error::Format(format!(
                    "{new}: cannot transpose shape {:?}",
                    t.shape()
                )));
            }
            t = t.transpose(0, 1);
        }
        for (pattern, change) in &self.changes {
            if pattern.is_match(new) {
                t = change(t);
            }
        }
        Ok(t)
    }

    /// The tensors of `source`, renamed, filtered and changed.
    pub fn apply(
        &self,
        source: &dyn TensorSource,
        device: &Device,
    ) -> Result<BTreeMap<String, Tensor>> {
        let (plan, _) = self.plan(source.names())?;
        plan.into_iter()
            .map(|(new, old)| {
                let t = self.value(source, &new, &old, device)?;
                Ok((new, t))
            })
            .collect()
    }

    /// Sets the parameters from the tensors of `source`. Only the tensors that a parameter
    /// needs are read. A missing parameter or a different shape is an error unless
    /// [`Remap::allow_partial`]; on an error no parameter changes. Tensors that no parameter
    /// needs are only reported.
    pub fn load(&self, source: &dyn TensorSource, params: &[(String, Param)]) -> Result<Report> {
        let (mut plan, skipped) = self.plan(source.names())?;
        let mut report = Report {
            skipped,
            ..Report::default()
        };
        let mut found = Vec::new();
        // Parameters may share a name only if they are the same one, as tied weights are.
        let mut taken = BTreeSet::new();
        for (name, p) in params {
            let Some(old) = plan.get(name) else {
                report.missing.push(name.clone());
                continue;
            };
            taken.insert(name.clone());
            let current = p.get();
            let t = self.value(source, name, old, current.device())?;
            if t.shape() != current.shape() {
                report.mismatched.push((
                    name.clone(),
                    t.shape().to_vec(),
                    current.shape().to_vec(),
                ));
                continue;
            }
            if !self.keep_dtype {
                super::same_kind(name, &t, &current)?;
            }
            report.loaded.push(name.clone());
            found.push((p, t));
        }
        plan.retain(|name, _| !taken.contains(name));
        report.unused = plan.into_keys().collect();
        if !self.partial && !(report.missing.is_empty() && report.mismatched.is_empty()) {
            return Err(Error::Format(format!(
                "missing {:?}, shapes differ {:?} (unused {:?})",
                report.missing, report.mismatched, report.unused
            )));
        }
        for (p, t) in found {
            if self.keep_dtype {
                p.replace(&t);
            } else {
                p.set(&t);
            }
        }
        Ok(report)
    }
}
