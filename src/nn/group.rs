//! Choosing parameters by name: for an optimizer or learning rate of their own
//! ([`crate::optim::Groups`]), for freezing, for quantizing.

use std::prelude::v1::*;
use super::{Module, Param};
use std::sync::Arc;

/// A set of parameters, chosen by their dotted names or by identity.
///
/// ```
/// use forja::nn::ParamGroup;
/// let no_decay = ParamGroup::glob("*.bias").or(ParamGroup::containing(&["norm"]));
/// assert!(no_decay.matches_name("blocks.3.attn.qkv.bias"));
/// assert!(no_decay.matches_name("blocks.3.norm1.weight"));
/// assert!(!no_decay.matches_name("blocks.3.attn.qkv.weight"));
/// ```
#[derive(Clone)]
pub struct ParamGroup {
    rule: Rule,
    except: Vec<ParamGroup>,
}

#[derive(Clone)]
enum Rule {
    All,
    Names(Vec<String>),
    Containing(Vec<String>),
    Glob(String),
    Same(Vec<Param>),
    Fn(Arc<dyn Fn(&str) -> bool + Send + Sync>),
    Any(Vec<ParamGroup>),
}

impl ParamGroup {
    /// Every parameter.
    pub fn all() -> ParamGroup {
        ParamGroup::from(Rule::All)
    }
    /// The parameters with exactly one of these names.
    pub fn names(names: &[&str]) -> ParamGroup {
        ParamGroup::from(Rule::Names(names.iter().map(|s| s.to_string()).collect()))
    }
    /// The parameters whose name contains every one of these texts.
    pub fn containing(parts: &[&str]) -> ParamGroup {
        ParamGroup::from(Rule::Containing(
            parts.iter().map(|s| s.to_string()).collect(),
        ))
    }
    /// Names matching a pattern where `*` stands for any text, dots included, and `?` for one
    /// character: `encoder.*.weight`, `*.bias`.
    pub fn glob(pattern: &str) -> ParamGroup {
        ParamGroup::from(Rule::Glob(pattern.to_string()))
    }
    /// The names for which `f` is true. Use it for regular expressions:
    /// `ParamGroup::matching(move |n| re.is_match(n))`.
    pub fn matching(f: impl Fn(&str) -> bool + Send + Sync + 'static) -> ParamGroup {
        ParamGroup::from(Rule::Fn(Arc::new(f)))
    }
    /// These very parameters, whatever their names: for example those of a submodule.
    pub fn params(params: &[(String, Param)]) -> ParamGroup {
        ParamGroup::from(Rule::Same(params.iter().map(|(_, p)| p.clone()).collect()))
    }
    /// The parameters of `module`.
    pub fn of(module: &dyn Module) -> ParamGroup {
        ParamGroup::params(&module.params())
    }
    /// The parameters in this group or in `other`.
    pub fn or(self, other: ParamGroup) -> ParamGroup {
        ParamGroup::from(Rule::Any(vec![self, other]))
    }
    /// This group without the parameters of `other`.
    pub fn except(mut self, other: ParamGroup) -> ParamGroup {
        self.except.push(other);
        self
    }

    /// Whether the parameter `param`, called `name` in its model, belongs to the group.
    pub fn matches(&self, name: &str, param: &Param) -> bool {
        self.test(name, Some(param))
    }
    /// [`ParamGroup::matches`] by name alone: a group made with [`ParamGroup::params`] or
    /// [`ParamGroup::of`] matches nothing this way.
    pub fn matches_name(&self, name: &str) -> bool {
        self.test(name, None)
    }
    /// The parameters of `params` in the group, in their order.
    pub fn select(&self, params: &[(String, Param)]) -> Vec<(String, Param)> {
        let inside = params.iter().filter(|(n, p)| self.matches(n, p));
        inside.cloned().collect()
    }

    fn test(&self, name: &str, param: Option<&Param>) -> bool {
        let hit = match &self.rule {
            Rule::All => true,
            Rule::Names(names) => names.iter().any(|n| n == name),
            Rule::Containing(parts) => parts.iter().all(|p| name.contains(p.as_str())),
            Rule::Glob(pattern) => glob(pattern.as_bytes(), name.as_bytes()),
            Rule::Same(params) => param.is_some_and(|p| params.iter().any(|q| q.same(p))),
            Rule::Fn(f) => f(name),
            Rule::Any(groups) => groups.iter().any(|g| g.test(name, param)),
        };
        hit && !self.except.iter().any(|g| g.test(name, param))
    }
}

impl From<Rule> for ParamGroup {
    fn from(rule: Rule) -> ParamGroup {
        ParamGroup {
            rule,
            except: Vec::new(),
        }
    }
}

/// `*` matches any run of bytes and `?` one byte.
fn glob(pattern: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0, 0);
    // Where the last `*` was and the text position it has swallowed up to.
    let mut star = None;
    while t < text.len() {
        match pattern.get(p) {
            Some(b'*') => {
                star = Some((p, t));
                p += 1;
            }
            Some(&c) if c == b'?' || c == text[t] => {
                p += 1;
                t += 1;
            }
            _ => match star {
                Some((sp, st)) => {
                    p = sp + 1;
                    t = st + 1;
                    star = Some((sp, st + 1));
                }
                None => return false,
            },
        }
    }
    pattern[p..].iter().all(|&c| c == b'*')
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Tensor};

    #[test]
    fn globs() {
        let cases = [
            ("*.bias", "a.b.bias", true),
            ("*.bias", "a.b.bias.x", false),
            ("encoder.*.weight", "encoder.3.attn.weight", true),
            ("encoder.*.weight", "decoder.3.weight", false),
            ("a?c", "abc", true),
            ("a?c", "ac", false),
            ("*", "", true),
            ("a*b*c", "aXbYbZc", true),
            ("a*b*c", "aXbYbZ", false),
        ];
        for (p, t, want) in cases {
            assert_eq!(glob(p.as_bytes(), t.as_bytes()), want, "{p} on {t}");
        }
    }

    #[test]
    fn groups_combine() {
        let dev = Device::cpu();
        let w = Param::new(&Tensor::zeros(&[2], &dev));
        let other = Param::new(&Tensor::zeros(&[2], &dev));
        let mine = ParamGroup::params(&[("x".into(), w.clone())]);
        assert!(mine.matches("anything", &w));
        assert!(!mine.matches("anything", &other));
        assert!(!mine.matches_name("anything"));
        let g = ParamGroup::all().except(ParamGroup::names(&["a.bias"]));
        assert!(g.matches_name("a.weight") && !g.matches_name("a.bias"));
        let both = ParamGroup::containing(&["enc", "weight"]);
        assert!(both.matches_name("enc.0.weight") && !both.matches_name("enc.0.bias"));
        let f = ParamGroup::matching(|n| n.len() == 3);
        assert!(f.matches_name("abc") && !f.matches_name("abcd"));
    }
}
