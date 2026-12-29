//! Reward, length of episode and exploration, as [`Metric`]s of `forja-train`: means over the
//! episodes or steps of an epoch.

use crate::EpisodeSummary;
use forja::{Device, Tensor};
use forja_train::{Adaptor, Context, Mean, Metric, Reading};

/// The sum of the rewards of a finished episode.
pub struct CumulativeRewardInput {
    /// The sum.
    pub cum_reward: f64,
}

/// The number of steps of a finished episode.
pub struct EpisodeLengthInput {
    /// How many steps.
    pub episode_length: f64,
}

/// The probability of acting at random in a step, between 0 and 1.
pub struct ExplorationRateInput {
    /// The probability.
    pub exploration_rate: f64,
}

impl Adaptor<CumulativeRewardInput> for EpisodeSummary {
    fn adapt(&self) -> CumulativeRewardInput {
        CumulativeRewardInput {
            cum_reward: self.cum_reward,
        }
    }
}

impl Adaptor<EpisodeLengthInput> for EpisodeSummary {
    fn adapt(&self) -> EpisodeLengthInput {
        EpisodeLengthInput {
            episode_length: self.episode_length as f64,
        }
    }
}

/// The part of the three metrics that is the same: a mean of one value per batch.
macro_rules! mean_metric {
    ($metric:ident, $input:ident . $field:ident, $name:literal, $unit:expr, $higher:literal) => {
        impl $metric {
            /// Without values yet.
            pub fn new() -> $metric {
                $metric::default()
            }
        }

        impl Metric for $metric {
            type Input = $input;
            fn name(&self) -> String {
                $name.into()
            }
            fn unit(&self) -> Option<String> {
                $unit.map(String::from)
            }
            fn higher_is_better(&self) -> bool {
                $higher
            }
            fn measure(&self, input: $input, _: &Context) -> Vec<Tensor> {
                vec![Tensor::from_vec(
                    vec![input.$field as f32],
                    &[],
                    &Device::cpu(),
                )]
            }
            fn update(&mut self, values: &[Tensor], _: &Context) -> Option<Reading> {
                Some(self.0.update(values[0].item_f64(), 1.0))
            }
            fn value(&self) -> Option<f64> {
                self.0.value()
            }
            fn reset(&mut self) {
                self.0 = Mean::default();
            }
            fn state(&self) -> Vec<f64> {
                self.0.state()
            }
            fn load_state(&mut self, state: &[f64]) {
                self.0.load_state(state);
            }
        }
    };
}

/// Mean cumulative reward of the episodes. Its name is `Reward`.
#[derive(Clone, Debug, Default)]
pub struct CumulativeRewardMetric(Mean);
mean_metric!(
    CumulativeRewardMetric,
    CumulativeRewardInput.cum_reward,
    "Reward",
    None::<&str>,
    true
);

/// Mean length of the episodes. Its name is `Episode length`. Whether longer is better depends on
/// the environment; here it is taken to be, as in CartPole.
#[derive(Clone, Debug, Default)]
pub struct EpisodeLengthMetric(Mean);
mean_metric!(
    EpisodeLengthMetric,
    EpisodeLengthInput.episode_length,
    "Episode length",
    Some("steps"),
    true
);

/// Mean exploration rate of the steps. Its name is `Exploration rate`.
#[derive(Clone, Debug, Default)]
pub struct ExplorationRateMetric(Mean);
mean_metric!(
    ExplorationRateMetric,
    ExplorationRateInput.exploration_rate,
    "Exploration rate",
    None::<&str>,
    false
);
