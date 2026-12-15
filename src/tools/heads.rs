//! Small classifiers ("heads") over request embeddings: does this need a tool,
//! does it read or change something. Each is a multinomial logistic
//! regression trained when the tool index is built, from the same example
//! requests (milliseconds of work), so there are no weights to ship and new
//! tools' examples count immediately.

/// A trained classifier over fixed-length vectors.
#[derive(Debug, Clone)]
pub struct Head {
    classes: Vec<&'static str>,
    /// Per class: one weight per input, then the bias.
    weights: Vec<Vec<f32>>,
}

/// Training settings (the defaults suit a few hundred examples).
#[derive(Debug, Clone, Copy)]
pub struct Training {
    pub epochs: usize,
    pub learning_rate: f32,
    /// L2 penalty, which keeps the model from memorizing the examples.
    pub l2: f32,
}

impl Default for Training {
    fn default() -> Self {
        Self {
            epochs: 1000,
            learning_rate: 2.0,
            l2: 1e-4,
        }
    }
}

fn softmax(logits: &mut [f32]) {
    let max = logits.iter().copied().fold(f32::MIN, f32::max);
    let mut sum = 0.0;
    for l in logits.iter_mut() {
        *l = (*l - max).exp();
        sum += *l;
    }
    for l in logits.iter_mut() {
        *l /= sum;
    }
}

impl Head {
    /// Trains on `samples` of `(input, class index)`. Classes are weighted
    /// equally however many examples each has. `None` when a class has no
    /// examples or inputs differ in length.
    pub fn train(
        classes: &[&'static str],
        samples: &[(&[f32], usize)],
        training: Training,
    ) -> Option<Self> {
        let dim = samples.first()?.0.len();
        let k = classes.len();
        let mut counts = vec![0usize; k];
        for (x, c) in samples {
            if x.len() != dim || *c >= k {
                return None;
            }
            counts[*c] += 1;
        }
        if counts.contains(&0) {
            return None;
        }
        // Each class contributes equally to the loss.
        let class_weight: Vec<f32> = counts
            .iter()
            .map(|&n| samples.len() as f32 / (k as f32 * n as f32))
            .collect();
        let mut head = Self {
            classes: classes.to_vec(),
            weights: vec![vec![0.0; dim + 1]; k],
        };
        let n = samples.len() as f32;
        let mut grad = vec![vec![0.0f32; dim + 1]; k];
        let mut probs = vec![0.0f32; k];
        for _ in 0..training.epochs {
            for g in &mut grad {
                g.iter_mut().for_each(|v| *v = 0.0);
            }
            for (x, c) in samples {
                head.logits_into(x, &mut probs);
                softmax(&mut probs);
                let w = class_weight[*c];
                for (j, p) in probs.iter().enumerate() {
                    let err = w * (p - f32::from(u8::from(j == *c)));
                    let g = &mut grad[j];
                    for (gi, xi) in g.iter_mut().zip(x.iter()) {
                        *gi += err * xi;
                    }
                    g[dim] += err;
                }
            }
            for (wj, gj) in head.weights.iter_mut().zip(&grad) {
                for (i, (w, g)) in wj.iter_mut().zip(gj).enumerate() {
                    let penalty = if i < dim { training.l2 * *w } else { 0.0 };
                    *w -= training.learning_rate * (g / n + penalty);
                }
            }
        }
        Some(head)
    }

    fn logits_into(&self, x: &[f32], out: &mut [f32]) {
        let dim = x.len();
        for (o, w) in out.iter_mut().zip(&self.weights) {
            *o = w[..dim].iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + w[dim];
        }
    }

    /// The probability of each class for `x`, in the order given to [`train`](Self::train).
    pub fn probabilities(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; self.classes.len()];
        self.logits_into(x, &mut out);
        softmax(&mut out);
        out
    }

    /// The probability that `x` is in `class` (0 for unknown classes).
    pub fn probability(&self, x: &[f32], class: &str) -> f32 {
        self.classes
            .iter()
            .position(|c| *c == class)
            .map_or(0.0, |i| self.probabilities(x)[i])
    }

    pub fn classes(&self) -> &[&'static str] {
        &self.classes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_two_clusters_despite_imbalance() {
        let a: Vec<Vec<f32>> = (0..40).map(|i| vec![1.0, 0.1 * (i % 3) as f32]).collect();
        let b: Vec<Vec<f32>> = (0..4).map(|i| vec![-1.0, 0.1 * i as f32]).collect();
        let samples: Vec<(&[f32], usize)> = a
            .iter()
            .map(|x| (x.as_slice(), 0))
            .chain(b.iter().map(|x| (x.as_slice(), 1)))
            .collect();
        let head = Head::train(&["a", "b"], &samples, Training::default()).unwrap();
        assert!(head.probability(&[0.9, 0.0], "a") > 0.8);
        assert!(head.probability(&[-0.9, 0.2], "b") > 0.8);
    }

    #[test]
    fn needs_every_class() {
        let x = [1.0f32];
        assert!(Head::train(&["a", "b"], &[(&x[..], 0)], Training::default()).is_none());
    }
}
