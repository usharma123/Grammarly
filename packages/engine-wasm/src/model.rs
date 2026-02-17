/// MLP models for scoring lint relevance and rewrite quality.
///
/// Lint MLP: 64 -> 32 (ReLU) -> 1 (sigmoid)
/// Rewrite MLP: 12 -> 8 (ReLU) -> 1 (sigmoid)
///
/// Binary format v2:
///   [0..4]   u32 LE: version (2)
///   [4..8]   u32 LE: input_dim
///   [8..12]  u32 LE: hidden_dim
///   [12..16] u32 LE: output_dim (1)
///   [16..]   W1 (input*hidden f32), b1 (hidden f32), W2 (hidden f32), b2 (1 f32)
///
/// Backward compat: if file size matches v1 format (logistic regression),
/// loads as single-layer model.

const FEATURE_DIM: usize = 64;
const LINT_HIDDEN_DIM: usize = 32;
const REWRITE_FEATURE_DIM: usize = 12;
const REWRITE_HIDDEN_DIM: usize = 8;

const V2_HEADER_SIZE: usize = 16;
#[cfg(test)]
const V1_LINT_SIZE: usize = (FEATURE_DIM + 1) * 4; // 260 bytes

/// Raw bytes of the trained model.
static MODEL_BYTES: &[u8] = include_bytes!("../model_weights.bin");
/// Raw bytes of the rewrite ranker model.
static REWRITE_MODEL_BYTES: &[u8] = include_bytes!("../rewrite_weights.bin");

// ── Lint MLP ────────────────────────────────────────────────────────────────

pub struct MlpModel {
    w1: Vec<f32>,   // input_dim * hidden_dim
    b1: Vec<f32>,   // hidden_dim
    w2: Vec<f32>,   // hidden_dim
    b2: f32,
    input_dim: usize,
    hidden_dim: usize,
    is_v1: bool,
    // v1 fallback fields
    v1_weights: [f32; FEATURE_DIM],
    v1_bias: f32,
}

impl MlpModel {
    pub fn new() -> Self {
        Self::from_bytes(MODEL_BYTES, FEATURE_DIM, LINT_HIDDEN_DIM)
    }

    fn from_bytes(bytes: &[u8], input_dim: usize, _hidden_dim: usize) -> Self {
        let v1_size = (input_dim + 1) * 4;

        // Check for v2 format
        if bytes.len() >= V2_HEADER_SIZE {
            let version = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            if version == 2 {
                let file_input = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
                let file_hidden = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
                let _output = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;

                let expected = V2_HEADER_SIZE
                    + (file_input * file_hidden + file_hidden + file_hidden + 1) * 4;

                if bytes.len() >= expected {
                    return Self::load_v2(bytes, file_input, file_hidden);
                }
            }
        }

        // Fallback: v1 logistic regression
        if bytes.len() >= v1_size {
            return Self::load_v1(bytes, input_dim);
        }

        // Neither format: use placeholder
        Self::new_placeholder()
    }

    fn load_v2(bytes: &[u8], input_dim: usize, hidden_dim: usize) -> Self {
        let mut offset = V2_HEADER_SIZE;

        let w1_len = input_dim * hidden_dim;
        let mut w1 = vec![0.0f32; w1_len];
        for i in 0..w1_len {
            w1[i] = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            offset += 4;
        }

        let mut b1 = vec![0.0f32; hidden_dim];
        for i in 0..hidden_dim {
            b1[i] = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            offset += 4;
        }

        let mut w2 = vec![0.0f32; hidden_dim];
        for i in 0..hidden_dim {
            w2[i] = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            offset += 4;
        }

        let b2 = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());

        Self {
            w1,
            b1,
            w2,
            b2,
            input_dim,
            hidden_dim,
            is_v1: false,
            v1_weights: [0.0; FEATURE_DIM],
            v1_bias: 0.0,
        }
    }

    fn load_v1(bytes: &[u8], input_dim: usize) -> Self {
        let mut weights = [0.0f32; FEATURE_DIM];
        for i in 0..input_dim.min(FEATURE_DIM) {
            let offset = i * 4;
            weights[i] = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        }
        let bias_offset = input_dim * 4;
        let bias = f32::from_le_bytes(bytes[bias_offset..bias_offset + 4].try_into().unwrap());

        Self {
            w1: Vec::new(),
            b1: Vec::new(),
            w2: Vec::new(),
            b2: 0.0,
            input_dim,
            hidden_dim: 0,
            is_v1: true,
            v1_weights: weights,
            v1_bias: bias,
        }
    }

    #[allow(dead_code)]
    pub fn new_placeholder() -> Self {
        Self {
            w1: Vec::new(),
            b1: Vec::new(),
            w2: Vec::new(),
            b2: 0.0,
            input_dim: FEATURE_DIM,
            hidden_dim: 0,
            is_v1: true,
            v1_weights: [0.1; FEATURE_DIM],
            v1_bias: 0.0,
        }
    }

    pub fn predict(&self, features: &[f32; FEATURE_DIM]) -> f32 {
        if self.is_v1 {
            // v1 logistic regression
            let dot: f32 = self.v1_weights.iter().zip(features.iter()).map(|(w, x)| w * x).sum();
            return sigmoid(dot + self.v1_bias);
        }

        // v2 MLP: hidden = ReLU(W1 * x + b1), output = sigmoid(W2 * hidden + b2)
        let mut hidden = vec![0.0f32; self.hidden_dim];
        for h in 0..self.hidden_dim {
            let mut sum = self.b1[h];
            for i in 0..self.input_dim.min(FEATURE_DIM) {
                sum += self.w1[h * self.input_dim + i] * features[i];
            }
            hidden[h] = relu(sum);
        }

        let mut out = self.b2;
        for h in 0..self.hidden_dim {
            out += self.w2[h] * hidden[h];
        }
        sigmoid(out)
    }
}

// ── Rewrite MLP ─────────────────────────────────────────────────────────────

pub struct RewriteMlpModel {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
    input_dim: usize,
    hidden_dim: usize,
    is_v1: bool,
    v1_weights: [f32; REWRITE_FEATURE_DIM],
    v1_bias: f32,
}

impl RewriteMlpModel {
    pub fn new() -> Self {
        Self::from_bytes(REWRITE_MODEL_BYTES, REWRITE_FEATURE_DIM, REWRITE_HIDDEN_DIM)
    }

    fn from_bytes(bytes: &[u8], input_dim: usize, _hidden_dim: usize) -> Self {
        let v1_size = (input_dim + 1) * 4;

        if bytes.len() >= V2_HEADER_SIZE {
            let version = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            if version == 2 {
                let file_input = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
                let file_hidden = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;

                let expected = V2_HEADER_SIZE
                    + (file_input * file_hidden + file_hidden + file_hidden + 1) * 4;

                if bytes.len() >= expected {
                    return Self::load_v2(bytes, file_input, file_hidden);
                }
            }
        }

        if bytes.len() >= v1_size {
            return Self::load_v1(bytes, input_dim);
        }

        Self::new_placeholder()
    }

    fn load_v2(bytes: &[u8], input_dim: usize, hidden_dim: usize) -> Self {
        let mut offset = V2_HEADER_SIZE;

        let w1_len = input_dim * hidden_dim;
        let mut w1 = vec![0.0f32; w1_len];
        for i in 0..w1_len {
            w1[i] = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            offset += 4;
        }

        let mut b1 = vec![0.0f32; hidden_dim];
        for i in 0..hidden_dim {
            b1[i] = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            offset += 4;
        }

        let mut w2 = vec![0.0f32; hidden_dim];
        for i in 0..hidden_dim {
            w2[i] = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            offset += 4;
        }

        let b2 = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());

        Self {
            w1,
            b1,
            w2,
            b2,
            input_dim,
            hidden_dim,
            is_v1: false,
            v1_weights: [0.0; REWRITE_FEATURE_DIM],
            v1_bias: 0.0,
        }
    }

    fn load_v1(bytes: &[u8], input_dim: usize) -> Self {
        let mut weights = [0.0f32; REWRITE_FEATURE_DIM];
        for i in 0..input_dim.min(REWRITE_FEATURE_DIM) {
            let offset = i * 4;
            weights[i] = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        }
        let bias_offset = input_dim * 4;
        let bias = f32::from_le_bytes(bytes[bias_offset..bias_offset + 4].try_into().unwrap());

        Self {
            w1: Vec::new(),
            b1: Vec::new(),
            w2: Vec::new(),
            b2: 0.0,
            input_dim,
            hidden_dim: 0,
            is_v1: true,
            v1_weights: weights,
            v1_bias: bias,
        }
    }

    #[allow(dead_code)]
    pub fn new_placeholder() -> Self {
        Self {
            w1: Vec::new(),
            b1: Vec::new(),
            w2: Vec::new(),
            b2: 0.0,
            input_dim: REWRITE_FEATURE_DIM,
            hidden_dim: 0,
            is_v1: true,
            v1_weights: [0.05; REWRITE_FEATURE_DIM],
            v1_bias: 0.0,
        }
    }

    pub fn predict(&self, features: &[f32; REWRITE_FEATURE_DIM]) -> f32 {
        if self.is_v1 {
            let dot: f32 = self.v1_weights.iter().zip(features.iter()).map(|(w, x)| w * x).sum();
            return sigmoid(dot + self.v1_bias);
        }

        let mut hidden = vec![0.0f32; self.hidden_dim];
        for h in 0..self.hidden_dim {
            let mut sum = self.b1[h];
            for i in 0..self.input_dim.min(REWRITE_FEATURE_DIM) {
                sum += self.w1[h * self.input_dim + i] * features[i];
            }
            hidden[h] = relu(sum);
        }

        let mut out = self.b2;
        for h in 0..self.hidden_dim {
            out += self.w2[h] * hidden[h];
        }
        sigmoid(out)
    }
}

// ── Activation functions ────────────────────────────────────────────────────

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn relu(x: f32) -> f32 {
    x.max(0.0)
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trained_weights_load() {
        let model = MlpModel::new();
        // Model should load without panic
        let features = [0.5f32; FEATURE_DIM];
        let score = model.predict(&features);
        assert!(score.is_finite(), "score should be finite");
        assert!(score >= 0.0 && score <= 1.0, "score should be in [0, 1]");
    }

    #[test]
    fn placeholder_weights_show_all() {
        let model = MlpModel::new_placeholder();
        let features = [0.5f32; FEATURE_DIM];
        let score = model.predict(&features);
        assert!(score > 0.5, "placeholder model should show all lints");
    }

    #[test]
    fn rewrite_weights_load() {
        let model = RewriteMlpModel::new();
        let features = [0.2f32; REWRITE_FEATURE_DIM];
        let score = model.predict(&features);
        assert!(score.is_finite(), "rewrite score should be finite");
        assert!(score >= 0.0 && score <= 1.0, "score should be in [0, 1]");
    }

    #[test]
    fn v1_backward_compat() {
        // Simulate v1 format: 65 f32s (260 bytes)
        let mut v1_bytes = vec![0u8; V1_LINT_SIZE];
        // Set first weight to 1.0
        v1_bytes[0..4].copy_from_slice(&1.0f32.to_le_bytes());
        let model = MlpModel::from_bytes(&v1_bytes, FEATURE_DIM, LINT_HIDDEN_DIM);
        assert!(model.is_v1, "should load as v1");
        let mut features = [0.0f32; FEATURE_DIM];
        features[0] = 1.0;
        let score = model.predict(&features);
        assert!(score.is_finite());
    }

    #[test]
    fn mlp_forward_pass_known_values() {
        // Build a minimal v2 model: input_dim=2, hidden_dim=2
        let input_dim = 2usize;
        let hidden_dim = 2usize;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&2u32.to_le_bytes()); // version
        bytes.extend_from_slice(&(input_dim as u32).to_le_bytes());
        bytes.extend_from_slice(&(hidden_dim as u32).to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes()); // output_dim

        // W1: [[1, 0], [0, 1]] (identity-like)
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        // b1: [0, 0]
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        // W2: [1, 1]
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        // b2: 0
        bytes.extend_from_slice(&0.0f32.to_le_bytes());

        // Use a small model to test (we can't use FEATURE_DIM=64 here easily)
        // Test via RewriteMlpModel with smaller dims
        // Actually, let's test the MLP logic directly
        let model = MlpModel {
            w1: vec![1.0, 0.0, 0.0, 1.0],
            b1: vec![0.0, 0.0],
            w2: vec![1.0, 1.0],
            b2: 0.0,
            input_dim: 2,
            hidden_dim: 2,
            is_v1: false,
            v1_weights: [0.0; FEATURE_DIM],
            v1_bias: 0.0,
        };

        // With input [1.0, 1.0, 0, 0, ...]:
        // hidden = ReLU([1*1+0*1, 0*1+1*1]) = [1, 1]
        // output = sigmoid(1*1 + 1*1 + 0) = sigmoid(2) ≈ 0.88
        let mut features = [0.0f32; FEATURE_DIM];
        features[0] = 1.0;
        features[1] = 1.0;
        let score = model.predict(&features);
        let expected = sigmoid(2.0);
        assert!(
            (score - expected).abs() < 0.01,
            "expected ~{:.3}, got {:.3}",
            expected,
            score
        );
    }
}
