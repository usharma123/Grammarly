/// Feedback loader: parse exported feedback JSON into training samples.
///
/// Feedback events are privacy-safe (no raw text) and map to training labels:
///   - accepted -> positive sample (label=1.0)
///   - dismissed -> negative sample (label=0.0)
///   - shown (not acted on) -> weak negative (label=0.2)

use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
pub struct FeedbackEvent {
    pub action: String,
    pub rule_id: String,
    pub family: String,
    pub suggestion_id: String,
    pub severity: String,
    pub show_score_bin: f64,
    pub doc_len_bucket: String,
    pub tone_mode: String,
}

#[derive(Clone, Debug)]
pub struct FeedbackSample {
    pub rule_id: String,
    pub family: String,
    pub severity: String,
    pub show_score_bin: f32,
    pub label: f32,
    pub weight: f32,
    pub suggestion_id: String,
}

/// Parse feedback JSON array into training samples.
pub fn load_feedback(json_str: &str) -> Vec<FeedbackSample> {
    let events: Vec<FeedbackEvent> = match serde_json::from_str(json_str) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Failed to parse feedback JSON: {}", e);
            return Vec::new();
        }
    };

    // Group events by suggestion_id to determine final action
    let mut by_id: std::collections::HashMap<String, Vec<&FeedbackEvent>> =
        std::collections::HashMap::new();
    for event in &events {
        by_id
            .entry(event.suggestion_id.clone())
            .or_default()
            .push(event);
    }

    let mut samples = Vec::new();
    for (suggestion_id, group) in &by_id {
        // Find the most decisive action for this suggestion
        let has_accepted = group.iter().any(|e| e.action == "accepted");
        let has_dismissed = group.iter().any(|e| e.action == "dismissed");
        let has_shown = group.iter().any(|e| e.action == "shown");

        let representative = group.last().unwrap();

        let (label, weight) = if has_accepted {
            (1.0f32, 1.0f32)
        } else if has_dismissed {
            (0.0f32, 1.5f32) // Dismissed -> strong negative
        } else if has_shown {
            (0.2f32, 0.5f32) // Shown but ignored -> weak negative
        } else {
            continue;
        };

        samples.push(FeedbackSample {
            rule_id: representative.rule_id.clone(),
            family: representative.family.clone(),
            severity: representative.severity.clone(),
            show_score_bin: representative.show_score_bin as f32,
            label,
            weight,
            suggestion_id: suggestion_id.clone(),
        });
    }

    samples
}

/// Identify hard negatives: dismissed suggestions that were scored highly by the model.
pub fn mine_hard_negatives(samples: &[FeedbackSample], score_threshold: f32) -> Vec<FeedbackSample> {
    samples
        .iter()
        .filter(|s| s.label == 0.0 && s.show_score_bin >= score_threshold)
        .cloned()
        .map(|mut s| {
            s.weight *= 2.5; // Upweight hard negatives
            s
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_feedback() {
        let json = r#"[
            {"action":"shown","rule_id":"Spelling","family":"spelling","suggestion_id":"abc123","severity":"error","show_score_bin":0.9,"doc_len_bucket":"short","tone_mode":"neutral"},
            {"action":"accepted","rule_id":"Spelling","family":"spelling","suggestion_id":"abc123","severity":"error","show_score_bin":0.9,"doc_len_bucket":"short","tone_mode":"neutral"},
            {"action":"shown","rule_id":"Grammar","family":"grammar_fix","suggestion_id":"def456","severity":"warn","show_score_bin":0.7,"doc_len_bucket":"medium","tone_mode":"neutral"},
            {"action":"dismissed","rule_id":"Grammar","family":"grammar_fix","suggestion_id":"def456","severity":"warn","show_score_bin":0.7,"doc_len_bucket":"medium","tone_mode":"neutral"}
        ]"#;

        let samples = load_feedback(json);
        assert_eq!(samples.len(), 2);

        let accepted = samples.iter().find(|s| s.suggestion_id == "abc123").unwrap();
        assert_eq!(accepted.label, 1.0);

        let dismissed = samples.iter().find(|s| s.suggestion_id == "def456").unwrap();
        assert_eq!(dismissed.label, 0.0);
    }

    #[test]
    fn test_mine_hard_negatives() {
        let samples = vec![
            FeedbackSample {
                rule_id: "Grammar".into(),
                family: "grammar_fix".into(),
                severity: "warn".into(),
                show_score_bin: 0.8,
                label: 0.0,
                weight: 1.5,
                suggestion_id: "a".into(),
            },
            FeedbackSample {
                rule_id: "Spelling".into(),
                family: "spelling".into(),
                severity: "error".into(),
                show_score_bin: 0.3,
                label: 0.0,
                weight: 1.5,
                suggestion_id: "b".into(),
            },
        ];

        let hard = mine_hard_negatives(&samples, 0.6);
        assert_eq!(hard.len(), 1);
        assert_eq!(hard[0].suggestion_id, "a");
        assert!(hard[0].weight > 3.0); // 1.5 * 2.5
    }
}
