mod featurize;
#[allow(dead_code)]
mod feedback_loader;
mod model;
mod rewrite;
mod rewrite_templates;

use featurize::featurize;
use model::{MlpModel, RewriteMlpModel};
use rewrite::{featurize_rewrite, generate_rewrite_candidates, passes_semantic_guardrails};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use harper_core::linting::{LintGroup, LintKind, Linter, Suggestion};
use harper_core::spell::FstDictionary;
use harper_core::weir::WeirLinter;
use harper_core::{remove_overlaps, Dialect, Document};

fn score_threshold_for_kind(kind: LintKind) -> f32 {
    match kind {
        // Keep core correctness lints permissive.
        LintKind::Spelling | LintKind::Typo => 0.20,
        LintKind::Grammar
        | LintKind::Agreement
        | LintKind::Punctuation
        | LintKind::Capitalization
        | LintKind::BoundaryError
        | LintKind::Malapropism
        | LintKind::Eggcorn
        | LintKind::Repetition => 0.20,
        // Keep stylistic/formatting lints stricter to suppress noise.
        LintKind::Style
        | LintKind::Redundancy
        | LintKind::WordChoice
        | LintKind::Enhancement
        | LintKind::Readability
        | LintKind::Formatting => 0.65,
        _ => 0.45,
    }
}

const MAX_REWRITE_CANDIDATES: usize = 8;
const MAX_REWRITE_TEXT_CHARS: usize = 3000;
const CONSERVATIVE_REWRITE_MODE: bool = true;

fn rewrite_threshold_for_rule(rule_id: &str, family: &str, severity: &str) -> f32 {
    let mut threshold: f32 = if CONSERVATIVE_REWRITE_MODE {
        match severity {
            "warn" => 0.56f32,
            "info" => 0.66f32,
            _ => 0.62f32,
        }
    } else {
        match severity {
            "warn" => 0.48f32,
            "info" => 0.58f32,
            _ => 0.54f32,
        }
    };

    // Per-rule overrides tuned for acceptability.
    threshold = match rule_id {
        "BestPracticeShouldHave" | "BestPracticeCouldHave" | "BestPracticeWouldHave" => 0.44f32,
        "GrammarPronounAgreement" | "GrammarEachHas" | "GrammarStrayCharacter" => 0.46f32,
        "BestPracticeRegardless" => 0.48f32,
        "BestPracticeAnyway" => 0.58f32,
        "ConciseBecause" | "ConciseInOrderToTo" => 0.62f32,
        "ConciseNow" | "ConciseAtThisPoint" => 0.66f32,
        "ConciseMany" | "ConciseSeveral" | "ConciseInOrderToFor" => 0.68f32,
        "PlainLanguageUse" => 0.64f32,
        _ => threshold,
    };

    // Family-wide floor to avoid weak stylistic rewrites.
    if family == "concise" || family == "formality" {
        threshold = threshold.max(if CONSERVATIVE_REWRITE_MODE { 0.62f32 } else { 0.56f32 });
    }
    threshold
}

fn is_universally_suppressed(flagged: &str, span_start: usize, span_end: usize, text_len: usize) -> bool {
    // Suppress whitespace/punctuation-only spans.
    if !flagged.is_empty()
        && flagged
            .chars()
            .all(|c| c.is_whitespace() || c.is_ascii_punctuation())
    {
        return true;
    }
    // Suppress lints spanning an excessively large chunk of text.
    if text_len > 0 && (span_end.saturating_sub(span_start) as f32 / text_len as f32) > 0.4 {
        return true;
    }
    false
}

// ── Serializable output types ────────────────────────────────────────────────

#[derive(Serialize, Deserialize)]
struct LintOutput {
    /// UTF-16 code unit offset — start
    start: u32,
    /// UTF-16 code unit offset — end
    end: u32,
    message: String,
    severity: String,
    rule_id: String,
    suggestions: Vec<String>,
    show_score: f32,
    suggestion_id: String,
    family: String,
    source: String,
}

/// FNV-1a hash (32-bit) for generating suggestion IDs.
fn fnv1a(data: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for &byte in data {
        hash ^= byte as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

/// Derive a family string from a LintKind.
fn lint_kind_to_family(kind: LintKind) -> &'static str {
    match kind {
        LintKind::Spelling | LintKind::Typo => "spelling",
        LintKind::Grammar | LintKind::Agreement | LintKind::Malapropism | LintKind::Eggcorn => {
            "grammar_fix"
        }
        LintKind::Punctuation | LintKind::Capitalization | LintKind::BoundaryError => {
            "punctuation"
        }
        LintKind::Style | LintKind::Redundancy | LintKind::WordChoice => "concise",
        LintKind::Enhancement | LintKind::Readability => "readability",
        LintKind::Repetition => "repetition",
        LintKind::Formatting => "formatting",
        _ => "other",
    }
}

/// Generate a deterministic suggestion ID from rule_id, span, and first suggestion.
fn make_suggestion_id(
    rule_id: &str,
    start_utf16: u32,
    end_utf16: u32,
    suggestions: &[String],
) -> String {
    let key = format!(
        "{}|{}|{}|{}",
        rule_id,
        start_utf16,
        end_utf16,
        suggestions.first().map(|s| s.as_str()).unwrap_or("")
    );
    format!("{:08x}", fnv1a(key.as_bytes()))
}

// ── UTF-16 conversion ────────────────────────────────────────────────────────

/// Build a mapping from char index → UTF-16 code unit offset.
/// The returned vec has length = char_count + 1 (sentinel for end positions).
fn char_to_utf16_offsets(text: &str) -> Vec<u32> {
    let mut map = Vec::with_capacity(text.len());
    let mut utf16_pos: u32 = 0;
    for ch in text.chars() {
        map.push(utf16_pos);
        utf16_pos += ch.len_utf16() as u32;
    }
    map.push(utf16_pos); // sentinel
    map
}

/// Map a LintKind to a severity string for the frontend.
fn lint_kind_to_severity(kind: LintKind) -> &'static str {
    match kind {
        LintKind::Spelling | LintKind::Typo => "error",
        LintKind::Grammar
        | LintKind::Agreement
        | LintKind::Punctuation
        | LintKind::Capitalization
        | LintKind::BoundaryError
        | LintKind::Malapropism
        | LintKind::Eggcorn
        | LintKind::Repetition => "warn",
        _ => "info",
    }
}

/// Severity to numeric level for featurization.
fn severity_to_level(kind: LintKind) -> u8 {
    match lint_kind_to_severity(kind) {
        "error" => 2,
        "warn" => 1,
        _ => 0,
    }
}

/// Convert a harper Suggestion into a plain string replacement.
fn suggestion_to_string(suggestion: &Suggestion, source: &[char]) -> Option<String> {
    match suggestion {
        Suggestion::ReplaceWith(chars) => Some(chars.iter().collect()),
        Suggestion::InsertAfter(chars) => {
            let _ = source;
            Some(chars.iter().collect())
        }
        Suggestion::Remove => Some(String::new()),
    }
}

fn compute_min_suggestion_len_delta(flagged: &str, suggestions: &[String]) -> usize {
    if suggestions.is_empty() {
        return 0;
    }
    let flagged_len = flagged.chars().count();
    suggestions
        .iter()
        .map(|s| s.chars().count().abs_diff(flagged_len))
        .min()
        .unwrap_or(0)
}

/// Format a LintKind into a rule_id string.
fn lint_kind_to_rule_id(kind: LintKind) -> String {
    format!("{:?}", kind)
}

// ── Engine ───────────────────────────────────────────────────────────────────

#[wasm_bindgen]
pub struct Engine {
    lint_group: LintGroup,
    model: MlpModel,
    rewrite_model: RewriteMlpModel,
}

#[wasm_bindgen]
impl Engine {
    /// Create a new lint engine with Harper's curated dictionary, default rules,
    /// and custom Weir style rules.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        let dictionary = FstDictionary::curated();
        let mut lint_group = LintGroup::new_curated(dictionary, Dialect::American);

        // Register custom Weir style rules
        let weir_rules: &[(&str, &str)] = &[
            (
                "AvoidVeryMuch",
                include_str!("weir_rules/avoid_very_much.weir"),
            ),
            (
                "AvoidReallyGood",
                include_str!("weir_rules/avoid_really_good.weir"),
            ),
            (
                "AvoidInOrderTo",
                include_str!("weir_rules/avoid_in_order_to.weir"),
            ),
            (
                "AvoidAtThisPoint",
                include_str!("weir_rules/avoid_at_this_point.weir"),
            ),
            (
                "AvoidDueToFact",
                include_str!("weir_rules/avoid_due_to_fact.weir"),
            ),
            (
                "AvoidItIsBasically",
                include_str!("weir_rules/avoid_it_is_basically.weir"),
            ),
        ];

        for (name, code) in weir_rules {
            if let Ok(linter) = WeirLinter::new(code) {
                lint_group.add_chunk_expr_linter(*name, linter);
            }
        }

        Self {
            lint_group,
            model: MlpModel::new(),
            rewrite_model: RewriteMlpModel::new(),
        }
    }

    /// Run the lint engine on the provided text.
    ///
    /// Returns a JSON array of lint objects with UTF-16 spans.
    /// `max_lints`: cap on number of results (0 = no cap, default 30)
    /// `mode`: "full" or "paragraph" (currently unused, reserved for future)
    pub fn lint(&mut self, text: &str, max_lints: u32, _mode: &str) -> JsValue {
        let max = if max_lints == 0 { 30 } else { max_lints as usize };

        // Parse document
        let doc = Document::new_plain_english_curated(text);
        let source: Vec<char> = text.chars().collect();

        // Run Harper core lints
        let mut lints = self.lint_group.lint(&doc);

        // Deduplicate overlapping lints (harper utility keeps higher-priority)
        remove_overlaps(&mut lints);

        // Build UTF-16 offset map
        let utf16_map = char_to_utf16_offsets(text);

        // Featurize, score, and convert
        let text_len = source.len();
        let mut output: Vec<LintOutput> = lints
            .iter()
            .filter_map(|lint| {
                let span_start = lint.span.start;
                let span_end = lint.span.end;

                // Bounds check
                if span_start >= utf16_map.len() || span_end >= utf16_map.len() {
                    return None;
                }

                let start_utf16 = utf16_map[span_start];
                let end_utf16 = utf16_map[span_end];

                let flagged: String = source
                    .get(span_start..span_end)
                    .map(|s| s.iter().collect())
                    .unwrap_or_default();

                let rule_id = lint_kind_to_rule_id(lint.lint_kind);
                let severity = lint_kind_to_severity(lint.lint_kind);
                let sev_level = severity_to_level(lint.lint_kind);

                // Collect suggestion strings (cap at 3)
                let suggestions: Vec<String> = lint
                    .suggestions
                    .iter()
                    .filter_map(|s| suggestion_to_string(s, &source))
                    .take(3)
                    .collect();
                let min_suggestion_len_delta =
                    compute_min_suggestion_len_delta(&flagged, &suggestions);

                // Featurize and score
                let features = featurize(
                    &rule_id,
                    span_start,
                    span_end,
                    text_len,
                    &flagged,
                    suggestions.len(),
                    min_suggestion_len_delta,
                    sev_level,
                    text,
                    suggestions.first().map(|s| s.as_str()),
                );
                let show_score = self.model.predict(&features);
                if is_universally_suppressed(&flagged, span_start, span_end, text_len) {
                    return None;
                }
                let threshold = score_threshold_for_kind(lint.lint_kind);
                if show_score < threshold {
                    return None;
                }

                let suggestion_id =
                    make_suggestion_id(&rule_id, start_utf16, end_utf16, &suggestions);
                let family = lint_kind_to_family(lint.lint_kind).to_string();

                Some(LintOutput {
                    start: start_utf16,
                    end: end_utf16,
                    message: lint.message.clone(),
                    severity: severity.to_string(),
                    rule_id,
                    suggestions,
                    show_score,
                    suggestion_id,
                    family,
                    source: "harper".to_string(),
                })
            })
            .collect();

        // Add local rewrite suggestions (semantics/clarity/conciseness) for short docs.
        if text_len <= MAX_REWRITE_TEXT_CHARS {
            for candidate in generate_rewrite_candidates(text, MAX_REWRITE_CANDIDATES) {
                if candidate.start_char >= utf16_map.len() || candidate.end_char >= utf16_map.len() {
                    continue;
                }
                if candidate.start_char >= candidate.end_char {
                    continue;
                }

                let original: String = source
                    .get(candidate.start_char..candidate.end_char)
                    .map(|s| s.iter().collect())
                    .unwrap_or_default();
                if original.is_empty() {
                    continue;
                }
                if !passes_semantic_guardrails(&original, &candidate.replacement) {
                    continue;
                }

                let features = featurize_rewrite(
                    &original,
                    &candidate.replacement,
                    &candidate.rule_id,
                    candidate.base_priority,
                );
                let show_score = self.rewrite_model.predict(&features);
                // Extra acceptance gates for conservative high-quality rewrites.
                let fluency_delta = features[8];
                let grammar_fix_delta = features[9];
                let entity_preservation = features[10];
                let conservative_edit = features[11];
                if CONSERVATIVE_REWRITE_MODE
                    && (fluency_delta < 0.45 || grammar_fix_delta < 0.4 || entity_preservation < 1.0)
                {
                    continue;
                }
                if conservative_edit < 0.08 {
                    continue;
                }
                if show_score < rewrite_threshold_for_rule(&candidate.rule_id, candidate.family, candidate.severity)
                {
                    continue;
                }

                let start_utf16 = utf16_map[candidate.start_char];
                let end_utf16 = utf16_map[candidate.end_char];
                let duplicate = output.iter().any(|existing| {
                    existing.start == start_utf16
                        && existing.end == end_utf16
                        && existing
                            .suggestions
                            .iter()
                            .any(|s| s == &candidate.replacement)
                });
                if duplicate {
                    continue;
                }

                let rewrite_suggestions = vec![candidate.replacement];
                let suggestion_id = make_suggestion_id(
                    &candidate.rule_id,
                    start_utf16,
                    end_utf16,
                    &rewrite_suggestions,
                );

                output.push(LintOutput {
                    start: start_utf16,
                    end: end_utf16,
                    message: candidate.message,
                    severity: candidate.severity.to_string(),
                    rule_id: candidate.rule_id,
                    suggestions: rewrite_suggestions,
                    show_score,
                    suggestion_id,
                    family: candidate.family.to_string(),
                    source: "rewrite_template".to_string(),
                });
            }
        }

        // Sort by score descending, take top N
        output.sort_by(|a, b| b.show_score.partial_cmp(&a.show_score).unwrap());
        output.truncate(max);

        serde_wasm_bindgen::to_value(&output).unwrap_or(JsValue::NULL)
    }

    /// Run the lint engine with extended options.
    ///
    /// `options_js` is a JS object with optional fields:
    ///   - `tone_mode`: "neutral" | "formal" (default "neutral")
    ///   - `max_lints`: u32 (default 30)
    ///   - `mode`: string (reserved)
    pub fn lint_with_options(&mut self, text: &str, options_js: JsValue) -> JsValue {
        let options: LintOptions = serde_wasm_bindgen::from_value(options_js).unwrap_or_default();
        let max_lints = options.max_lints.unwrap_or(30);
        let mode = options.mode.as_deref().unwrap_or("full");
        let tone_mode = options.tone_mode.as_deref().unwrap_or("neutral");

        // Use the base lint method
        let result = self.lint(text, max_lints, mode);

        // If formal tone mode, post-process to adjust formality suggestions
        if tone_mode == "formal" {
            if let Ok(mut lints) =
                serde_wasm_bindgen::from_value::<Vec<LintOutput>>(result.clone())
            {
                // Lower thresholds for formality family (already included due to templates)
                // Add formality-specific rewrite candidates that may have been filtered
                let utf16_map = char_to_utf16_offsets(text);
                let source: Vec<char> = text.chars().collect();

                for candidate in generate_rewrite_candidates(text, 16) {
                    if candidate.family != "formality" {
                        continue;
                    }
                    if candidate.start_char >= utf16_map.len()
                        || candidate.end_char >= utf16_map.len()
                    {
                        continue;
                    }

                    let original: String = source
                        .get(candidate.start_char..candidate.end_char)
                        .map(|s| s.iter().collect())
                        .unwrap_or_default();
                    if original.is_empty() || original.eq_ignore_ascii_case(&candidate.replacement)
                    {
                        continue;
                    }
                    if !passes_semantic_guardrails(&original, &candidate.replacement) {
                        continue;
                    }

                    let start_utf16 = utf16_map[candidate.start_char];
                    let end_utf16 = utf16_map[candidate.end_char];

                    let duplicate = lints.iter().any(|existing| {
                        existing.start == start_utf16 && existing.end == end_utf16
                    });
                    if duplicate {
                        continue;
                    }

                    let features = featurize_rewrite(
                        &original,
                        &candidate.replacement,
                        &candidate.rule_id,
                        candidate.base_priority,
                    );
                    let show_score = self.rewrite_model.predict(&features);

                    // In formal mode, lower the threshold by 0.08
                    let threshold = (rewrite_threshold_for_rule(
                        &candidate.rule_id,
                        candidate.family,
                        candidate.severity,
                    ) - 0.08)
                        .max(0.3);

                    if show_score < threshold {
                        continue;
                    }

                    let rewrite_suggestions = vec![candidate.replacement];
                    let suggestion_id = make_suggestion_id(
                        &candidate.rule_id,
                        start_utf16,
                        end_utf16,
                        &rewrite_suggestions,
                    );

                    lints.push(LintOutput {
                        start: start_utf16,
                        end: end_utf16,
                        message: candidate.message,
                        severity: candidate.severity.to_string(),
                        rule_id: candidate.rule_id,
                        suggestions: rewrite_suggestions,
                        show_score,
                        suggestion_id,
                        family: candidate.family.to_string(),
                        source: "rewrite_template".to_string(),
                    });
                }

                lints.sort_by(|a, b| b.show_score.partial_cmp(&a.show_score).unwrap());
                lints.truncate(max_lints as usize);
                return serde_wasm_bindgen::to_value(&lints).unwrap_or(JsValue::NULL);
            }
        }

        result
    }
}

#[derive(Deserialize, Default)]
struct LintOptions {
    pub tone_mode: Option<String>,
    pub max_lints: Option<u32>,
    pub mode: Option<String>,
}

// ── Stub lints (fallback if harper-core fails) ──────────────────────────────

#[cfg(feature = "stub")]
#[wasm_bindgen]
pub fn stub_lint(text: &str) -> JsValue {
    let mut results: Vec<LintOutput> = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let utf16_map = char_to_utf16_offsets(text);

    // Check for "teh" → "the"
    let lower: String = text.to_lowercase();
    if let Some(pos) = lower.find("teh") {
        let char_start = text[..pos].chars().count();
        let char_end = char_start + 3;
        if char_end < utf16_map.len() {
            let stub_suggestions = vec!["the".to_string()];
            let stub_sid = make_suggestion_id(
                "StubTypo",
                utf16_map[char_start],
                utf16_map[char_end],
                &stub_suggestions,
            );
            results.push(LintOutput {
                start: utf16_map[char_start],
                end: utf16_map[char_end],
                message: "Did you mean \"the\"?".to_string(),
                severity: "error".to_string(),
                rule_id: "StubTypo".to_string(),
                suggestions: stub_suggestions,
                show_score: 0.99,
                suggestion_id: stub_sid,
                family: "spelling".to_string(),
                source: "harper".to_string(),
            });
        }
    }

    // Check for repeated words
    let words: Vec<&str> = text.split_whitespace().collect();
    for window in words.windows(2) {
        if window[0].to_lowercase() == window[1].to_lowercase() {
            let repeat_suggestions = vec![window[0].to_string()];
            let repeat_sid = make_suggestion_id("StubRepeat", 0, 0, &repeat_suggestions);
            results.push(LintOutput {
                start: 0,
                end: 0,
                message: format!("Repeated word: \"{}\"", window[0]),
                severity: "warn".to_string(),
                rule_id: "StubRepeat".to_string(),
                suggestions: repeat_suggestions,
                show_score: 0.90,
                suggestion_id: repeat_sid,
                family: "repetition".to_string(),
                source: "harper".to_string(),
            });
        }
    }

    serde_wasm_bindgen::to_value(&results).unwrap_or(JsValue::NULL)
}
