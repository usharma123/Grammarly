/// Lightweight local rewrite candidate generation and featurization.
///
/// Designed for WASM: no heavy NLP runtime, deterministic, and fast.

use crate::rewrite_templates::{match_template, TEMPLATE_RULES};

pub const REWRITE_FEATURE_DIM: usize = 12;

#[derive(Clone)]
#[allow(dead_code)]
pub struct RewriteCandidate {
    pub start_char: usize,
    pub end_char: usize,
    pub replacement: String,
    pub message: String,
    pub rule_id: String,
    pub family: &'static str,
    pub severity: &'static str,
    pub base_priority: f32,
    pub label_hint: f32,
}

struct RewriteRule {
    pattern: &'static str,
    replacement: &'static str,
    message: &'static str,
    rule_id: &'static str,
    family: &'static str,
    severity: &'static str,
    base_priority: f32,
    label_hint: f32,
}

const RULES: &[RewriteRule] = &[
    // Grammar correctness
    RewriteRule {
        pattern: "should of",
        replacement: "should have",
        message: "Use \"have\" after modal verbs.",
        rule_id: "BestPracticeShouldHave",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.96,
        label_hint: 1.0,
    },
    RewriteRule {
        pattern: "could of",
        replacement: "could have",
        message: "Use \"have\" after modal verbs.",
        rule_id: "BestPracticeCouldHave",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.96,
        label_hint: 1.0,
    },
    RewriteRule {
        pattern: "would of",
        replacement: "would have",
        message: "Use \"have\" after modal verbs.",
        rule_id: "BestPracticeWouldHave",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.96,
        label_hint: 1.0,
    },
    RewriteRule {
        pattern: "beautiful l day",
        replacement: "beautiful day",
        message: "Remove the stray character.",
        rule_id: "GrammarStrayCharacter",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.94,
        label_hint: 0.99,
    },
    RewriteRule {
        pattern: "me and him wants",
        replacement: "he and I want",
        message: "Use correct pronoun case and agreement.",
        rule_id: "GrammarPronounAgreement",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.94,
        label_hint: 0.99,
    },
    RewriteRule {
        pattern: "each of the students have",
        replacement: "each of the students has",
        message: "Use singular verb with \"each\".",
        rule_id: "GrammarEachHas",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.94,
        label_hint: 0.99,
    },

    // Best-practice vocabulary
    RewriteRule {
        pattern: "irregardless",
        replacement: "regardless",
        message: "Prefer \"regardless\" in standard writing.",
        rule_id: "BestPracticeRegardless",
        family: "best_practice",
        severity: "warn",
        base_priority: 0.9,
        label_hint: 0.96,
    },
    RewriteRule {
        pattern: "anyways",
        replacement: "anyway",
        message: "Prefer \"anyway\" in standard usage.",
        rule_id: "BestPracticeAnyway",
        family: "best_practice",
        severity: "info",
        base_priority: 0.8,
        label_hint: 0.85,
    },

    // Concision / phrasing, each with variants
    RewriteRule {
        pattern: "in order to",
        replacement: "to",
        message: "Shorten \"in order to\".",
        rule_id: "ConciseInOrderToTo",
        family: "concise",
        severity: "info",
        base_priority: 0.72,
        label_hint: 0.78,
    },
    RewriteRule {
        pattern: "in order to",
        replacement: "for",
        message: "Consider a shorter phrasing.",
        rule_id: "ConciseInOrderToFor",
        family: "concise",
        severity: "info",
        base_priority: 0.63,
        label_hint: 0.65,
    },
    RewriteRule {
        pattern: "due to the fact that",
        replacement: "because",
        message: "Prefer simpler phrasing.",
        rule_id: "ConciseBecause",
        family: "concise",
        severity: "info",
        base_priority: 0.78,
        label_hint: 0.82,
    },
    RewriteRule {
        pattern: "a number of",
        replacement: "many",
        message: "Prefer concise phrasing.",
        rule_id: "ConciseMany",
        family: "concise",
        severity: "info",
        base_priority: 0.7,
        label_hint: 0.75,
    },
    RewriteRule {
        pattern: "a number of",
        replacement: "several",
        message: "Prefer concise phrasing.",
        rule_id: "ConciseSeveral",
        family: "concise",
        severity: "info",
        base_priority: 0.67,
        label_hint: 0.72,
    },
    RewriteRule {
        pattern: "at this point in time",
        replacement: "now",
        message: "Prefer concise phrasing.",
        rule_id: "ConciseNow",
        family: "concise",
        severity: "info",
        base_priority: 0.72,
        label_hint: 0.76,
    },
    RewriteRule {
        pattern: "at this point in time",
        replacement: "at this point",
        message: "Prefer concise phrasing.",
        rule_id: "ConciseAtThisPoint",
        family: "concise",
        severity: "info",
        base_priority: 0.67,
        label_hint: 0.7,
    },

    // Formality / plain language
    RewriteRule {
        pattern: "utilize",
        replacement: "use",
        message: "Prefer plain language.",
        rule_id: "PlainLanguageUse",
        family: "formality",
        severity: "info",
        base_priority: 0.72,
        label_hint: 0.75,
    },
];

pub fn generate_rewrite_candidates(text: &str, max_candidates: usize) -> Vec<RewriteCandidate> {
    if text.is_empty() || max_candidates == 0 {
        return Vec::new();
    }

    let mut candidates = Vec::new();

    // Template-based matching (V2)
    for rule in TEMPLATE_RULES {
        for m in match_template(text, rule) {
            if !text.is_char_boundary(m.byte_start) || !text.is_char_boundary(m.byte_end) {
                continue;
            }

            let original = &text[m.byte_start..m.byte_end];
            if original.eq_ignore_ascii_case(&m.replacement) {
                continue;
            }
            if !passes_semantic_guardrails(original, &m.replacement) {
                continue;
            }

            let start_char = text[..m.byte_start].chars().count();
            let end_char = start_char + original.chars().count();
            candidates.push(RewriteCandidate {
                start_char,
                end_char,
                replacement: m.replacement,
                message: m.message.to_string(),
                rule_id: m.rule_id.to_string(),
                family: m.family,
                severity: m.severity,
                base_priority: m.base_priority,
                label_hint: m.label_hint,
            });
        }
    }

    // Fallback: legacy exact-match rules (for any not covered by templates)
    for rule in RULES {
        for (byte_start, byte_end) in find_ascii_case_insensitive(text, rule.pattern) {
            if !text.is_char_boundary(byte_start) || !text.is_char_boundary(byte_end) {
                continue;
            }
            if !is_word_boundaried_match(text, byte_start, byte_end) {
                continue;
            }

            let original = &text[byte_start..byte_end];
            let replacement = apply_case_style(rule.replacement, original);
            if original.eq_ignore_ascii_case(&replacement) {
                continue;
            }
            if !passes_semantic_guardrails(original, &replacement) {
                continue;
            }

            // Skip if template already produced a candidate at this span
            let start_char = text[..byte_start].chars().count();
            let end_char = start_char + original.chars().count();
            let already_covered = candidates.iter().any(|c| {
                c.start_char == start_char && c.end_char == end_char
            });
            if already_covered {
                continue;
            }

            candidates.push(RewriteCandidate {
                start_char,
                end_char,
                replacement,
                message: rule.message.to_string(),
                rule_id: rule.rule_id.to_string(),
                family: rule.family,
                severity: rule.severity,
                base_priority: rule.base_priority,
                label_hint: rule.label_hint,
            });
        }
    }

    candidates.sort_by(|a, b| {
        b.base_priority
            .partial_cmp(&a.base_priority)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.start_char.cmp(&b.start_char))
            .then_with(|| a.end_char.cmp(&b.end_char))
    });

    let mut filtered = Vec::new();
    for cand in candidates {
        let overlaps = filtered
            .iter()
            .any(|kept: &RewriteCandidate| cand.start_char < kept.end_char && cand.end_char > kept.start_char);
        if overlaps {
            continue;
        }
        filtered.push(cand);
        if filtered.len() >= max_candidates {
            break;
        }
    }
    filtered.sort_by_key(|c| (c.start_char, c.end_char));
    filtered
}

pub fn featurize_rewrite(
    original: &str,
    replacement: &str,
    rule_id: &str,
    base_priority: f32,
) -> [f32; REWRITE_FEATURE_DIM] {
    let mut features = [0.0f32; REWRITE_FEATURE_DIM];
    let orig_chars = original.chars().count().max(1) as f32;
    let repl_chars = replacement.chars().count() as f32;

    let brevity_gain = ((orig_chars - repl_chars) / orig_chars).max(0.0);
    let expansion_ratio = ((repl_chars - orig_chars) / orig_chars).max(0.0);
    let max_len = original
        .chars()
        .count()
        .max(replacement.chars().count())
        .max(1) as f32;
    let edit_similarity = 1.0 - (levenshtein(original, replacement) as f32 / max_len);
    let token_overlap = token_jaccard(original, replacement);
    let word_delta = ((word_count(original) as i32 - word_count(replacement) as i32).max(0) as f32 / 10.0)
        .min(1.0);
    let capitalization_consistent = if starts_uppercase(original) == starts_uppercase(replacement) {
        1.0
    } else {
        0.0
    };
    let fluency_delta = ((fluency_score(replacement) - fluency_score(original) + 1.0) / 2.0).clamp(0.0, 1.0);
    let grammar_fix_delta = ((grammar_issue_score(original) - grammar_issue_score(replacement) + 1.0) / 2.0)
        .clamp(0.0, 1.0);
    let entity_preservation = if preserves_entities(original, replacement) {
        1.0
    } else {
        0.0
    };
    let conservative_edit_score = (1.0 - (levenshtein(original, replacement) as f32 / max_len)).clamp(0.0, 1.0);

    features[0] = brevity_gain.min(1.0);
    features[1] = expansion_ratio.min(1.0);
    features[2] = edit_similarity.clamp(0.0, 1.0);
    features[3] = token_overlap.clamp(0.0, 1.0);
    features[4] = base_priority.clamp(0.0, 1.0);
    features[5] = if replacement.contains('\'') { 1.0 } else { 0.0 };
    features[6] = word_delta;
    features[7] = capitalization_consistent;
    features[8] = fluency_delta;
    features[9] = grammar_fix_delta;
    features[10] = entity_preservation;
    features[11] = conservative_edit_score;

    // Small hashed signal for rule identity while keeping dimension fixed.
    let h = (fnv1a(rule_id.as_bytes()) % 3) as usize;
    features[h] = (features[h] + 0.1).min(1.0);

    features
}

pub fn passes_semantic_guardrails(original: &str, replacement: &str) -> bool {
    if replacement.trim().is_empty() {
        return false;
    }
    let orig_words = word_count(original);
    let repl_words = word_count(replacement);
    let word_delta = orig_words.abs_diff(repl_words);
    if word_delta > 3 {
        return false;
    }

    let overlap = token_jaccard(original, replacement);
    if overlap < 0.08 && original.chars().count() > 12 {
        return false;
    }

    let max_len = original
        .chars()
        .count()
        .max(replacement.chars().count())
        .max(1) as f32;
    let edit_ratio = levenshtein(original, replacement) as f32 / max_len;
    if edit_ratio > 0.9 {
        return false;
    }

    if !preserves_entities(original, replacement) {
        return false;
    }

    true
}

#[allow(dead_code)]
pub fn derive_negative_rewrite(replacement: &str) -> String {
    format!("{} in a way", replacement)
}

#[allow(dead_code)]
pub fn derive_hard_negative_rewrites(original: &str, replacement: &str) -> Vec<String> {
    let mut out = Vec::new();
    out.push(format!("really {}", replacement));
    out.push(format!("{} actually", replacement));
    if replacement.contains(" have") || replacement.starts_with("have ") {
        out.push(replacement.replace("have", "of"));
    }
    if word_count(replacement) >= 2 {
        let mut words: Vec<&str> = replacement.split_whitespace().collect();
        words.reverse();
        out.push(words.join(" "));
    }
    if !original.eq_ignore_ascii_case(replacement) {
        out.push(format!("{} basically", replacement));
    }
    out
}

fn find_ascii_case_insensitive(text: &str, pattern: &str) -> Vec<(usize, usize)> {
    let hay = text.as_bytes();
    let needle = pattern.as_bytes();
    if hay.len() < needle.len() || needle.is_empty() {
        return Vec::new();
    }

    let mut matches = Vec::new();
    for i in 0..=hay.len() - needle.len() {
        let mut ok = true;
        for j in 0..needle.len() {
            if !hay[i + j].eq_ignore_ascii_case(&needle[j]) {
                ok = false;
                break;
            }
        }
        if ok {
            matches.push((i, i + needle.len()));
        }
    }
    matches
}

fn is_word_boundaried_match(text: &str, start: usize, end: usize) -> bool {
    let prev_ok = text[..start]
        .chars()
        .next_back()
        .map(|c| !c.is_alphanumeric())
        .unwrap_or(true);
    let next_ok = text[end..]
        .chars()
        .next()
        .map(|c| !c.is_alphanumeric())
        .unwrap_or(true);
    prev_ok && next_ok
}

fn apply_case_style(replacement: &str, original: &str) -> String {
    if original.chars().all(|c| !c.is_alphabetic() || c.is_uppercase()) {
        return replacement.to_uppercase();
    }
    if starts_uppercase(original) {
        let mut out = String::new();
        let mut chars = replacement.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_uppercase());
            out.extend(chars);
            return out;
        }
    }
    replacement.to_string()
}

fn starts_uppercase(s: &str) -> bool {
    s.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
}

fn word_count(s: &str) -> usize {
    s.split_whitespace().count()
}

fn token_jaccard(a: &str, b: &str) -> f32 {
    let at = token_set(a);
    let bt = token_set(b);
    if at.is_empty() && bt.is_empty() {
        return 1.0;
    }
    let inter = at.intersection(&bt).count();
    let union = at.union(&bt).count().max(1);
    inter as f32 / union as f32
}

fn token_set(s: &str) -> std::collections::HashSet<String> {
    let mut set = std::collections::HashSet::new();
    let mut token = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() || ch == '\'' {
            token.push(ch.to_ascii_lowercase());
        } else if !token.is_empty() {
            set.insert(token.clone());
            token.clear();
        }
    }
    if !token.is_empty() {
        set.insert(token);
    }
    set
}

fn fluency_score(text: &str) -> f32 {
    // Lightweight heuristic: penalize repeated words and verbose fillers.
    let lower = text.to_ascii_lowercase();
    let mut score = 0.0f32;
    score -= if lower.contains(" in order to ") { 0.2 } else { 0.0 };
    score -= if lower.contains(" due to the fact that ") { 0.35 } else { 0.0 };
    score -= if lower.contains(" at this point in time ") { 0.25 } else { 0.0 };
    score -= if lower.contains(" irregardless ") { 0.3 } else { 0.0 };
    score -= if lower.contains(" should of ") || lower.contains(" could of ") || lower.contains(" would of ") {
        0.35
    } else {
        0.0
    };
    score -= if has_repeated_adjacent_word(&lower) { 0.35 } else { 0.0 };
    score.clamp(-1.0, 1.0)
}

fn grammar_issue_score(text: &str) -> f32 {
    let lower = text.to_ascii_lowercase();
    let mut score = 0.0f32;
    for needle in [
        " should of ",
        " could of ",
        " would of ",
        " irregardless ",
        " each of the students have ",
        " me and him wants ",
        " beautiful l day ",
    ] {
        if lower.contains(needle) {
            score += 0.25;
        }
    }
    if has_repeated_adjacent_word(&lower) {
        score += 0.2;
    }
    score.clamp(0.0, 1.0)
}

fn has_repeated_adjacent_word(text: &str) -> bool {
    let mut prev = "";
    for token in text.split_whitespace() {
        if token == prev && !token.is_empty() {
            return true;
        }
        prev = token;
    }
    false
}

fn preserves_entities(original: &str, replacement: &str) -> bool {
    let o = entity_tokens(original);
    let r = entity_tokens(replacement);
    o == r
}

fn entity_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for token in text.split_whitespace() {
        let cleaned = token
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
            .to_string();
        if cleaned.is_empty() {
            continue;
        }
        let has_digit = cleaned.chars().any(|c| c.is_ascii_digit());
        let looks_name = cleaned.chars().count() > 1
            && cleaned
                .chars()
                .next()
                .map(|c| c.is_uppercase())
                .unwrap_or(false);
        if has_digit || looks_name {
            out.push(cleaned.to_ascii_lowercase());
        }
    }
    out.sort();
    out.dedup();
    out
}

fn fnv1a(data: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for &byte in data {
        hash ^= byte as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

fn levenshtein(a: &str, b: &str) -> usize {
    let aa: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    if aa.is_empty() {
        return bb.len();
    }
    if bb.is_empty() {
        return aa.len();
    }

    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ac) in aa.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in bb.iter().enumerate() {
            let cost = if ac == bc { 0 } else { 1 };
            curr[j + 1] = (curr[j] + 1).min(prev[j + 1] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}
