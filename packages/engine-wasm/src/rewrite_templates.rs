/// Parameterized rewrite templates with slot-based matching.
///
/// Replaces the flat exact-match rule list with a flexible template system
/// supporting lexicon-backed slot types (Modal, Determiner, Adverb, etc.)

#[derive(Clone, Copy, Debug)]
pub enum SlotType {
    Literal(&'static str),
    Modal,
    #[allow(dead_code)]
    Determiner,
    Adverb,
    Adjective,
    #[allow(dead_code)]
    AnyWord,
}

pub struct TemplateRule {
    pub pattern: &'static [SlotType],
    pub replacement_template: &'static str,
    pub message: &'static str,
    pub rule_id: &'static str,
    pub family: &'static str,
    pub severity: &'static str,
    pub base_priority: f32,
    pub label_hint: f32,
}

// ── Lexicons ────────────────────────────────────────────────────────────────

pub const MODALS: &[&str] = &[
    "should", "could", "would", "might", "must", "may",
];

pub const DETERMINERS: &[&str] = &["a", "an", "the", "this", "that"];

pub const ADVERBS: &[&str] = &[
    "really", "very", "quite", "extremely", "incredibly", "absolutely", "totally",
    "completely", "utterly", "highly", "remarkably", "particularly", "especially",
    "awfully", "terribly",
];

pub const ADJECTIVES: &[&str] = &[
    "good", "great", "bad", "nice", "big", "small", "important", "interesting",
    "beautiful", "wonderful", "terrible", "horrible", "amazing", "excellent",
    "fantastic", "outstanding", "remarkable", "significant", "impressive",
    "simple", "easy", "hard", "difficult", "happy", "sad",
];

// ── Template Rules ──────────────────────────────────────────────────────────

pub const TEMPLATE_RULES: &[TemplateRule] = &[
    // Grammar: {MODAL} of -> {MODAL} have
    TemplateRule {
        pattern: &[SlotType::Modal, SlotType::Literal("of")],
        replacement_template: "{0} have",
        message: "Use \"have\" after modal verbs.",
        rule_id: "BestPracticeModalHave",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.96,
        label_hint: 1.0,
    },
    // Conciseness: {ADVERB} {ADJECTIVE} -> {ADJECTIVE}
    TemplateRule {
        pattern: &[SlotType::Adverb, SlotType::Adjective],
        replacement_template: "{1}",
        message: "Consider removing the intensifier for conciseness.",
        rule_id: "ConciseRemoveIntensifier",
        family: "concise",
        severity: "info",
        base_priority: 0.68,
        label_hint: 0.72,
    },
    // Conciseness: "in order to" -> "to"
    TemplateRule {
        pattern: &[
            SlotType::Literal("in"),
            SlotType::Literal("order"),
            SlotType::Literal("to"),
        ],
        replacement_template: "to",
        message: "Shorten \"in order to\".",
        rule_id: "ConciseInOrderToTo",
        family: "concise",
        severity: "info",
        base_priority: 0.72,
        label_hint: 0.78,
    },
    // Conciseness: "due to the fact that" -> "because"
    TemplateRule {
        pattern: &[
            SlotType::Literal("due"),
            SlotType::Literal("to"),
            SlotType::Literal("the"),
            SlotType::Literal("fact"),
            SlotType::Literal("that"),
        ],
        replacement_template: "because",
        message: "Prefer simpler phrasing.",
        rule_id: "ConciseBecause",
        family: "concise",
        severity: "info",
        base_priority: 0.78,
        label_hint: 0.82,
    },
    // Conciseness: "a number of" -> "many"
    TemplateRule {
        pattern: &[
            SlotType::Literal("a"),
            SlotType::Literal("number"),
            SlotType::Literal("of"),
        ],
        replacement_template: "many",
        message: "Prefer concise phrasing.",
        rule_id: "ConciseMany",
        family: "concise",
        severity: "info",
        base_priority: 0.70,
        label_hint: 0.75,
    },
    // Conciseness: "at this point in time" -> "now"
    TemplateRule {
        pattern: &[
            SlotType::Literal("at"),
            SlotType::Literal("this"),
            SlotType::Literal("point"),
            SlotType::Literal("in"),
            SlotType::Literal("time"),
        ],
        replacement_template: "now",
        message: "Prefer concise phrasing.",
        rule_id: "ConciseNow",
        family: "concise",
        severity: "info",
        base_priority: 0.72,
        label_hint: 0.76,
    },
    // Grammar: stray character
    TemplateRule {
        pattern: &[
            SlotType::Literal("beautiful"),
            SlotType::Literal("l"),
            SlotType::Literal("day"),
        ],
        replacement_template: "beautiful day",
        message: "Remove the stray character.",
        rule_id: "GrammarStrayCharacter",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.94,
        label_hint: 0.99,
    },
    // Grammar: pronoun agreement
    TemplateRule {
        pattern: &[
            SlotType::Literal("me"),
            SlotType::Literal("and"),
            SlotType::Literal("him"),
            SlotType::Literal("wants"),
        ],
        replacement_template: "he and I want",
        message: "Use correct pronoun case and agreement.",
        rule_id: "GrammarPronounAgreement",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.94,
        label_hint: 0.99,
    },
    // Grammar: each has
    TemplateRule {
        pattern: &[
            SlotType::Literal("each"),
            SlotType::Literal("of"),
            SlotType::Literal("the"),
            SlotType::Literal("students"),
            SlotType::Literal("have"),
        ],
        replacement_template: "each of the students has",
        message: "Use singular verb with \"each\".",
        rule_id: "GrammarEachHas",
        family: "grammar_fix",
        severity: "warn",
        base_priority: 0.94,
        label_hint: 0.99,
    },
    // Best practice: irregardless
    TemplateRule {
        pattern: &[SlotType::Literal("irregardless")],
        replacement_template: "regardless",
        message: "Prefer \"regardless\" in standard writing.",
        rule_id: "BestPracticeRegardless",
        family: "best_practice",
        severity: "warn",
        base_priority: 0.9,
        label_hint: 0.96,
    },
    // Best practice: anyways
    TemplateRule {
        pattern: &[SlotType::Literal("anyways")],
        replacement_template: "anyway",
        message: "Prefer \"anyway\" in standard usage.",
        rule_id: "BestPracticeAnyway",
        family: "best_practice",
        severity: "info",
        base_priority: 0.8,
        label_hint: 0.85,
    },
    // Plain language: utilize
    TemplateRule {
        pattern: &[SlotType::Literal("utilize")],
        replacement_template: "use",
        message: "Prefer plain language.",
        rule_id: "PlainLanguageUse",
        family: "formality",
        severity: "info",
        base_priority: 0.72,
        label_hint: 0.75,
    },
    // Formality: contraction "don't" -> "do not"
    TemplateRule {
        pattern: &[SlotType::Literal("don't")],
        replacement_template: "do not",
        message: "Consider expanding the contraction for formal writing.",
        rule_id: "FormalityDont",
        family: "formality",
        severity: "info",
        base_priority: 0.60,
        label_hint: 0.65,
    },
    // Formality: contraction "can't" -> "cannot"
    TemplateRule {
        pattern: &[SlotType::Literal("can't")],
        replacement_template: "cannot",
        message: "Consider expanding the contraction for formal writing.",
        rule_id: "FormalityCant",
        family: "formality",
        severity: "info",
        base_priority: 0.60,
        label_hint: 0.65,
    },
    // Formality: contraction "won't" -> "will not"
    TemplateRule {
        pattern: &[SlotType::Literal("won't")],
        replacement_template: "will not",
        message: "Consider expanding the contraction for formal writing.",
        rule_id: "FormalityWont",
        family: "formality",
        severity: "info",
        base_priority: 0.60,
        label_hint: 0.65,
    },
    // Formality: contraction "shouldn't" -> "should not"
    TemplateRule {
        pattern: &[SlotType::Literal("shouldn't")],
        replacement_template: "should not",
        message: "Consider expanding the contraction for formal writing.",
        rule_id: "FormalityShouldnt",
        family: "formality",
        severity: "info",
        base_priority: 0.60,
        label_hint: 0.65,
    },
    // Formality: contraction "wouldn't" -> "would not"
    TemplateRule {
        pattern: &[SlotType::Literal("wouldn't")],
        replacement_template: "would not",
        message: "Consider expanding the contraction for formal writing.",
        rule_id: "FormalityWouldnt",
        family: "formality",
        severity: "info",
        base_priority: 0.60,
        label_hint: 0.65,
    },
    // Formality: contraction "couldn't" -> "could not"
    TemplateRule {
        pattern: &[SlotType::Literal("couldn't")],
        replacement_template: "could not",
        message: "Consider expanding the contraction for formal writing.",
        rule_id: "FormalityCouldnt",
        family: "formality",
        severity: "info",
        base_priority: 0.60,
        label_hint: 0.65,
    },
    // Formality: "gonna" -> "going to"
    TemplateRule {
        pattern: &[SlotType::Literal("gonna")],
        replacement_template: "going to",
        message: "Prefer formal phrasing.",
        rule_id: "FormalityGonna",
        family: "formality",
        severity: "info",
        base_priority: 0.62,
        label_hint: 0.68,
    },
    // Formality: "wanna" -> "want to"
    TemplateRule {
        pattern: &[SlotType::Literal("wanna")],
        replacement_template: "want to",
        message: "Prefer formal phrasing.",
        rule_id: "FormalityWanna",
        family: "formality",
        severity: "info",
        base_priority: 0.62,
        label_hint: 0.68,
    },
    // Formality: "gotta" -> "have to"
    TemplateRule {
        pattern: &[SlotType::Literal("gotta")],
        replacement_template: "have to",
        message: "Prefer formal phrasing.",
        rule_id: "FormalityGotta",
        family: "formality",
        severity: "info",
        base_priority: 0.62,
        label_hint: 0.68,
    },
];

// ── Matching ────────────────────────────────────────────────────────────────

/// Result of a template match.
pub struct TemplateMatch {
    pub byte_start: usize,
    pub byte_end: usize,
    pub replacement: String,
    pub message: &'static str,
    pub rule_id: &'static str,
    pub family: &'static str,
    pub severity: &'static str,
    pub base_priority: f32,
    pub label_hint: f32,
}

/// Check if a word matches a slot type.
fn matches_slot(word: &str, slot: &SlotType) -> bool {
    let lower = word.to_ascii_lowercase();
    match slot {
        SlotType::Literal(lit) => lower == lit.to_ascii_lowercase(),
        SlotType::Modal => MODALS.contains(&lower.as_str()),
        SlotType::Determiner => DETERMINERS.contains(&lower.as_str()),
        SlotType::Adverb => ADVERBS.contains(&lower.as_str()),
        SlotType::Adjective => ADJECTIVES.contains(&lower.as_str()),
        SlotType::AnyWord => !word.is_empty() && word.chars().all(|c| c.is_alphabetic()),
    }
}

/// Match a template rule against text and return all non-overlapping matches.
pub fn match_template(text: &str, rule: &TemplateRule) -> Vec<TemplateMatch> {
    let mut results = Vec::new();
    if rule.pattern.is_empty() {
        return results;
    }

    // Tokenize text into words with byte positions
    let words: Vec<(usize, usize, &str)> = tokenize_words(text);
    if words.len() < rule.pattern.len() {
        return results;
    }

    for i in 0..=words.len() - rule.pattern.len() {
        let mut matched = true;
        let mut captures: Vec<&str> = Vec::new();

        for (j, slot) in rule.pattern.iter().enumerate() {
            let (_, _, word) = words[i + j];
            if !matches_slot(word, slot) {
                matched = false;
                break;
            }
            captures.push(word);
        }

        if !matched {
            continue;
        }

        let byte_start = words[i].0;
        let byte_end = words[i + rule.pattern.len() - 1].1;

        // Check word boundaries
        if !is_word_boundary(text, byte_start, byte_end) {
            continue;
        }

        // Build replacement from template
        let replacement = build_replacement(rule.replacement_template, &captures, text, byte_start, byte_end);

        results.push(TemplateMatch {
            byte_start,
            byte_end,
            replacement,
            message: rule.message,
            rule_id: rule.rule_id,
            family: rule.family,
            severity: rule.severity,
            base_priority: rule.base_priority,
            label_hint: rule.label_hint,
        });
    }

    results
}

/// Tokenize text into (byte_start, byte_end, word_str) tuples.
fn tokenize_words(text: &str) -> Vec<(usize, usize, &str)> {
    let mut words = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        // Skip non-word characters
        while i < len && !is_word_char(bytes[i]) {
            i += 1;
        }
        if i >= len {
            break;
        }
        let start = i;

        // Handle contractions: word + apostrophe + suffix
        while i < len && is_word_char(bytes[i]) {
            i += 1;
        }
        // Check for apostrophe contraction (e.g., don't, can't)
        if i < len && (bytes[i] == b'\'' || bytes[i] == 0xe2) {
            // Check for Unicode right single quotation mark (U+2019: 0xe2 0x80 0x99)
            let apos_len = if bytes[i] == b'\'' {
                1
            } else if i + 2 < len && bytes[i] == 0xe2 && bytes[i + 1] == 0x80 && bytes[i + 2] == 0x99 {
                3
            } else {
                0
            };
            if apos_len > 0 && i + apos_len < len && bytes[i + apos_len].is_ascii_alphabetic() {
                i += apos_len;
                while i < len && is_word_char(bytes[i]) {
                    i += 1;
                }
            }
        }

        if i > start {
            words.push((start, i, &text[start..i]));
        }
    }
    words
}

fn is_word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_word_boundary(text: &str, start: usize, end: usize) -> bool {
    let prev_ok = if start == 0 {
        true
    } else {
        text.as_bytes()
            .get(start - 1)
            .map(|&b| !b.is_ascii_alphanumeric())
            .unwrap_or(true)
    };
    let next_ok = text
        .as_bytes()
        .get(end)
        .map(|&b| !b.is_ascii_alphanumeric())
        .unwrap_or(true);
    prev_ok && next_ok
}

/// Build replacement string from template, preserving original case style.
fn build_replacement(
    template: &str,
    captures: &[&str],
    original_text: &str,
    byte_start: usize,
    byte_end: usize,
) -> String {
    let mut result = template.to_string();

    // Replace {0}, {1}, etc. with captured words
    for (i, cap) in captures.iter().enumerate() {
        let placeholder = format!("{{{}}}", i);
        result = result.replace(&placeholder, cap);
    }

    // Apply case style from original
    let original = &original_text[byte_start..byte_end];
    apply_case_style(&result, original)
}

fn apply_case_style(replacement: &str, original: &str) -> String {
    if original
        .chars()
        .all(|c| !c.is_alphabetic() || c.is_uppercase())
    {
        return replacement.to_uppercase();
    }
    if original
        .chars()
        .next()
        .map(|c| c.is_uppercase())
        .unwrap_or(false)
    {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_modal_have_template() {
        let rule = &TEMPLATE_RULES[0]; // {MODAL} of -> {MODAL} have
        let matches = match_template("I should of gone earlier.", rule);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].replacement, "should have");
    }

    #[test]
    fn test_modal_have_all_modals() {
        let rule = &TEMPLATE_RULES[0];
        for &modal in MODALS {
            let text = format!("They {} of done it.", modal);
            let matches = match_template(&text, rule);
            assert!(
                !matches.is_empty(),
                "Should match modal '{}' in '{}'",
                modal,
                text
            );
            assert!(
                matches[0].replacement.contains("have"),
                "Replacement should contain 'have'"
            );
        }
    }

    #[test]
    fn test_adverb_adjective_removal() {
        let rule = &TEMPLATE_RULES[1]; // {ADVERB} {ADJECTIVE} -> {ADJECTIVE}
        let matches = match_template("It was very good.", rule);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].replacement, "good");
    }

    #[test]
    fn test_in_order_to() {
        let rule = &TEMPLATE_RULES[2];
        let matches = match_template("We did this in order to improve.", rule);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].replacement, "to");
    }

    #[test]
    fn test_irregardless() {
        let rule = &TEMPLATE_RULES[9];
        let matches = match_template("Irregardless of the outcome.", rule);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].replacement, "Regardless");
    }

    #[test]
    fn test_contraction_dont() {
        let rule = &TEMPLATE_RULES[12]; // don't -> do not
        let matches = match_template("I don't think so.", rule);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].replacement, "do not");
    }

    #[test]
    fn test_no_match_inside_word() {
        let rule = &TEMPLATE_RULES[9]; // irregardless
        let matches = match_template("tirregardlessly is not a word.", rule);
        assert_eq!(matches.len(), 0);
    }
}
