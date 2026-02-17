/// Fixed 64-dimensional feature vector for ML scoring of lints.
///
/// Layout (v2):
///   [0..32]  — FNV hash-trick of rule_id into 32 buckets
///   [32]     — span_ratio (target_len / text_len)
///   [33]     — position (start_pos / text_len)
///   [34]     — absolute span length (normalized by 100)
///   [35]     — n_suggestions / 10
///   [36]     — min suggestion length delta / 20
///   [37]     — left_3gram_hash (hashed into [0,1])
///   [38]     — right_3gram_hash (hashed into [0,1])
///   [39]     — sent_begin (1.0 if span starts at sentence boundary)
///   [40]     — sent_middle
///   [41]     — sent_end (1.0 if span at end of sentence)
///   [42]     — error_density (total errors / text_len proxy, capped)
///   [43]     — paragraph_len_norm (text_len / 500, capped)
///   [44..52] — flagged-text bigram hash (8 buckets)
///   [52]     — POS proxy: ends with -ly
///   [53]     — POS proxy: ends with -ing
///   [54]     — POS proxy: ends with -ed
///   [55]     — POS proxy: ends with -tion
///   [56]     — POS proxy: ends with -ment
///   [57]     — POS proxy: plural-s (ends with s but not ss)
///   [58]     — common-word membership flag (top-200 English words)
///   [59]     — preceded_by_comma
///   [60]     — preceded_by_period
///   [61]     — preceded_by_open_paren
///   [62]     — suggestion_substring_flag
///   [63]     — edit_distance_ratio

pub const FEATURE_DIM: usize = 64;
const HASH_BUCKETS: usize = 32;

/// Extract a 64-dim feature vector from a lint's metadata.
pub fn featurize(
    rule_id: &str,
    span_start: usize,
    span_end: usize,
    text_len: usize,
    flagged_text: &str,
    n_suggestions: usize,
    min_suggestion_len_delta: usize,
    severity: u8,
    full_text: &str,
    primary_suggestion: Option<&str>,
) -> [f32; FEATURE_DIM] {
    let mut features = [0.0f32; FEATURE_DIM];
    let text_len_f = (text_len as f32).max(1.0);
    let span_len = span_end.saturating_sub(span_start);

    // [0..32] Hash-trick: FNV-1a hash of rule_id distributed into 32 buckets.
    let hash = fnv1a(rule_id.as_bytes());
    let bucket = (hash % HASH_BUCKETS as u32) as usize;
    features[bucket] = 1.0;

    // [32] span_ratio
    features[32] = span_len as f32 / text_len_f;
    // [33] position
    features[33] = span_start as f32 / text_len_f;
    // [34] abs_span_len
    features[34] = (span_len as f32 / 100.0).min(1.0);
    // [35] n_suggestions
    features[35] = (n_suggestions as f32 / 10.0).min(1.0);
    // [36] min_suggestion_len_delta
    features[36] = (min_suggestion_len_delta as f32 / 20.0).min(1.0);

    // [37..38] context n-gram hashes
    let (left_ctx, right_ctx) = context_ngrams(full_text, span_start, span_end);
    features[37] = (fnv1a(left_ctx.as_bytes()) % 100) as f32 / 100.0;
    features[38] = (fnv1a(right_ctx.as_bytes()) % 100) as f32 / 100.0;

    // [39..41] sentence position
    let (sent_begin, sent_middle, sent_end) = sentence_position(full_text, span_start, span_end);
    features[39] = sent_begin;
    features[40] = sent_middle;
    features[41] = sent_end;

    // [42] error_density (proxy: severity / text_len_f * 100)
    features[42] = ((severity as f32) / text_len_f * 100.0).min(1.0);
    // [43] paragraph_len_norm
    features[43] = (text_len_f / 500.0).min(1.0);

    // [44..52] bigram hash features over flagged text
    bigram_hash_features(flagged_text, &mut features[44..52]);

    // [52..58] POS proxy flags
    let pos = pos_proxy_flags(flagged_text);
    features[52] = pos[0]; // -ly
    features[53] = pos[1]; // -ing
    features[54] = pos[2]; // -ed
    features[55] = pos[3]; // -tion
    features[56] = pos[4]; // -ment
    features[57] = pos[5]; // plural-s

    // [58] common-word membership
    features[58] = if is_common_word(flagged_text) {
        1.0
    } else {
        0.0
    };

    // [59..62] punctuation context
    let before_char = if span_start > 0 {
        full_text
            .chars()
            .nth(span_start.saturating_sub(1))
            .unwrap_or(' ')
    } else {
        ' '
    };
    features[59] = if before_char == ',' { 1.0 } else { 0.0 };
    features[60] = if before_char == '.' { 1.0 } else { 0.0 };
    features[61] = if before_char == '(' { 1.0 } else { 0.0 };

    // [62..64] suggestion quality
    if let Some(sug) = primary_suggestion {
        let flagged_lower = flagged_text.to_ascii_lowercase();
        let sug_lower = sug.to_ascii_lowercase();
        features[62] = if flagged_lower.contains(&sug_lower) || sug_lower.contains(&flagged_lower)
        {
            1.0
        } else {
            0.0
        };
        let max_len = flagged_text
            .chars()
            .count()
            .max(sug.chars().count())
            .max(1) as f32;
        let edit_dist = simple_edit_distance(flagged_text, sug);
        features[63] = (1.0 - edit_dist as f32 / max_len).clamp(0.0, 1.0);
    }

    features
}

/// FNV-1a hash (32-bit)
pub fn fnv1a(data: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for &byte in data {
        hash ^= byte as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

/// Extract left and right 3-gram context around the span.
fn context_ngrams(text: &str, span_start: usize, span_end: usize) -> (String, String) {
    let chars: Vec<char> = text.chars().collect();
    let left_start = span_start.saturating_sub(3);
    let left: String = chars
        .get(left_start..span_start)
        .map(|s| s.iter().collect())
        .unwrap_or_default();
    let right_end = (span_end + 3).min(chars.len());
    let right: String = chars
        .get(span_end..right_end)
        .map(|s| s.iter().collect())
        .unwrap_or_default();
    (left, right)
}

/// Determine sentence position: beginning, middle, or end.
fn sentence_position(text: &str, span_start: usize, span_end: usize) -> (f32, f32, f32) {
    let chars: Vec<char> = text.chars().collect();

    // Find sentence start (look backward for .!? or start of text)
    let mut sent_start = span_start;
    while sent_start > 0 {
        let c = chars.get(sent_start - 1).copied().unwrap_or(' ');
        if c == '.' || c == '!' || c == '?' {
            break;
        }
        sent_start -= 1;
    }

    // Find sentence end (look forward for .!? or end of text)
    let mut sent_end = span_end;
    while sent_end < chars.len() {
        let c = chars.get(sent_end).copied().unwrap_or(' ');
        if c == '.' || c == '!' || c == '?' {
            break;
        }
        sent_end += 1;
    }

    let sent_len = sent_end.saturating_sub(sent_start).max(1) as f32;
    let rel_start = (span_start.saturating_sub(sent_start)) as f32 / sent_len;

    if rel_start < 0.2 {
        (1.0, 0.0, 0.0) // beginning
    } else if rel_start > 0.7 {
        (0.0, 0.0, 1.0) // end
    } else {
        (0.0, 1.0, 0.0) // middle
    }
}

/// Hash character bigrams of text into fixed-size bucket features.
fn bigram_hash_features(text: &str, out: &mut [f32]) {
    let lower = text.to_ascii_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    if chars.len() < 2 {
        return;
    }
    let n = out.len();
    for pair in chars.windows(2) {
        let key = format!("{}{}", pair[0], pair[1]);
        let bucket = (fnv1a(key.as_bytes()) % n as u32) as usize;
        out[bucket] = 1.0;
    }
}

/// POS proxy flags based on word suffixes.
/// Returns [ly, ing, ed, tion, ment, plural_s]
fn pos_proxy_flags(text: &str) -> [f32; 6] {
    let lower = text.to_ascii_lowercase();
    let word = lower.trim();
    [
        if word.ends_with("ly") { 1.0 } else { 0.0 },
        if word.ends_with("ing") { 1.0 } else { 0.0 },
        if word.ends_with("ed") { 1.0 } else { 0.0 },
        if word.ends_with("tion") { 1.0 } else { 0.0 },
        if word.ends_with("ment") { 1.0 } else { 0.0 },
        if word.ends_with('s') && !word.ends_with("ss") {
            1.0
        } else {
            0.0
        },
    ]
}

/// Check if a word is in the top-200 English words.
fn is_common_word(text: &str) -> bool {
    let word = text.trim().to_ascii_lowercase();
    COMMON_WORDS.contains(&word.as_str())
}

/// Simple edit distance (Levenshtein) for feature computation.
fn simple_edit_distance(a: &str, b: &str) -> usize {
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
            let cost = if ac.to_ascii_lowercase() == bc.to_ascii_lowercase() {
                0
            } else {
                1
            };
            curr[j + 1] = (curr[j] + 1).min(prev[j + 1] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

const COMMON_WORDS: &[&str] = &[
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on",
    "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we",
    "say", "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when", "make",
    "can", "like", "time", "no", "just", "him", "know", "take", "people", "into", "year", "your",
    "good", "some", "could", "them", "see", "other", "than", "then", "now", "look", "only",
    "come", "its", "over", "think", "also", "back", "after", "use", "two", "how", "our", "work",
    "first", "well", "way", "even", "new", "want", "because", "any", "these", "give", "day",
    "most", "us", "is", "are", "was", "were", "been", "being", "has", "had", "did", "does",
    "doing", "am", "may", "might", "shall", "should", "must", "need", "dare", "ought", "used",
    "very", "really", "quite", "much", "more", "too", "still", "already", "just", "never",
    "always", "sometimes", "often", "here", "where", "when", "why", "how", "each", "every",
    "both", "few", "many", "such", "own", "same", "those", "another", "each", "between",
    "through", "before", "after", "during", "without", "again", "once", "under", "while",
    "last", "long", "great", "little", "right", "old", "big", "high", "small", "large",
    "next", "early", "young", "important", "public", "bad", "same", "able", "let", "put",
    "say", "help", "tell", "ask", "seem", "feel", "try", "leave", "call", "keep", "begin",
    "show", "hear", "play", "run", "move", "live", "believe", "hold", "bring", "happen",
    "write", "provide", "sit", "stand", "lose", "pay", "meet", "include", "continue", "set",
    "learn", "change", "lead", "understand", "watch", "follow", "stop", "create", "speak",
    "read", "allow", "add", "spend", "grow",
];
