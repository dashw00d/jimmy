//! Tells Jimmy's own voice, picked up again by the microphone, apart from
//! what a person said by comparing words with what was just spoken.
use crate::{normalized, wake::is_filler};
use jimmy_proto::Word;
use std::collections::HashSet;

pub(crate) fn combined_spoken_text(current: &str, recent: &str) -> String {
    match (current.is_empty(), recent.is_empty()) {
        (true, true) => String::new(),
        (false, true) => current.to_owned(),
        (true, false) => recent.to_owned(),
        (false, false) => format!("{recent} {current}"),
    }
}

pub(crate) fn spoken_contains_sequence(spoken_text: &str, seq: &[&str]) -> bool {
    if seq.is_empty() || spoken_text.is_empty() {
        return false;
    }
    let tokens: Vec<String> = spoken_text
        .split(|c: char| !c.is_alphanumeric())
        .map(normalized)
        .filter(|w| !w.is_empty())
        .collect();
    tokens
        .windows(seq.len())
        .any(|win| win.iter().zip(seq).all(|(a, b)| a == b))
}

pub(crate) fn push_number_words(n: u32, out: &mut HashSet<String>) {
    const ONES: &[&str] = &[
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen",
    ];
    const TENS: &[&str] = &[
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if n < 20 {
        out.insert(ONES[n as usize].to_owned());
        if n == 0 {
            out.insert("oh".to_owned());
        }
        return;
    }
    if n < 100 {
        out.insert(TENS[(n / 10) as usize].to_owned());
        if !n.is_multiple_of(10) {
            out.insert(ONES[(n % 10) as usize].to_owned());
        }
        return;
    }
    if n < 1000 {
        out.insert(ONES[(n / 100) as usize].to_owned());
        out.insert("hundred".to_owned());
        let rem = n % 100;
        if rem > 0 {
            push_number_words(rem, out);
        }
        return;
    }
    if n < 10_000 {
        // Support both "two thousand twenty six" and "twenty twenty six" forms.
        out.insert(ONES[(n / 1000) as usize].to_owned());
        out.insert("thousand".to_owned());
        let rem = n % 1000;
        if rem > 0 {
            push_number_words(rem, out);
        }
        let hi = n / 100;
        let lo = n % 100;
        if hi >= 10 {
            push_number_words(hi, out);
            if lo > 0 {
                push_number_words(lo, out);
            }
        }
    }
}

pub(crate) fn expand_spoken_tokens(spoken_text: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for raw in spoken_text.split_whitespace() {
        let glued = normalized(raw);
        if !glued.is_empty() {
            set.insert(glued.clone());
        }
        if raw.contains('#') {
            set.insert("number".to_owned());
        }
        if raw.contains('.') && raw.chars().any(|c| c.is_ascii_digit()) {
            set.insert("point".to_owned());
        }
        if raw.contains('%') {
            set.insert("percent".to_owned());
        }
        // Split hyphenated/dotted/slashed tokens ("real-time" -> "real", "time";
        // "v0.2.1" -> "v", "0", "2", "1") and expand embedded numbers to words.
        for sub in raw.split(|c: char| !c.is_alphanumeric()) {
            let s = normalized(sub);
            if s.is_empty() {
                continue;
            }
            set.insert(s.clone());
            // Split alpha/digit runs like "v0" or "3d" into "v" + "0" / "3" + "d".
            let mut cur = String::new();
            let mut cur_digit = None;
            for ch in s.chars() {
                let d = ch.is_ascii_digit();
                if cur_digit.is_some_and(|prev| prev != d) && !cur.is_empty() {
                    if let Ok(num) = cur.parse::<u32>() {
                        push_number_words(num, &mut set);
                    }
                    set.insert(std::mem::take(&mut cur));
                }
                cur.push(ch);
                cur_digit = Some(d);
            }
            if !cur.is_empty() {
                if let Ok(num) = cur.parse::<u32>() {
                    push_number_words(num, &mut set);
                }
                set.insert(cur);
            }
        }
        // Expand common contractions so TTS "it's" matches STT "it is" / "its".
        match glued.as_str() {
            "its" => {
                set.insert("it".into());
                set.insert("is".into());
            }
            "dont" => {
                set.insert("do".into());
                set.insert("not".into());
            }
            "doesnt" => {
                set.insert("does".into());
                set.insert("not".into());
            }
            "didnt" => {
                set.insert("did".into());
                set.insert("not".into());
            }
            "cant" => {
                set.insert("can".into());
                set.insert("not".into());
            }
            "wont" => {
                set.insert("will".into());
                set.insert("not".into());
            }
            "youre" => {
                set.insert("you".into());
                set.insert("are".into());
            }
            "thats" => {
                set.insert("that".into());
                set.insert("is".into());
            }
            "whats" => {
                set.insert("what".into());
                set.insert("is".into());
            }
            "ill" => {
                set.insert("i".into());
                set.insert("will".into());
            }
            "ive" => {
                set.insert("i".into());
                set.insert("have".into());
            }
            "im" => {
                set.insert("i".into());
                set.insert("am".into());
            }
            _ => {}
        }
    }
    set
}

pub(crate) fn within_one_edit(a: &str, b: &str) -> bool {
    if !a.is_ascii() || !b.is_ascii() {
        return false;
    }
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len().abs_diff(bb.len()) > 1 {
        return false;
    }
    let (mut i, mut j, mut edits) = (0, 0, 0);
    while i < ab.len() && j < bb.len() {
        if ab[i] == bb[j] {
            i += 1;
            j += 1;
        } else {
            edits += 1;
            if edits > 1 {
                return false;
            }
            if ab.len() > bb.len() {
                i += 1;
            } else if bb.len() > ab.len() {
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
    }
    true
}

pub(crate) fn word_matches_spoken(word: &str, spoken_set: &HashSet<String>) -> bool {
    if spoken_set.contains(word) {
        return true;
    }
    // Symmetric contraction matching: heard "it's" matches spoken "it", etc.
    let contracted_root = match word {
        "its" => Some("it"),
        "thats" => Some("that"),
        "whats" => Some("what"),
        "dont" => Some("do"),
        "doesnt" => Some("does"),
        "didnt" => Some("did"),
        "cant" => Some("can"),
        "wont" => Some("will"),
        "youre" => Some("you"),
        "ill" | "ive" | "im" => Some("i"),
        _ => None,
    };
    if contracted_root.is_some_and(|root| spoken_set.contains(root)) {
        return true;
    }
    // Expand digits in heard word too (e.g. STT emitted "80" vs spoken "eighty").
    if let Ok(num) = word.parse::<u32>() {
        let mut expanded = HashSet::new();
        push_number_words(num, &mut expanded);
        if expanded.iter().any(|w| spoken_set.contains(w)) {
            return true;
        }
    }
    let w_chars = word.chars().count();
    if w_chars >= 3 {
        for s in spoken_set {
            let s_chars = s.chars().count();
            if s_chars >= 4
                && (within_one_edit(word, s)
                    || (w_chars >= 4
                        && (w_chars >= 5 || s_chars >= 5)
                        && word.chars().take(4).eq(s.chars().take(4))))
            {
                return true;
            }
        }
    }
    false
}

pub(crate) fn is_echo_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "it"
            | "its"
            | "this"
            | "that"
            | "to"
            | "of"
            | "in"
            | "on"
            | "at"
            | "for"
            | "and"
            | "or"
            | "uh"
            | "um"
            | "oh"
    )
}

pub(crate) fn echo_overlap_percent(heard: &[String], spoken_text: &str) -> usize {
    if heard.is_empty() || spoken_text.is_empty() {
        return 0;
    }
    let spoken_set = expand_spoken_tokens(spoken_text);
    if spoken_set.is_empty() {
        return 0;
    }
    let overlap = heard
        .iter()
        .filter(|w| word_matches_spoken(w, &spoken_set))
        .count();
    (overlap * 100) / heard.len()
}

/// The end of `text`, `count` words long.
fn last_words(text: &str, count: usize) -> &str {
    let starts = text
        .split_whitespace()
        .map(|word| word.as_ptr() as usize - text.as_ptr() as usize);
    let starts: Vec<usize> = starts.collect();
    let first = starts.len().saturating_sub(count);
    starts.get(first).map_or("", |&start| &text[start..])
}

/// Whether words that began after a reply ended are the last of it, still
/// coming out of a slow speaker. Those are its last two seconds or so. An
/// answer may well repeat something Jimmy said before that.
pub(crate) fn is_late_echo(heard: &[String], spoken_text: &str) -> bool {
    match heard.len() {
        0..=4 => {
            let end = last_words(spoken_text, 7);
            let spoken = expand_spoken_tokens(end);
            let mut content = heard.iter().filter(|word| !is_echo_stopword(word)).peekable();
            // Only "it" in common, as in "push it", proves nothing.
            is_echo_of_spoken(heard, end)
                && (content.peek().is_none() || content.any(|word| word_matches_spoken(word, &spoken)))
        }
        count @ 5..=16 => echo_overlap_percent(heard, last_words(spoken_text, count * 2)) >= 60,
        _ => false,
    }
}

pub(crate) fn is_echo_of_spoken(heard: &[String], spoken_text: &str) -> bool {
    if heard.is_empty() || spoken_text.is_empty() {
        return false;
    }
    let spoken_set = expand_spoken_tokens(spoken_text);
    if spoken_set.is_empty() {
        return false;
    }
    let overlap = heard
        .iter()
        .filter(|w| word_matches_spoken(w, &spoken_set))
        .count();
    if overlap * 100 >= heard.len() * 35 || (heard.len() <= 4 && overlap >= 2) {
        return true;
    }
    // Also check content words (ignoring filler/function stopwords like "this is")
    // so short garbled speaker bleeds like "this is one thing" vs "phases one through"
    // are caught without false-rejecting real multi-word user interruptions.
    let content: Vec<&String> = heard.iter().filter(|w| !is_echo_stopword(w)).collect();
    if content.len() >= 2 && content.len() <= 5 {
        let content_matches = content
            .iter()
            .filter(|w| word_matches_spoken(w, &spoken_set))
            .count();
        if content_matches * 100 >= content.len() * 50 {
            return true;
        }
    }
    false
}

/// Strips a leading Bluetooth post-TTS echo prefix (3..=10 words at the very
/// start of a follow-up utterance that align in order with the trailing words
/// of Jimmy's just-finished reply, e.g. `"and proposed how to represent it. Yeah..."`)
/// while preserving 100% of the user's real follow-up words immediately after.
pub(crate) fn strip_leading_echo_prefix(words: &mut Vec<Word>, recent_spoken_text: &str) {
    if words.len() < 5 || recent_spoken_text.is_empty() {
        return;
    }
    let spoken_tail: Vec<String> = recent_spoken_text
        .split(|c: char| !c.is_alphanumeric())
        .map(normalized)
        .filter(|w| !w.is_empty())
        .collect();
    if spoken_tail.len() < 3 {
        return;
    }
    // Focus on the final 14 ordered words of Jimmy's just-finished reply.
    let tail_start = spoken_tail.len().saturating_sub(14);
    let tail = &spoken_tail[tail_start..];
    let tail_set: HashSet<String> = tail.iter().cloned().collect();
    let max_prefix = words.len().saturating_sub(2).min(10);

    // Walk forward word-by-word from the start of the utterance, advancing a
    // monotonic cursor along `tail`. Stops immediately when user speech begins
    // (never eating across non-echo words like "Yeah,").
    let mut best_cut = 0usize;
    let mut matched = 0usize;
    let mut misses = 0usize;
    let mut tail_cursor = 0usize;
    for (idx, word) in words.iter().take(max_prefix).enumerate() {
        let w = normalized(&word.text);
        if w.is_empty() {
            continue;
        }
        // Search forward from `tail_cursor` (up to 4 tokens ahead) for an ordered match.
        let search_end = if matched == 0 {
            tail.len()
        } else {
            (tail_cursor + 4).min(tail.len())
        };
        let found = (tail_cursor..search_end).find(|&ti| {
            let s = &tail[ti];
            w == *s
                || (w.chars().count() >= 4
                    && s.chars().count() >= 4
                    && (within_one_edit(&w, s)
                        || ((w.chars().count() >= 5 || s.chars().count() >= 5)
                            && w.chars().take(4).eq(s.chars().take(4)))))
        });
        if let Some(ti) = found {
            matched += 1;
            tail_cursor = ti + 1;
            if matched >= 3 && (matched * 100) >= (idx + 1) * 75 {
                best_cut = idx + 1;
            }
            if tail_cursor >= tail.len() {
                break;
            }
        } else if matched == 0 && idx == 0 && is_filler(&w) {
            // Allow a single leading filler before the echo tail begins.
            misses += 1;
        } else if matched > 0 && misses == 0 && word_matches_spoken(&w, &tail_set) {
            misses += 1;
        } else {
            // Reached genuine new user speech — stop immediately!
            break;
        }
    }
    if best_cut >= 3 {
        words.drain(..best_cut);
    }
}
