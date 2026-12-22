//! Finds the words that are meant for Jimmy: the wake phrase, its name, and
//! requests to stop talking.
use crate::{
    echo::{
        expand_spoken_tokens, is_echo_of_spoken, spoken_contains_sequence, within_one_edit,
        word_matches_spoken,
    },
    normalized,
};
use jimmy_proto::Word;
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WakeMatch {
    pub index: usize,
    pub count: usize,
    pub end: f32,
    pub confidence: f32,
}

/// Finds the first occurrence of the wake phrase. Speech just before it, such
/// as "um" or an unanswered sentence, must not hide it.
pub(crate) fn find_wake(phrase: &str, words: &[Word]) -> Option<WakeMatch> {
    let wanted: Vec<_> = phrase
        .split_whitespace()
        .map(normalized)
        .filter(|word| !word.is_empty())
        .collect();
    if wanted.is_empty() {
        return None;
    }
    let multi = wanted.len() >= 2;
    let window_match = words
        .windows(wanted.len())
        .enumerate()
        .find_map(|(index, heard)| {
            let mut probability = 1.0f32;
            for (pos, (target, word)) in wanted.iter().zip(heard).enumerate() {
                let spoken = normalized(&word.text);
                let alias = if multi && pos == 0 && target == "hey" {
                    matches!(
                        spoken.as_str(),
                        "hey" | "hay" | "hi" | "eh" | "ok" | "okay" | "yo"
                    )
                } else if multi && target == "jimmy" {
                    matches!(
                        spoken.as_str(),
                        "jimmy" | "jimmie" | "jimmi" | "jim" | "gimme" | "gimmy" | "jamie"
                    )
                } else {
                    matches!(
                        (target.as_str(), spoken.as_str()),
                        ("hey", "hay") | ("jimmy", "jimmie" | "jimmi" | "jimi")
                    )
                };
                if target != &spoken && !alias {
                    return None;
                }
                probability = probability.min(word.probability);
            }
            Some(WakeMatch {
                index,
                count: wanted.len(),
                end: heard.last()?.end.max(0.0),
                confidence: probability,
            })
        });
    if window_match.is_some() {
        return window_match;
    }
    if multi {
        // Handle fused single-token STT outputs like "heyjimmy" / "heyanna".
        let fused = wanted.concat();
        return words.iter().enumerate().find_map(|(index, word)| {
            let spoken = normalized(&word.text);
            let fused_match = spoken == fused
                || (wanted[0] == "hey"
                    && wanted.len() == 2
                    && wanted[1] == "jimmy"
                    && matches!(spoken.as_str(), "heyjimmy" | "heyjimmie" | "hijimmy"));
            fused_match.then(|| WakeMatch {
                index,
                count: 1,
                end: word.end.max(0.0),
                confidence: word.probability,
            })
        });
    }
    None
}

/// Matches `<assistant_name> repeat` (e.g. `"Jimmy repeat"`, `"Anna repeat"`)
/// directly against the trailing assistant name extracted from `wake_phrase`,
/// so users can trigger an instant local repeat without needing `"Hey"` while
/// keeping bare assistant names from false-waking during normal conversation.
pub(crate) fn find_name_repeat_wake(phrase: &str, words: &[Word]) -> Option<(String, WakeMatch)> {
    let wake_words: Vec<_> = phrase
        .split_whitespace()
        .map(normalized)
        .filter(|w| !w.is_empty())
        .collect();
    if wake_words.len() < 2 {
        return None;
    }
    let name = wake_words.last()?.as_str();
    words.windows(2).enumerate().find_map(|(index, pair)| {
        let first = normalized(&pair[0].text);
        let second = normalized(&pair[1].text);
        let name_matches = first == name || (name == "jimmy" && first == "jimmie");
        if !name_matches || second != "repeat" {
            return None;
        }
        Some((
            name.to_owned(),
            WakeMatch {
                index,
                count: 1,
                end: pair[0].end.max(0.0),
                confidence: pair[0].probability.min(pair[1].probability),
            },
        ))
    })
}

/// Returns `true` when `words` is a crisp standalone repeat shortcut (such as
/// `"repeat"`, `"repeat that"`, `"anna repeat"`, `"jimmy repeat that"`), so it
/// finalizes quickly after a brief pause instead of waiting out a long endpoint.
pub(crate) fn is_quick_repeat_command(words: &[Word], wake_phrase: &str) -> bool {
    let mut norm: Vec<String> = words
        .iter()
        .map(|w| normalized(&w.text))
        .filter(|w| !w.is_empty())
        .collect();
    let wake_name = wake_phrase
        .split_whitespace()
        .map(normalized)
        .rfind(|w| !w.is_empty());
    if let (Some(first), Some(name)) = (norm.first(), wake_name.as_deref())
        && (first == name || (name == "jimmy" && first == "jimmie"))
        && norm.len() > 1
    {
        norm.remove(0);
    }
    matches!(
        norm.iter().map(String::as_str).collect::<Vec<_>>().as_slice(),
        ["repeat"] | ["repeat", "that"]
    )
}

/// The tokens of a request to stop talking that begins with `w`, if it is one.
fn stop_tokens<'a>(w: &'a str, next: Option<&'a str>, name: Option<&str>) -> Option<Vec<&'a str>> {
    if let Some(next) = next
        && (matches!(
            (w, next),
            ("hold", "on" | "up")
                | ("hang", "on")
                | ("wait", "a" | "one" | "up" | "stop" | "hold" | "minute")
                | ("shut", "up")
                | ("be", "quiet")
                | ("excuse", "me")
                | ("never", "mind")
        ) || name.is_some_and(|name| is_name(w, name))
            && matches!(
                next,
                "stop"
                    | "pause"
                    | "wait"
                    | "hold"
                    | "hang"
                    | "quiet"
                    | "shut"
                    | "cancel"
                    | "repeat"
            ))
    {
        return Some(vec![w, next]);
    }
    matches!(w, "stop" | "pause" | "cancel" | "wait").then(|| vec![w])
}

pub(crate) fn explicit_non_echo_wake(words: &[Word], wake_phrase: &str, spoken_text: &str) -> bool {
    let wanted: Vec<String> = wake_phrase
        .split_whitespace()
        .map(normalized)
        .filter(|w| !w.is_empty())
        .collect();
    if wanted.is_empty() {
        return false;
    }
    let refs: Vec<&str> = wanted.iter().map(String::as_str).collect();
    if spoken_contains_sequence(spoken_text, &refs) {
        return false;
    }
    // Require exact wake words (not loose aliases) when overriding an echo match.
    let norm: Vec<String> = words
        .iter()
        .map(|w| normalized(&w.text))
        .filter(|w| !w.is_empty())
        .collect();
    norm.windows(wanted.len()).any(|win| win == wanted.as_slice())
}

/// Strips a configured trailing stop phrase (e.g. `"over"`, `"send it"`) from `words`
/// when at least one real command word precedes it. Returns `true` if a stop phrase
/// was matched and removed.
pub(crate) fn strip_trailing_stop_word(words: &mut Vec<Word>, stop_words: &[String]) -> bool {
    for phrase in stop_words {
        let wanted: Vec<_> = phrase
            .split_whitespace()
            .map(normalized)
            .filter(|w| !w.is_empty())
            .collect();
        if wanted.is_empty() || words.len() <= wanted.len() {
            continue;
        }
        let start = words.len() - wanted.len();
        if words[start..]
            .iter()
            .zip(&wanted)
            .all(|(word, target)| normalized(&word.text) == *target)
        {
            words.truncate(start);
            return true;
        }
    }
    false
}

pub(crate) fn is_filler(word: &str) -> bool {
    matches!(
        word,
        "um" | "umm" | "uh" | "uhh" | "hmm" | "hm" | "er" | "ah" | "mm" | "mhm" | "oh"
    )
}

/// The assistant's own name: the last word of the wake phrase.
pub(crate) fn wake_name(wake_phrase: &str) -> Option<String> {
    wake_phrase
        .split_whitespace()
        .map(normalized)
        .rfind(|word| !word.is_empty())
}

/// Whether a recognized word is the name. The recognizer spells it in a few
/// ways. Real words that merely sound close ("gimme") do not count here: the
/// name alone is a weaker signal than the full wake phrase.
pub(crate) fn is_name(word: &str, name: &str) -> bool {
    word == name || (name == "jimmy" && matches!(word, "jimmie" | "jimmi" | "jimi"))
}

/// What a person said to get Jimmy's attention.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Call {
    /// The wake phrase, or the name followed by "repeat".
    Wake(String, WakeMatch),
    /// The name by itself.
    Name(String, WakeMatch),
    /// "Stop", "hold on" and the like.
    Stop {
        /// Where it starts, if other sound came first.
        from: Option<f32>,
        said: String,
        /// Where the last word ends if nothing else was said, like "hold on a
        /// second". People on television go on: "hold on, like I feel...".
        alone_until: Option<f32>,
    },
}

/// Silence between two words that makes the second one a fresh start.
const FRESH_START: f32 = 0.6;
/// Below this the recognizer is guessing.
const MIN_CONFIDENCE: f32 = 0.45;

/// What `find_call` may accept.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Listening<'a> {
    pub wake_phrase: &'a str,
    /// What Jimmy is saying now, or said a moment ago.
    pub spoken: &'a str,
    /// Jimmy is talking: its name or a request to stop is enough to
    /// interrupt.
    pub talking: bool,
    /// The microphone may be hearing Jimmy, so a wake phrase among its own
    /// words does not count.
    pub echoes: bool,
    /// The name alone is enough because Jimmy just spoke up unprompted.
    pub name_wakes: bool,
}

/// Finds a call for Jimmy in `words`.
pub(crate) fn find_call(words: &[Word], listening: Listening) -> Option<Call> {
    let Listening {
        wake_phrase,
        spoken,
        talking,
        echoes,
        name_wakes,
    } = listening;
    let heard: Vec<String> = words.iter().map(|word| normalized(&word.text)).collect();
    let present: Vec<String> = heard.iter().filter(|w| !w.is_empty()).cloned().collect();
    let echoed = echoes
        && !spoken.is_empty()
        && is_echo_of_spoken(&present, spoken)
        && !explicit_non_echo_wake(words, wake_phrase, spoken);
    if !echoed {
        if let Some(matched) = find_wake(wake_phrase, words) {
            return Some(Call::Wake(wake_phrase.to_owned(), matched));
        }
        if let Some((name, matched)) = find_name_repeat_wake(wake_phrase, words) {
            return Some(Call::Wake(name, matched));
        }
    }
    if !talking && !name_wakes {
        return None;
    }
    let name = wake_name(wake_phrase);
    let spoken_tokens = expand_spoken_tokens(spoken);
    for (index, word) in heard.iter().enumerate() {
        let sure = words[index].probability == 0.0 || words[index].probability >= MIN_CONFIDENCE;
        if !sure {
            continue;
        }
        // A garbled echo can come first, so keep looking after a pause.
        let fresh = starts_afresh(words, &heard, index, &spoken_tokens);
        let led_in = || {
            // "Okay Jimmy", "no, no, Jimmy"
            let lead = heard[..index].iter().rev().take(3);
            let lead = lead.take_while(|word| word.is_empty() || is_lead_in(word)).count();
            (1..=lead).any(|back| starts_afresh(words, &heard, index - back, &spoken_tokens))
        };
        if fresh && talking && stops(&heard[index..], name.as_deref(), spoken, &spoken_tokens) {
            let start = words[index].start;
            return Some(Call::Stop {
                from: (start > 0.3).then_some(start),
                said: words[index..].iter().map(|word| word.text.trim()).collect::<Vec<_>>().join(" "),
                alone_until: says_only_stop(&heard[index..], name.as_deref())
                    .then(|| words[words.len() - 1].end),
            });
        }
        if let Some(name) = name.as_deref()
            && is_name(word, name)
            && (fresh || led_in() || talking && follows_echo(words, &heard, index, &spoken_tokens))
            && !echoes_name(&heard[index + 1..], name, &spoken_tokens)
        {
            return Some(Call::Name(
                name.to_owned(),
                WakeMatch {
                    index,
                    count: 1,
                    end: words[index].end.max(0.0),
                    confidence: words[index].probability,
                },
            ));
        }
    }
    None
}

/// Whether the word at `index` begins what a person said. Only fillers and
/// Jimmy's own words may come before it, unless there was a clear pause.
fn says_only_stop(heard: &[String], name: Option<&str>) -> bool {
    let next = heard.get(1).map(String::as_str);
    let count = heard.first().and_then(|first| stop_tokens(first, next, name)).map_or(0, |w| w.len());
    heard[count..].iter().all(|word| {
        word.is_empty()
            || is_filler(word)
            || name.is_some_and(|name| is_name(word, name))
            || matches!(
                word.as_str(),
                "stop" | "wait" | "pause" | "cancel" | "hold" | "on" | "up" | "a" | "one" | "for"
                    | "second" | "sec" | "minute" | "moment" | "bit" | "talking" | "speaking"
                    | "it" | "that" | "there" | "now" | "please" | "okay" | "ok" | "thanks" | "just"
            )
    })
}

/// Where the words without a pause between them begin that lead up to `index`.
fn burst_start(words: &[Word], index: usize) -> usize {
    (1..index)
        .rev()
        .find(|&i| words[i].start - words[i - 1].end >= FRESH_START)
        .unwrap_or(0)
}

/// Whether the words before `index` are mostly Jimmy's own. The recognizer
/// garbles some of an echo, so not all of them need to match.
fn follows_echo(
    words: &[Word],
    heard: &[String],
    index: usize,
    spoken_tokens: &HashSet<String>,
) -> bool {
    let before = heard[burst_start(words, index)..index].iter().filter(|word| !word.is_empty());
    let (own, all) = before.fold((0, 0), |(own, all), word| {
        (own + usize::from(word_matches_spoken(word, spoken_tokens)), all + 1)
    });
    all >= 3 && own * 3 >= all * 2
}

/// Whether the words begin with a request to stop.
pub(crate) fn begins_with_stop(words: &[Word], wake_phrase: &str) -> bool {
    let name = wake_name(wake_phrase);
    let heard: Vec<_> = words.iter().map(|word| normalized(&word.text)).collect();
    let mut heard = heard.iter().filter(|word| !word.is_empty() && !is_filler(word));
    let (Some(first), next, third) = (heard.next(), heard.next(), heard.next()) else {
        return false;
    };
    let next = next.map(String::as_str);
    stop_tokens(first, next, name.as_deref()).is_some()
        || next.is_some_and(|next| {
            stop_tokens(next, third.map(String::as_str), name.as_deref()).is_some()
        })
}

/// Words people put in front of a name to get attention. "And" is what the
/// recognizer often makes of a quick "hey".
fn is_lead_in(word: &str) -> bool {
    matches!(
        word,
        "hey" | "hi" | "hello" | "yo" | "ok" | "okay" | "alright" | "and" | "so" | "but" | "no"
            | "nope" | "yes" | "yeah" | "well" | "wait" | "please" | "sorry"
    )
}

fn starts_afresh(
    words: &[Word],
    heard: &[String],
    index: usize,
    spoken_tokens: &HashSet<String>,
) -> bool {
    if index == 0 || words[index].start - words[index - 1].end >= FRESH_START {
        return true;
    }
    heard[burst_start(words, index)..index]
        .iter()
        .all(|word| word.is_empty() || is_filler(word) || word_matches_spoken(word, spoken_tokens))
}

fn stops(heard: &[String], name: Option<&str>, spoken: &str, tokens: &HashSet<String>) -> bool {
    let next = heard.get(1).map(String::as_str);
    let Some(wanted) = heard.first().and_then(|first| stop_tokens(first, next, name)) else {
        return false;
    };
    if wanted.len() > 1 {
        return !spoken_contains_sequence(spoken, &wanted);
    }
    // One short word is easily made out of a similar one in Jimmy's own speech.
    !word_matches_spoken(wanted[0], tokens)
        && !tokens.iter().any(|token| within_one_edit(wanted[0], token))
}

/// Whether a heard name is likely Jimmy saying it. When its current speech
/// contains the name, only words it did not say can prove otherwise.
fn echoes_name(after: &[String], name: &str, spoken_tokens: &HashSet<String>) -> bool {
    if !spoken_tokens.iter().any(|token| {
        is_name(token, name) || (name.chars().count() >= 4 && within_one_edit(token, name))
    }) {
        return false;
    }
    let following: Vec<_> = after
        .iter()
        .filter(|word| !word.is_empty() && !is_filler(word))
        .take(3)
        .collect();
    following.len() < 2
        || following
            .iter()
            .any(|word| word_matches_spoken(word, spoken_tokens))
        // "Any time" for "anytime".
        || following
            .windows(2)
            .any(|pair| spoken_tokens.contains(&format!("{}{}", pair[0], pair[1])))
}

/// Whether the name came up without counting as a call, which is worth a log
/// line when someone wonders why Jimmy did not answer.
/// The name with its first sound lost, at the very start of what was said.
pub(crate) fn find_clipped_name(words: &[Word], wake_phrase: &str) -> Option<(String, WakeMatch)> {
    let name = wake_name(wake_phrase)?;
    let mut heard = words.iter().map(|word| normalized(&word.text)).enumerate();
    let (index, first) = heard.find(|(_, word)| !word.is_empty() && !is_filler(word))?;
    resembles_name(&first, &name).then(|| {
        let matched = WakeMatch {
            index,
            count: 1,
            end: words[index].end.max(0.0),
            confidence: words[index].probability,
        };
        (name, matched)
    })
}

/// "Amy", "Timmy" and "immy" for "Jimmy".
fn resembles_name(word: &str, name: &str) -> bool {
    let vowels = ['a', 'e', 'i', 'o', 'u', 'y'];
    let voiced = |word: &str| -> Vec<char> { word[word.find(vowels).unwrap_or(0)..].chars().collect() };
    let (word, name) = (voiced(word), voiced(name));
    word.len() >= 3
        && name.len() >= 3
        && word[word.len() - 2..] == name[name.len() - 2..]
        && edits(&word, &name) <= 2
}

fn edits(a: &[char], b: &[char]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut corner = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let changed = corner + usize::from(x != y);
            corner = row[j + 1];
            row[j + 1] = changed.min(row[j] + 1).min(corner + 1);
        }
    }
    row[b.len()]
}

pub(crate) fn mentions_name(words: &[Word], wake_phrase: &str) -> bool {
    wake_name(wake_phrase)
        .is_some_and(|name| words.iter().any(|w| is_name(&normalized(&w.text), &name)))
}

/// Rewrites what Jimmy is about to say so that it does not say its own name.
/// The full wake phrase stays, because it is how Jimmy explains itself.
pub(crate) fn without_name(text: &str, wake_phrase: &str) -> String {
    let Some(name) = wake_name(wake_phrase) else {
        return text.to_owned();
    };
    let mut out = String::with_capacity(text.len());
    let mut greeted = false;
    for (index, piece) in text.split_inclusive(char::is_whitespace).enumerate() {
        let word = piece.trim_matches(|c: char| !c.is_alphanumeric());
        let (stem, ending) = match word.strip_suffix("'s").or(word.strip_suffix("’s")) {
            Some(stem) => (stem, "'s"),
            None => (word, ""),
        };
        if greeted || !is_name(&stem.to_lowercase(), &name) {
            out.push_str(piece);
            greeted = matches!(normalized(word).as_str(), "hey" | "hi" | "hello" | "im");
            continue;
        }
        let starts = index == 0 || out.trim_end().ends_with(['.', '!', '?', ':']);
        let spoken = if starts { "The assistant" } else { "the assistant" };
        let after_the = out.trim_end().to_lowercase().ends_with(" the");
        let spoken = if after_the { "assistant" } else { spoken };
        out.push_str(&piece.replacen(word, &format!("{spoken}{ending}"), 1));
        greeted = false;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Words with the pause in milliseconds before each.
    fn heard(words: &[(u32, &str)]) -> Vec<Word> {
        let mut now = 0.0;
        words
            .iter()
            .map(|&(pause, text)| {
                let start = now + pause as f32 / 1_000.0;
                now = start + 0.3;
                Word {
                    text: text.into(),
                    start,
                    end: now,
                    probability: 0.9,
                }
            })
            .collect()
    }

    #[test]
    fn the_name_right_behind_a_garbled_echo_is_a_call() {
        let named = |words: &[&str]| {
            let words: Vec<_> = words.iter().map(|&word| (50, word)).collect();
            let call = find_call(
                &heard(&words),
                Listening {
                    wake_phrase: "hey jimmy",
                    spoken: "I'm connected to Plexa and ready.",
                    talking: true,
                    echoes: true,
                    name_wakes: false,
                },
            );
            matches!(call, Some(Call::Name(..)))
        };
        // "The" is what was left of "Plexa".
        assert!(named(&["I'm", "connected", "to", "the", "Jimmy", "does", "it", "work"]));
        assert!(!named(&["I", "asked", "my", "friend", "Jimmy", "does", "it", "work"]));
        // An exact echo of any length may come first, but one that is half
        // garbled has to be long enough to tell.
        assert!(named(&["connected", "Jimmy", "does", "it"]));
        assert!(!named(&["connected", "blue", "Jimmy", "does", "it"]));
    }

    #[test]
    fn its_own_introduction_is_an_echo_however_it_is_spelled() {
        let named = |words: &[&str]| {
            let words: Vec<_> = words.iter().map(|&word| (50, word)).collect();
            let call = find_call(
                &heard(&words),
                Listening {
                    wake_phrase: "hey jimmy",
                    spoken: "Hey, I'm Jimmy. Say hey Jimmy anytime.",
                    talking: true,
                    echoes: true,
                    name_wakes: false,
                },
            );
            call.is_some()
        };
        assert!(!named(&["Say", "hey", "Jimmy", "any", "time."]));
        assert!(!named(&["Say", "hey", "Jimmy", "anytime."]));
        assert!(!named(&["Hey,", "I'm", "Jimmy."]));
        assert!(named(&["Jimmy,", "what", "needs", "me"]));
    }

    #[test]
    fn a_stop_is_recognized_at_the_start_only() {
        let begins = |words: &[&str]| {
            let words: Vec<_> = words.iter().map(|&word| (50, word)).collect();
            begins_with_stop(&heard(&words), "hey jimmy")
        };
        assert!(begins(&["Stop", "talking."]));
        assert!(begins(&["Uh,", "hold", "on"]));
        assert!(begins(&["Jimmy,", "stop."]));
        assert!(!begins(&["Talking", "about", "it."]));
        assert!(!begins(&["wants", "to", "run", "a", "command", "and", "stop"]));
        assert!(!begins(&[]));
    }

    #[test]
    fn a_name_that_lost_its_first_sound_is_still_close() {
        for word in ["amy", "timmy", "immy", "emmy", "jimmy", "jamie"] {
            let close = word != "jamie";
            assert_eq!(resembles_name(word, "jimmy"), close, "{word}");
        }
        for word in ["my", "enemy", "academy", "yummiest", "any", "maybe", "anyway", "many"] {
            assert!(!resembles_name(word, "jimmy"), "{word}");
        }
        assert!(resembles_name("ova", "nova"));
        assert!(!resembles_name("over", "nova"));
    }

    #[test]
    fn garbled_echo_before_the_name_does_not_hide_it() {
        let call = |words: &[(u32, &str)]| {
            find_call(
                &heard(words),
                Listening {
                    wake_phrase: "hey jimmy",
                    spoken: "Session 30 wants your go-ahead.",
                    talking: true,
                    echoes: true,
                    name_wakes: false,
                },
            )
        };
        let named = |call| matches!(call, Some(Call::Name(..)));
        assert!(named(call(&[(0, "blue"), (50, "cohead"), (700, "Jimmy"), (50, "what")])));
        assert!(named(call(&[(0, "blue"), (50, "cohead"), (700, "well"), (50, "Jimmy")])));
        // This is close enough to "hey Jimmy" to be the wake phrase itself.
        assert!(matches!(call(&[(0, "okay"), (50, "Jimmy")]), Some(Call::Wake(..))));
        // Without the pause it is somebody talking about Jimmy.
        assert!(!named(call(&[(0, "blue"), (50, "cohead"), (50, "Jimmy"), (50, "what")])));
        assert!(!named(call(&[(0, "blue"), (50, "cohead"), (50, "well"), (50, "Jimmy")])));
    }

    #[test]
    fn jimmy_does_not_say_its_own_name() {
        for (text, spoken) in [
            (
                "Jimmy session 61 finished the hub.",
                "The assistant session 61 finished the hub.",
            ),
            (
                "Done. I told jimmy's session, (Jimmy), to wait.",
                "Done. I told the assistant's session, (the assistant), to wait.",
            ),
            (
                "I pushed the Jimmy branch.",
                "I pushed the assistant branch.",
            ),
            (
                "Hey, I'm Jimmy. Say hey Jimmy anytime.",
                "Hey, I'm Jimmy. Say hey Jimmy anytime.",
            ),
            ("Jim is a jimmying tool.", "Jim is a jimmying tool."),
        ] {
            assert_eq!(without_name(text, "hey jimmy"), spoken);
        }
        assert_eq!(
            without_name("Nova told Jimmy.", "hey nova"),
            "The assistant told Jimmy."
        );
    }
}
