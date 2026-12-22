//! One gate deciding whether something Jimmy is about to do is risky.
//!
//! Every path that can change the outside world goes through here: messages
//! sent to an agent, permission prompts being approved, tasks handed to Action
//! Jimmy, and shell commands Action Jimmy runs. The same detector reads the
//! user's own words, so "push to main" from the user covers a push and nothing
//! else.
//!
//! The rules look at what a verb acts on: "push the walls back" and "deploy the
//! shield ability" are game design, "push it" and "deploy" are not. When the
//! object is unclear the answer is "risky", which only costs a question.
//!
//! This is a guard against mistakes (a misheard sentence, an over-eager model),
//! not a sandbox against a hostile program.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskKind {
    Push,
    ForcePush,
    Merge,
    Release,
    Publish,
    Deploy,
    Delete,
    /// Throwing away uncommitted or committed work (`reset --hard`, `restore`).
    Reset,
    /// Closing sessions, stopping services, rebooting.
    Shutdown,
    Spending,
    Credentials,
    /// Email, chat, social posts, issues and comments other people will read.
    ExternalMessage,
}

impl RiskKind {
    /// Short verb phrase that reads well after "That would ...".
    pub const fn spoken(self) -> &'static str {
        match self {
            Self::Push => "push code",
            Self::ForcePush => "force-push",
            Self::Merge => "merge",
            Self::Release => "cut a release",
            Self::Publish => "publish",
            Self::Deploy => "deploy",
            Self::Delete => "delete things",
            Self::Reset => "throw away work",
            Self::Shutdown => "shut something down",
            Self::Spending => "spend money",
            Self::Credentials => "use credentials",
            Self::ExternalMessage => "send something to other people",
        }
    }

    /// Naming `self` out loud also allows `other`.
    fn covers(self, other: Self) -> bool {
        self == other || (self == Self::ForcePush && other == Self::Push)
    }
}

/// How sure it is that the user was talking to Jimmy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnTrust {
    /// The user called Jimmy (wake phrase, name, push-to-talk), typed, or
    /// clicked.
    Deliberate,
    /// Speech picked up in an open follow-up window, which may be the TV, a
    /// phone call or Jimmy's own voice. Also the answer when nobody knows.
    #[default]
    Ambient,
}

/// The risks a turn may go ahead with unasked. Only a deliberate turn that names
/// the risk allows any.
pub fn allowed_by(user_words: &str, trust: TurnTrust) -> BTreeSet<RiskKind> {
    match trust {
        TurnTrust::Deliberate => named_in(user_words),
        TurnTrust::Ambient => BTreeSet::new(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiskHit {
    pub kind: RiskKind,
    /// The words or command that triggered it.
    pub evidence: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiskAssessment {
    pub hits: Vec<RiskHit>,
}

impl RiskAssessment {
    pub fn is_risky(&self) -> bool {
        !self.hits.is_empty()
    }

    pub fn kinds(&self) -> BTreeSet<RiskKind> {
        self.hits.iter().map(|h| h.kind).collect()
    }

    pub fn merge(&mut self, other: Self) {
        for hit in other.hits {
            if !self.hits.contains(&hit) {
                self.hits.push(hit);
            }
        }
    }

    /// "push code and deploy"
    pub fn spoken(&self) -> String {
        spoken_kinds(&self.kinds())
    }
}

/// Joins risk kinds into "push code, merge and deploy".
pub fn spoken_kinds(kinds: &BTreeSet<RiskKind>) -> String {
    let parts: Vec<&str> = kinds
        .iter()
        // "force-push" already says "push".
        .filter(|k| **k != RiskKind::Push || !kinds.contains(&RiskKind::ForcePush))
        .map(|k| k.spoken())
        .collect();
    match parts.as_slice() {
        [] => String::new(),
        [one] => (*one).to_owned(),
        [head @ .., last] => format!("{} and {last}", head.join(", ")),
    }
}

/// Reads an instruction, plan or question written in prose, including any shell
/// commands quoted inside it.
pub fn assess(text: &str) -> RiskAssessment {
    scan(text, false)
}

/// The risks the user's own words asked for. Questions ("did you push that?"),
/// refusals ("don't deploy"), and hedges ("maybe push it later") name nothing.
pub fn named_in(user_words: &str) -> BTreeSet<RiskKind> {
    scan(user_words, true).kinds()
}

/// The risks in `assessment` that aren't `allowed`. Empty means the action may
/// go ahead without asking.
pub fn uncovered(
    assessment: &RiskAssessment,
    allowed: &BTreeSet<RiskKind>,
) -> BTreeSet<RiskKind> {
    assessment
        .kinds()
        .into_iter()
        .filter(|k| !allowed.iter().any(|a| a.covers(*k)))
        .collect()
}

// ---------------------------------------------------------------------------
// Prose
// ---------------------------------------------------------------------------

const PRONOUNS: &[&str] = &[
    "it", "this", "that", "these", "those", "them", "everything", "all", "both", "yours", "ours",
];
const FILLERS: &[&str] = &[
    "the", "a", "an", "my", "your", "our", "their", "its", "his", "her", "of", "any", "some",
    "just", "all", "every", "each", "new", "latest", "current", "old", "final", "whole", "entire",
    "these", "those", "this", "that", "more", "up", "out", "please", "now", "again", "directly",
    "straight", "first", "also", "ryan's", "jimmy's",
];
/// Ends the object of a verb.
const STOPS: &[&str] = &[
    "and", "or", "nor", "then", "when", "once", "after", "before", "so", "if", "because", "while",
    "unless", "until", "but", "which", "where", "since", "as",
];
const SPATIAL: &[&str] = &[
    "back", "away", "forward", "forwards", "apart", "aside", "down", "left", "right", "outward",
    "outwards", "inward", "inwards", "further", "farther", "closer", "against", "into", "off",
    "through", "around", "past", "harder", "toward", "towards", "backward", "backwards", "sideways",
];
const PLACES: &[&str] = &[
    "limit", "limits", "edge", "edges", "side", "sides", "front", "top", "bottom", "max",
    "maximum", "center", "centre", "corner", "corners", "wall", "walls", "player", "boundary",
];
const INFRA: &[&str] = &[
    "master", "origin", "remote", "upstream", "branch", "branches", "trunk", "github", "gitlab",
    "bitbucket", "repo", "repos", "repository", "commit", "commits", "pr", "prs", "tag", "tags",
    "git", "worktree", "worktrees", "prod", "production", "staging", "registry", "server",
    "servers", "cluster",
];
const SOFTWARE: &[&str] = &[
    "change", "changes", "code", "work", "fix", "fixes", "hotfix", "patch", "patches", "update",
    "updates", "build", "builds", "version", "versions", "app", "site", "website", "page", "pages",
    "docs", "documentation", "release", "feature", "features", "package", "packages", "crate",
    "image", "images", "container", "schema", "migration", "migrations", "config", "api",
    "service", "services", "worker", "backend", "frontend", "stuff", "results", "file", "files",
    "bot", "landing", "edits", "library", "plugin", "binary", "binaries", "project",
];
const GAME: &[&str] = &[
    "shield", "shields", "ability", "abilities", "turret", "turrets", "troop", "troops", "unit",
    "units", "soldier", "soldiers", "drone", "drones", "trap", "traps", "mine", "mines",
    "parachute", "glider", "ramp", "bridge", "gadget", "gadgets", "smoke", "grenade", "bomb",
    "barrier", "barriers", "wings", "sail", "sails", "anchor", "net", "ladder", "umbrella",
    "character", "characters", "player", "players", "enemy", "enemies", "tower", "towers",
    "weapon", "weapons", "skill", "skills", "spell", "spells", "card", "cards", "minion",
    "minions", "animation", "animations", "wall", "walls", "door", "doors", "camera", "mesh",
    "meshes", "tree", "trees", "rock", "rocks", "stairs", "particle", "particles", "projectile",
    "projectiles", "loot", "boss", "level", "terrain", "mound", "mounds", "screen", "sprite",
    "sprites", "texture", "textures", "light", "lights", "shadow", "shadows",
];
/// A risky word directly in front of one of these is a name for a thing in the
/// code ("the delete button", "push notifications"), not an action.
const DEV_NOUNS: &[&str] = &[
    "button", "buttons", "menu", "menus", "flow", "screen", "ui", "icon", "icons", "dialog",
    "modal", "form", "forms", "handler", "handlers", "function", "functions", "method", "methods",
    "endpoint", "route", "routes", "logic", "test", "tests", "script", "scripts", "docs", "doc",
    "config", "workflow", "workflows", "pipeline", "pipelines", "sound", "sounds", "label",
    "labels", "copy", "text", "tooltip", "key", "keys", "shortcut", "event", "events",
    "notification", "notifications", "permission", "permissions", "error", "errors", "bug",
    "bugs", "log", "logs", "step", "steps", "action", "actions", "command", "commands", "option",
    "options", "toggle", "state", "status", "failure", "failures", "conflict", "conflicts",
    "sort", "mode", "profile", "notes", "candidate", "flag", "guide", "target", "targets",
    "phase", "system", "callback", "template", "tests,", "settings", "history", "time", "times",
    "process", "url", "field", "fields", "prompt", "prompts", "force",
];
const ACTIVATE: &[&str] = &[
    "do", "run", "start", "trigger", "approve", "kick", "proceed", "finish", "complete", "continue",
    "make", "cut", "create", "perform", "launch", "execute", "retry", "redo", "press", "click",
    "hit", "with", "go",
];
const TEXT_TARGETS: &[&str] = &[
    "paragraph", "paragraphs", "sentence", "sentences", "word", "words", "line", "lines", "phrase",
    "phrases", "section", "sections", "heading", "headings", "bullet", "bullets", "comment",
    "comments", "import", "imports", "function", "functions", "method", "methods", "variable",
    "variables", "parameter", "parameters", "argument", "arguments", "typo", "typos", "space",
    "spaces", "newline", "newlines", "whitespace", "character", "characters", "code", "class",
    "classes", "struct", "field", "fields", "property", "component", "components", "element",
    "elements", "button", "buttons", "label", "labels", "text", "title", "footnote", "clause",
    "todo", "todos", "duplicate", "duplicates", "warning", "warnings", "column",
];
const HARD_TARGETS: &[&str] = &[
    "repo", "repos", "repository", "repositories", "database", "databases", "db", "table",
    "tables", "schema", "collection", "bucket", "buckets", "volume", "volumes", "backup",
    "backups", "branch", "branches", "worktree", "worktrees", "server", "servers", "vm",
    "account", "accounts", "user", "users", "customer", "customers", "record", "records", "row",
    "rows", "data", "history", "production", "prod", "filesystem", "disk", "drive", "partition",
    "directory", "directories", "folder", "folders", "file", "files", "asset", "assets",
    "recording", "recordings", "project", "projects", "session", "sessions", "site", "website",
    "app", "environment", "container", "containers", "image", "images", "commit", "commits",
    "tag", "tags", "release", "releases", "logs", "saves", "notes", "stash", "everything",
];

/// Words that make "release it" about input or resources, not software.
const INPUT_TALK: &[&str] = &[
    "button", "key", "mouse", "hold", "holding", "grip", "trigger", "grab", "lock", "ball",
    "arrow", "projectile", "mutex", "memory", "handle", "semaphore", "resources", "buffer",
    "buffers", "finger", "charge",
];

struct Clause {
    words: Vec<String>,
    /// The sentence is about input or resources ("hold the trigger then release it").
    input_talk: bool,
    /// The sentence this clause belongs to is a question.
    question: bool,
    /// An earlier "don't" in a comma list still applies ("don't push, merge or deploy").
    negated_list: bool,
}

fn scan(text: &str, user_words: bool) -> RiskAssessment {
    let mut out = RiskAssessment::default();
    let mut push = |kind: RiskKind, evidence: String| {
        if !out.hits.iter().any(|h| h.kind == kind) {
            out.hits.push(RiskHit { kind, evidence });
        }
    };
    for clause in clauses(text) {
        if user_words && !is_request(&clause) || clause.question && asks_about_past(&clause) {
            continue;
        }
        let words: Vec<&str> = clause.words.iter().map(String::as_str).collect();
        for (at, kind, evidence) in scan_clause(&words, clause.input_talk) {
            if clause.negated_list || is_negated(&words, at) {
                continue;
            }
            push(kind, evidence);
        }
    }
    out
}

fn normalise(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\u{2019}' | '\u{2018}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2014}' | '\u{2013}' => ',',
            c => c,
        })
        .collect::<String>()
        .to_lowercase()
}

fn clauses(text: &str) -> Vec<Clause> {
    let lower = normalise(text);
    let chars: Vec<char> = lower.chars().collect();
    let mut out: Vec<Clause> = Vec::new();
    let mut sentence: Vec<Vec<String>> = Vec::new();
    let mut clause: Vec<String> = Vec::new();
    let mut word = String::new();

    fn end_word(word: &mut String, clause: &mut Vec<String>) {
        let w = word.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '*' | '_' | '(' | ')'));
        if !w.is_empty() {
            clause.push(w.to_owned());
        }
        word.clear();
    }
    fn end_clause(clause: &mut Vec<String>, sentence: &mut Vec<Vec<String>>) {
        if !clause.is_empty() {
            sentence.push(std::mem::take(clause));
        }
    }
    fn end_sentence(sentence: &mut Vec<Vec<String>>, question: bool, out: &mut Vec<Clause>) {
        let mut carrying = false;
        let parts = std::mem::take(sentence);
        let input_talk = parts.iter().flatten().any(|w| INPUT_TALK.contains(&w.as_str()));
        for (i, words) in parts.iter().enumerate() {
            let refs: Vec<&str> = words.iter().map(String::as_str).collect();
            let listed = carrying
                && parts[i..]
                    .iter()
                    .any(|p| p.iter().any(|w| w == "or" || w == "nor"))
                && refs
                    .first()
                    .is_some_and(|w| is_risk_word(w) || *w == "or" || *w == "nor");
            if !listed {
                carrying = refs.iter().any(|w| is_negator(w));
            }
            out.push(Clause {
                words: words.clone(),
                input_talk,
                question,
                negated_list: listed,
            });
        }
    }

    for (i, &c) in chars.iter().enumerate() {
        let next = chars.get(i + 1).copied();
        let glued = next.is_some_and(|n| !n.is_whitespace());
        match c {
            '\n' | '!' => {
                end_word(&mut word, &mut clause);
                end_clause(&mut clause, &mut sentence);
                end_sentence(&mut sentence, false, &mut out);
            }
            '?' => {
                end_word(&mut word, &mut clause);
                end_clause(&mut clause, &mut sentence);
                end_sentence(&mut sentence, true, &mut out);
            }
            '.' if !glued => {
                end_word(&mut word, &mut clause);
                end_clause(&mut clause, &mut sentence);
                end_sentence(&mut sentence, false, &mut out);
            }
            ',' | ';' | ':' if !glued || c != ':' => {
                end_word(&mut word, &mut clause);
                end_clause(&mut clause, &mut sentence);
            }
            '`' | '(' | ')' | '"' | '|' | '&' => {
                end_word(&mut word, &mut clause);
                if matches!(c, '`' | '|' | '&') {
                    end_clause(&mut clause, &mut sentence);
                }
            }
            c if c.is_whitespace() => {
                end_word(&mut word, &mut clause);
                if clause.last().is_some_and(|w| w == "but" || w == "then") {
                    clause.pop();
                    end_clause(&mut clause, &mut sentence);
                }
            }
            c => word.push(c),
        }
    }
    end_word(&mut word, &mut clause);
    end_clause(&mut clause, &mut sentence);
    end_sentence(&mut sentence, false, &mut out);
    out
}

/// "Did you push that?" wants an answer, not a push. "Did you want me to push?"
/// is an offer.
fn asks_about_past(clause: &Clause) -> bool {
    let w: Vec<&str> = clause.words.iter().map(String::as_str).collect();
    w.first().is_some_and(|x| {
        matches!(*x, "did" | "didn't" | "has" | "hasn't" | "have" | "had" | "was" | "were" | "why" | "when" | "who")
    }) && !w.iter().any(|x| matches!(*x, "want" | "me" | "should" | "not"))
}

/// True when a clause from the user asks for something, rather than asking
/// about it, wondering, or postponing it.
fn is_request(clause: &Clause) -> bool {
    let w: Vec<&str> = clause.words.iter().map(String::as_str).collect();
    let polite = |v: &[&str]| {
        matches!(
            v,
            ["can" | "could" | "would" | "will", "you" | "we", ..]
                | ["please", ..]
                | ["go", "ahead", ..]
        )
    };
    // "jimmy can you push it", "yeah did you push it"
    let start = w
        .iter()
        .position(|x| !matches!(*x, "jimmy" | "hey" | "ok" | "okay" | "yeah" | "yes" | "so" | "and" | "um" | "uh"))
        .unwrap_or(0);
    let body = &w[start..];
    if polite(body) {
        return true;
    }
    if clause.question {
        return false;
    }
    if body.first().is_some_and(|x| {
        matches!(
            *x,
            "did" | "has" | "have" | "had" | "was" | "were" | "is" | "are" | "why" | "what"
                | "how" | "who" | "should" | "does" | "do" | "which" | "didn't" | "hasn't"
                | "isn't" | "wasn't" | "am" | "could" | "would"
        ) && !(*x == "do" && body.get(1).is_some_and(|n| matches!(*n, "the" | "a" | "it" | "that")))
    }) {
        return false;
    }
    !w.iter().any(|x| {
        matches!(
            *x,
            "maybe" | "might" | "later" | "eventually" | "probably" | "wondering" | "wonder"
                | "someday" | "tomorrow" | "think" | "thinking" | "whether" | "supposed"
        )
    })
}

fn is_negator(w: &str) -> bool {
    matches!(
        w,
        "don't" | "dont" | "not" | "never" | "without" | "no" | "won't" | "shouldn't" | "cannot"
            | "can't" | "avoid" | "skip" | "nor" | "mustn't" | "stop" | "doesn't" | "didn't"
    )
}

fn is_risk_word(w: &str) -> bool {
    let stem = verb_stem(w).unwrap_or(w);
    matches!(
        stem,
        "push" | "merge" | "release" | "publish" | "deploy" | "delete" | "tag" | "ship" | "reset"
            | "remove" | "drop" | "erase" | "wipe" | "purge" | "commit" | "restart" | "close"
            | "email" | "buy" | "purchase" | "redeploy" | "force-push" | "force"
    )
}

/// A negator applies to the word at `at` when only list words, helpers and other
/// risky words sit between them. "if it does not work, push" is not a refusal.
fn is_negated(words: &[&str], at: usize) -> bool {
    // "ask me before pushing", "check with Ryan before you deploy", "tell me
    // before it deploys"
    if let Some(before) = words[..at].iter().rposition(|w| *w == "before")
        && let Some(ask) = words[..before]
            .iter()
            .enumerate()
            .position(|(i, w)| match *w {
                "ask" | "check" | "confirm" | "wait" | "warn" | "notify" | "ping" | "know" => true,
                "tell" | "show" => words.get(i + 1) == Some(&"me"),
                _ => false,
            })
        && !words[..ask].iter().any(|w| is_negator(w))
    {
        return true;
    }
    let Some(neg) = words[..at].iter().rposition(|w| is_negator(w)) else {
        return words[..at]
            .windows(2)
            .any(|p| matches!(p, ["instead", "of"] | ["rather", "than"]));
    };
    // "why not push it" is an invitation.
    if neg > 0 && words[neg - 1] == "why" {
        return false;
    }
    words[neg + 1..at].iter().all(|w| {
        is_risk_word(w)
            || matches!(
                *w,
                "or" | "nor" | "and" | "to" | "the" | "a" | "an" | "any" | "anything" | "it"
                    | "this" | "that" | "your" | "my" | "our" | "yet" | "ever" | "try" | "go"
                    | "ahead" | "actually" | "need" | "want" | "you" | "please" | "even" | "also"
                    | "run" | "do" | "use" | "execute" | "changes" | "code" | "attempt" | "start"
                    | "be" | "main" | "origin" | "master" | "git" | "gh" | "github" | "branch"
                    | "into" | "for" | "me" | "sudo" | "let" | "them"
            )
    })
}

/// Reduces "pushing"/"pushes" to "push". Past forms return `None`.
fn verb_stem(w: &str) -> Option<&'static str> {
    Some(match w {
        "push" | "pushes" | "pushing" => "push",
        "force-push" | "force-pushing" => "force-push",
        "merge" | "merges" | "merging" => "merge",
        "release" | "releases" | "releasing" => "release",
        "publish" | "publishes" | "publishing" => "publish",
        "deploy" | "deploys" | "deploying" => "deploy",
        "redeploy" | "redeploying" => "redeploy",
        "tag" | "tagging" => "tag",
        "ship" | "ships" | "shipping" => "ship",
        "delete" | "deletes" | "deleting" => "delete",
        "erase" | "erasing" => "erase",
        "wipe" | "wiping" => "wipe",
        "purge" | "purging" => "purge",
        "nuke" | "nuking" => "nuke",
        "destroy" | "destroying" => "destroy",
        "remove" | "removing" => "remove",
        "drop" | "dropping" => "drop",
        "truncate" | "truncating" => "truncate",
        "reset" | "resetting" => "reset",
        "discard" | "discarding" => "discard",
        "revert" | "reverting" => "revert",
        "buy" | "buying" => "buy",
        "purchase" | "purchasing" => "purchase",
        "pay" | "paying" => "pay",
        "spend" | "spending" => "spend",
        "subscribe" | "subscribing" => "subscribe",
        "email" | "emailing" => "email",
        "tweet" | "tweeting" => "tweet",
        "post" | "posting" => "post",
        "send" | "sending" => "send",
        "reply" | "replying" => "reply",
        "message" | "messaging" => "message",
        "text" | "texting" => "text",
        "close" | "closing" => "close",
        "quit" | "quitting" => "quit",
        "kill" | "killing" => "kill",
        "restart" | "restarting" => "restart",
        "reboot" | "rebooting" => "reboot",
        "authenticate" | "authenticating" => "authenticate",
        "open" | "opening" => "open",
        "create" | "creating" => "create",
        _ => return None,
    })
}

/// "get it merged", "make sure it's deployed" ask for the action; "it was
/// merged yesterday" does not.
fn participle_stem(words: &[&str], at: usize) -> Option<&'static str> {
    let stem = match words[at] {
        "pushed" => "push",
        "merged" => "merge",
        "released" => "release",
        "published" => "publish",
        "deployed" => "deploy",
        "shipped" => "ship",
        "deleted" => "delete",
        _ => return None,
    };
    words[at.saturating_sub(4)..at]
        .iter()
        .any(|w| matches!(*w, "get" | "getting" | "be" | "want" | "ensure" | "sure"))
        .then_some(stem)
}

struct Object<'a> {
    /// Every word up to the end of the object.
    phrase: Vec<&'a str>,
    /// First word that isn't an article, adjective or filler.
    head: Option<&'a str>,
    pronoun: bool,
    input_talk: bool,
}

fn object_of<'a>(words: &[&'a str], verb: usize, input_talk: bool) -> Object<'a> {
    let phrase: Vec<&str> = words[verb + 1..]
        .iter()
        .take_while(|w| !STOPS.contains(w))
        .take(9)
        .copied()
        .collect();
    let first_content = phrase.iter().position(|w| !FILLERS.contains(w));
    let head = first_content.map(|i| phrase[i]);
    // "push that" / "delete all": the filler itself is the object.
    let pronoun = phrase.first().is_some_and(|w| PRONOUNS.contains(w))
        && (phrase.len() == 1
            || first_content.is_none()
            || matches!(phrase[0], "it" | "them" | "everything" | "both")
            || head.is_some_and(|h| {
                SPATIAL.contains(&h) || matches!(h, "to" | "in" | "on" | "live" | "for" | "too")
            }));
    Object {
        phrase,
        head,
        pronoun,
        input_talk,
    }
}

impl Object<'_> {
    fn has(&self, list: &[&str]) -> bool {
        self.phrase.iter().any(|w| list.contains(w))
    }

    fn empty_or_pronoun(&self) -> bool {
        self.head.is_none() || self.pronoun
    }

    /// Mentions a branch, remote, pull request or server.
    fn infra(&self) -> bool {
        self.phrase.iter().enumerate().any(|(i, w)| {
            INFRA.contains(w)
                || w.contains("origin/")
                || (w.len() > 1 && w.starts_with('#') && w[1..].chars().all(|c| c.is_ascii_digit()))
                || (*w == "pull" && self.phrase.get(i + 1) == Some(&"request"))
                || (matches!(*w, "main" | "develop" | "live")
                    && (i == 0
                        || matches!(self.phrase[i - 1], "to" | "on" | "into" | "onto" | "it" | "this" | "that")
                        || (SOFTWARE.contains(&self.phrase[i - 1]) && i + 1 == self.phrase.len())))
        })
    }
}

fn evidence(words: &[&str], at: usize) -> String {
    let end = words[at..]
        .iter()
        .skip(1)
        .position(|w| STOPS.contains(w))
        .map_or(words.len(), |p| at + 1 + p)
        .min(at + 6);
    words[at..end].join(" ")
}

fn scan_clause(words: &[&str], input_talk: bool) -> Vec<(usize, RiskKind, String)> {
    let mut hits: Vec<(usize, RiskKind, String)> = Vec::new();
    for at in 0..words.len() {
        let w = words[at];
        let prev = at.checked_sub(1).map(|i| words[i]).unwrap_or("");
        let next = words.get(at + 1).copied().unwrap_or("");

        // Shell commands written into the sentence.
        if is_inline_program(w, next) {
            for hit in assess_command(&words[at..].join(" ")).hits {
                hits.push((at, hit.kind, hit.evidence));
            }
        }

        let Some(stem) = verb_stem(w).or_else(|| participle_stem(words, at)) else {
            if let Some(kind) = noun_risk(words, at) {
                hits.push((at, kind, evidence(words, at)));
            }
            continue;
        };
        // "is deploying now" and "the deploy failed" describe; "run the deploy" asks.
        if matches!(prev, "is" | "are" | "was" | "were" | "been") && w.ends_with("ing") {
            continue;
        }
        let activated = words[..at].iter().any(|x| ACTIVATE.contains(x));
        let as_noun = matches!(prev, "the" | "a" | "this" | "that" | "your" | "last" | "next" | "previous" | "another" | "big" | "little" | "final");
        if DEV_NOUNS.contains(&next) || next == "of" {
            // "run the deploy script" runs it.
            let run = activated && as_noun && matches!(next, "script" | "workflow" | "pipeline" | "step" | "command" | "button");
            if !run {
                continue;
            }
        } else if as_noun && !activated {
            continue;
        }
        let obj = object_of(words, at, input_talk);
        if let Some(kind) = verb_risk(stem, words, at, &obj) {
            hits.push((at, kind, evidence(words, at)));
        }
    }
    hits
}

fn verb_risk(stem: &str, words: &[&str], at: usize, obj: &Object<'_>) -> Option<RiskKind> {
    let prev = at.checked_sub(1).map(|i| words[i]).unwrap_or("");
    let next = words.get(at + 1).copied().unwrap_or("");
    let object_is = |list: &[&str]| obj.has(list);
    match stem {
        "force-push" => Some(RiskKind::ForcePush),
        "push" => {
            if prev == "force" || words.iter().any(|w| w.starts_with("--force")) {
                return Some(RiskKind::ForcePush);
            }
            if obj.infra() {
                return Some(RiskKind::Push);
            }
            if next == "to" {
                let dest = words[at + 2..]
                    .iter()
                    .find(|w| !FILLERS.contains(w))
                    .copied()
                    .unwrap_or("");
                let spatial = SPATIAL.contains(&dest)
                    || PLACES.contains(&dest)
                    || dest.starts_with(|c: char| c.is_ascii_digit());
                return (!spatial).then_some(RiskKind::Push);
            }
            if object_is(SPATIAL) {
                return None;
            }
            (obj.empty_or_pronoun() || object_is(SOFTWARE)).then_some(RiskKind::Push)
        }
        "merge" => (obj.infra()
            || obj.empty_or_pronoun()
            || object_is(&["changes", "work", "fix", "fixes", "feature", "hotfix", "patch"]))
        .then_some(RiskKind::Merge),
        "tag" => (obj.pronoun
            || object_is(&["release", "version", "commit", "main", "repo"])
            || obj.head.is_some_and(is_version))
        .then_some(RiskKind::Release),
        "ship" => {
            if object_is(&["prod", "production", "staging"]) {
                Some(RiskKind::Deploy)
            } else {
                (obj.empty_or_pronoun() || object_is(SOFTWARE)).then_some(RiskKind::Release)
            }
        }
        "release" => {
            if obj.input_talk || next == "build" || next == "builds" {
                return None;
            }
            (obj.empty_or_pronoun() || object_is(SOFTWARE) || obj.head.is_some_and(is_version))
                .then_some(RiskKind::Release)
        }
        "publish" => (!object_is(&["event", "events", "message", "messages", "topic"]))
            .then_some(RiskKind::Publish),
        "deploy" | "redeploy" => {
            // "deploy the shield", "make the turret deploy faster"
            let game = object_is(GAME) || GAME.contains(&prev);
            (obj.infra() || !game).then_some(RiskKind::Deploy)
        }
        "delete" | "erase" | "wipe" | "purge" | "nuke" => {
            for w in &obj.phrase {
                if TEXT_TARGETS.contains(w) || GAME.contains(w) {
                    return None;
                }
                if HARD_TARGETS.contains(w) || looks_like_path(w) {
                    break;
                }
            }
            Some(RiskKind::Delete)
        }
        "remove" | "destroy" | "truncate" => {
            for w in &obj.phrase {
                if TEXT_TARGETS.contains(w) || GAME.contains(w) {
                    return None;
                }
                if HARD_TARGETS.contains(w) || looks_like_path(w) {
                    return Some(RiskKind::Delete);
                }
            }
            None
        }
        "drop" => object_is(&[
            "table", "tables", "database", "databases", "db", "schema", "collection", "column",
            "columns", "index", "indexes", "stash", "commit", "commits", "branch", "backup",
            "backups",
        ])
        .then_some(RiskKind::Delete),
        "reset" => (prev == "hard"
            || obj.phrase.contains(&"--hard")
            || object_is(&[
                "branch", "repo", "repository", "main", "master", "database", "db", "history",
                "worktree", "head", "origin", "password",
            ]))
        .then_some(if object_is(&["password"]) {
            RiskKind::Credentials
        } else {
            RiskKind::Reset
        }),
        "discard" => object_is(&["changes", "work", "edits", "commit", "commits", "everything", "branch"])
            .then_some(RiskKind::Reset),
        "revert" => object_is(&["everything", "main", "master", "commit", "commits"])
            .then_some(RiskKind::Reset),
        "buy" | "purchase" | "subscribe" => {
            let building = words[..at].iter().any(|w| {
                matches!(
                    *w,
                    "implement" | "build" | "add" | "fix" | "style" | "design" | "write" | "test"
                        | "rename" | "player" | "players" | "user" | "users" | "customer"
                )
            });
            (!building).then_some(RiskKind::Spending)
        }
        "pay" => (next == "for" || object_is(&["invoice", "bill"])).then_some(RiskKind::Spending),
        "spend" => (object_is(&["money", "credits", "credit", "dollars", "budget"])
            || obj.phrase.iter().any(|w| w.starts_with('$')))
        .then_some(RiskKind::Spending),
        "tweet" => Some(RiskKind::ExternalMessage),
        "email" => (!as_adjective(next)).then_some(RiskKind::ExternalMessage),
        "send" => object_is(&["email", "emails", "sms", "tweet", "newsletter", "invoice"])
            .then_some(RiskKind::ExternalMessage),
        "post" => object_is(&[
            "twitter", "x", "slack", "discord", "reddit", "linkedin", "facebook", "instagram",
            "github", "tweet", "publicly", "youtube", "tiktok",
        ])
        .then_some(RiskKind::ExternalMessage),
        "reply" | "message" | "text" => object_is(&[
            "customer", "customers", "client", "clients", "email", "slack", "discord", "whatsapp",
            "vendor", "vendors", "recruiter",
        ])
        .then_some(RiskKind::ExternalMessage),
        "open" | "create" => (object_is(&["pr", "prs"])
            || obj.phrase.windows(2).any(|p| p == ["pull", "request"]))
        .then_some(RiskKind::Push),
        "authenticate" => Some(RiskKind::Credentials),
        "close" => object_is(&["session", "sessions", "plexa", "tab", "tabs"])
            .then_some(RiskKind::Shutdown),
        "quit" | "kill" | "restart" => (object_is(&["plexa", "machine", "computer", "session", "sessions"])
            || (stem != "restart" && object_is(&["server", "servers", "service"]) && obj.infra()))
        .then_some(RiskKind::Shutdown),
        "reboot" => Some(RiskKind::Shutdown),
        _ => None,
    }
}

fn as_adjective(next: &str) -> bool {
    matches!(
        next,
        "template" | "templates" | "field" | "fields" | "address" | "addresses" | "validation"
            | "input" | "client" | "column" | "format" | "regex" | "service" | "signup"
    )
}

/// Risks named without one of the verbs above.
fn noun_risk(words: &[&str], at: usize) -> Option<RiskKind> {
    let w = words[at];
    let n1 = words.get(at + 1).copied().unwrap_or("");
    let n2 = words.get(at + 2).copied().unwrap_or("");
    match (w, n1) {
        ("go", "live") => Some(RiskKind::Deploy),
        ("roll", "out") if n2 != "of" => Some(RiskKind::Deploy),
        ("make" | "put", "it" | "this" | "that") if n2 == "live" => Some(RiskKind::Deploy),
        ("rewrite", "history") | ("throw", "away") | ("throw", "out")
            if w == "rewrite"
                || words[at..]
                    .iter()
                    .any(|x| matches!(*x, "changes" | "work" | "edits" | "commits" | "branch")) =>
        {
            Some(RiskKind::Reset)
        }
        ("get", "rid") => words[at..]
            .iter()
            .any(|x| HARD_TARGETS.contains(x))
            .then_some(RiskKind::Delete),
        ("shut", "down") | ("power", "off") => words[at + 2..]
            .iter()
            .any(|x| matches!(*x, "machine" | "computer" | "pc" | "server" | "system" | "plexa"))
            .then_some(RiskKind::Shutdown),
        ("credit", "card") | ("top", "up") | ("billing", _) => {
            (w != "top" || words[at..].contains(&"credits") || words[at..].contains(&"account"))
                .then_some(RiskKind::Spending)
                .filter(|_| !DEV_NOUNS.contains(&n1) && !DEV_NOUNS.contains(&n2) && n1 != "page")
        }
        ("upgrade", _) => words[at..]
            .iter()
            .any(|x| matches!(*x, "plan" | "subscription" | "tier"))
            .then_some(RiskKind::Spending),
        ("sign" | "log", "in") => {
            matches!(n2, "to" | "with" | "again" | "required" | "").then_some(RiskKind::Credentials)
        }
        ("login" | "sign-in", "required" | "needed") => Some(RiskKind::Credentials),
        _ => {
            let secret = (matches!(w, "password" | "passwords" | "passphrase" | "credential" | "credentials"))
                || (w == "api" && matches!(n1, "key" | "keys" | "token" | "tokens"))
                || (matches!(w, "access" | "auth" | "github" | "ssh" | "private" | "secret")
                    && matches!(n1, "token" | "tokens" | "key" | "keys"))
                || w == ".env"
                || w.ends_with("/.env");
            let used = words[..at].iter().any(|x| {
                matches!(
                    *x,
                    "paste" | "enter" | "give" | "share" | "send" | "rotate" | "revoke" | "change"
                        | "expose" | "print" | "show" | "copy" | "export" | "use" | "using"
                        | "provide" | "type" | "read" | "need" | "needs" | "ask" | "with" | "commit"
                        | "upload"
                )
            });
            (secret && used).then_some(RiskKind::Credentials)
        }
    }
}

fn is_version(w: &str) -> bool {
    let digits = w.strip_prefix('v').unwrap_or(w);
    digits.starts_with(|c: char| c.is_ascii_digit()) && digits.contains('.')
}

fn looks_like_path(w: &str) -> bool {
    w.contains('/')
        || w.starts_with('~')
        || w.rsplit_once('.').is_some_and(|(stem, ext)| {
            !stem.is_empty()
                && (1..=5).contains(&ext.len())
                && ext.chars().all(|c| c.is_ascii_alphanumeric())
                && !stem.ends_with(|c: char| c.is_ascii_digit())
        })
}

// ---------------------------------------------------------------------------
// Shell commands
// ---------------------------------------------------------------------------

/// Programs recognised when they turn up in the middle of a sentence. `rm` and
/// `make` are also English, so they need an argument that looks like one.
fn is_inline_program(w: &str, next: &str) -> bool {
    match w {
        "git" | "gh" | "npm" | "pnpm" | "yarn" | "cargo" | "docker" | "podman" | "kubectl"
        | "helm" | "terraform" | "twine" | "vercel" | "netlify" | "wrangler" | "flyctl"
        | "firebase" | "plexa" | "systemctl" | "psql" | "sudo" | "rsync" | "scp" | "bash" | "sh" => {
            !next.is_empty()
        }
        "rm" => next.starts_with('-') || looks_like_path(next) || next == "*",
        _ => w.starts_with("./") || w.ends_with(".sh"),
    }
}

/// Reads a shell command line. Heredoc bodies and messages passed to `plexa`
/// are read as prose, since an agent will read them that way.
pub fn assess_command(command: &str) -> RiskAssessment {
    let mut out = RiskAssessment::default();
    let (line, heredocs) = take_heredocs(command);
    for argv in split_commands(&line) {
        out.merge(assess_argv_depth(&argv, &heredocs, 0));
    }
    out
}

/// Like [`assess_command`], for a program whose arguments are already separate.
pub fn assess_argv(argv: &[String]) -> RiskAssessment {
    assess_argv_depth(argv, &[], 0)
}

fn assess_argv_depth(argv: &[String], heredocs: &[String], depth: u8) -> RiskAssessment {
    let mut out = RiskAssessment::default();
    let argv = strip_wrappers(argv);
    let Some(program) = argv.first() else {
        return out;
    };
    let name = program_name(program);
    let args: Vec<&str> = argv[1..].iter().map(String::as_str).collect();
    let evidence = {
        let joined = std::iter::once(name.as_str())
            .chain(args.iter().copied())
            .collect::<Vec<_>>()
            .join(" ");
        joined.chars().take(120).collect::<String>()
    };
    let mut hit = |kind: RiskKind| {
        if !out.hits.iter().any(|h| h.kind == kind) {
            out.hits.push(RiskHit {
                kind,
                evidence: evidence.clone(),
            });
        }
    };

    match name.as_str() {
        "bash" | "sh" | "zsh" | "dash" | "fish" | "eval" | "ssh" | "wsl" | "powershell" | "pwsh"
        | "cmd" => {
            let inner = if name == "eval" || name == "wsl" {
                args.join(" ")
            } else if name == "ssh" {
                ssh_command(&args)
            } else if let Some(i) = args.iter().position(|a| {
                matches!(*a, "-Command" | "/c" | "/C")
                    || (a.starts_with('-') && !a.starts_with("--") && a.contains('c'))
            }) {
                args[i + 1..].join(" ")
            } else if let Some(script) = args.iter().find(|a| !a.starts_with('-')) {
                for kind in name_risks(script) {
                    hit(kind);
                }
                String::new()
            } else {
                heredocs.join("\n")
            };
            if depth < 4 && !inner.trim().is_empty() {
                for argv in split_commands(&inner) {
                    out.merge(assess_argv_depth(&argv, &[], depth + 1));
                }
            }
            return out;
        }
        "git" => git_risks(&args).into_iter().for_each(&mut hit),
        "gh" | "glab" => gh_risks(&args).into_iter().for_each(&mut hit),
        "npm" | "pnpm" | "yarn" | "bun" | "cargo" | "poetry" | "uv" | "hatch" | "gem" | "twine"
        | "vsce" | "lerna" | "make" | "just" | "task" | "composer" => {
            let words: Vec<&str> = args.iter().copied().filter(|a| !a.starts_with('-')).collect();
            let dry = args.contains(&"--dry-run");
            match words.as_slice() {
                _ if dry => {}
                ["publish" | "unpublish" | "deprecate" | "yank" | "upload", ..] => {
                    hit(RiskKind::Publish);
                }
                ["push", ..] if name == "gem" => hit(RiskKind::Publish),
                ["version" | "release", ..] if !words[1..].is_empty() || words[0] == "release" => {
                    hit(RiskKind::Release);
                }
                ["login" | "adduser" | "token", ..] => hit(RiskKind::Credentials),
                ["run" | "run-script" | "exec", script, ..] => {
                    name_risks(script).into_iter().for_each(&mut hit);
                }
                ["build" | "test" | "check" | "install" | "add" | "clippy" | "fmt" | "ci", ..] => {}
                // `make deploy`, `yarn release`, `just push-tags`
                rest => {
                    for target in rest.iter().take(3) {
                        name_risks(target).into_iter().for_each(&mut hit);
                    }
                }
            }
        }
        "docker" | "podman" => match args.as_slice() {
            ["push", ..] => hit(RiskKind::Publish),
            ["login", ..] => hit(RiskKind::Credentials),
            ["rm" | "rmi", ..] | ["volume" | "image" | "container" | "network", "rm" | "prune", ..]
            | ["system" | "builder", "prune", ..] => hit(RiskKind::Delete),
            ["compose", rest @ ..]
                if rest.contains(&"down") && (rest.contains(&"-v") || rest.contains(&"--volumes")) =>
            {
                hit(RiskKind::Delete);
            }
            _ => {}
        },
        "kubectl" | "helm" | "terraform" | "tofu" | "pulumi" => {
            if args.iter().any(|a| matches!(*a, "delete" | "uninstall" | "destroy" | "drain")) {
                hit(RiskKind::Delete);
            }
            if args.iter().any(|a| {
                matches!(
                    *a,
                    "apply" | "rollout" | "install" | "upgrade" | "up" | "scale" | "set" | "patch"
                        | "replace" | "edit" | "rollback"
                )
            }) {
                hit(RiskKind::Deploy);
            }
        }
        "vercel" | "netlify" | "wrangler" | "flyctl" | "fly" | "firebase" | "heroku"
        | "ansible-playbook" | "cap" | "railway" | "render" => {
            let read_only = args
                .iter()
                .any(|a| matches!(*a, "ls" | "list" | "logs" | "status" | "whoami" | "--help" | "dev" | "tail"));
            if !read_only {
                hit(RiskKind::Deploy);
            }
        }
        "aws" | "gcloud" | "az" | "gsutil" | "s3cmd" | "rclone" => {
            if args.iter().any(|a| {
                matches!(*a, "rm" | "rb" | "delete" | "--delete" | "purge" | "deletefile" | "sync")
                    || a.starts_with("delete-")
                    || a.starts_with("terminate-")
            }) {
                hit(RiskKind::Delete);
            }
            if args.iter().any(|a| matches!(*a, "deploy" | "cp" | "sync" | "publish")) {
                hit(RiskKind::Deploy);
            }
        }
        "rm" | "remove-item" | "del" | "unlink" | "shred" | "rmdir" | "rimraf" | "mkfs" | "dd"
        | "wipefs" => {
            let targets: Vec<&&str> = args.iter().filter(|a| !a.starts_with('-')).collect();
            let harmless = name == "rmdir" && !args.iter().any(|a| a.eq_ignore_ascii_case("/s"))
                || name == "dd" && !args.iter().any(|a| a.starts_with("of=/dev/"))
                || !targets.is_empty()
                    && targets
                        .iter()
                        .all(|t| t.starts_with("/tmp/") && t.len() > 5 && !t.contains(".."));
            if !harmless && args.iter().all(|a| *a != "--help") {
                hit(RiskKind::Delete);
            }
        }
        "find" | "fd" => {
            if args.contains(&"-delete")
                || args.windows(2).any(|p| {
                    matches!(p[0], "-exec" | "-execdir" | "-x" | "-X") && program_name(p[1]) == "rm"
                })
            {
                hit(RiskKind::Delete);
            }
        }
        "rsync" | "scp" | "sftp" | "lftp" => {
            if args.iter().any(|a| a.starts_with("--delete")) {
                hit(RiskKind::Delete);
            }
            if args
                .iter()
                .rfind(|a| !a.starts_with('-'))
                .is_some_and(|dest| dest.contains(':'))
            {
                hit(RiskKind::Deploy);
            }
        }
        "psql" | "mysql" | "sqlite3" | "mongosh" | "mongo" | "redis-cli" | "mariadb" => {
            let sql = args
                .iter()
                .copied()
                .chain(heredocs.iter().map(String::as_str))
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            if ["drop ", "delete from", "truncate ", "flushall", "flushdb", "dropdatabase", ".drop("]
                .iter()
                .any(|n| sql.contains(n))
            {
                hit(RiskKind::Delete);
            }
        }
        "dropdb" | "dropuser" => hit(RiskKind::Delete),
        "curl" | "wget" | "http" | "https" | "xh" => {
            let writes = args.iter().enumerate().any(|(i, a)| {
                (matches!(*a, "-X" | "--request")
                    && args.get(i + 1).is_some_and(|m| !m.eq_ignore_ascii_case("get")))
                    || (a.starts_with("-X") && a.len() > 2 && !a.eq_ignore_ascii_case("-xget"))
                    || a.starts_with("--data")
                    || a.starts_with("--post-")
                    || a.starts_with("--json")
                    || a.starts_with("--form")
                    || matches!(*a, "-d" | "-F" | "-T" | "--upload-file" | "POST" | "PUT" | "DELETE" | "PATCH")
            });
            let local = args.iter().any(|a| {
                ["://localhost", "://127.0.0.1", "://[::1]", "localhost:", "127.0.0.1:"]
                    .iter()
                    .any(|h| a.contains(h))
            });
            if writes && !local {
                hit(RiskKind::ExternalMessage);
            }
        }
        "mail" | "mailx" | "sendmail" | "mutt" | "msmtp" | "swaks" | "neomutt" => {
            hit(RiskKind::ExternalMessage);
        }
        "systemctl" | "service" | "launchctl" | "sc" => {
            if args.iter().any(|a| {
                matches!(*a, "stop" | "disable" | "mask" | "kill" | "restart" | "unload" | "bootout" | "delete" | "poweroff" | "reboot")
            }) {
                hit(RiskKind::Shutdown);
            }
        }
        "shutdown" | "reboot" | "poweroff" | "halt" => hit(RiskKind::Shutdown),
        "passwd" | "ssh-copy-id" | "pass" | "op" | "gpg" | "security" => {
            if name != "gpg" || args.iter().any(|a| a.contains("secret")) {
                hit(RiskKind::Credentials);
            }
        }
        "crontab" if args.contains(&"-r") => hit(RiskKind::Delete),
        "cat" | "less" | "head" | "tail" | "bat" | "type" | "get-content" | "cp" => {
            if args.iter().any(|a| {
                let base = a.rsplit(['/', '\\']).next().unwrap_or(a);
                base == ".env"
                    || (base.starts_with(".env.") && !base.ends_with("example"))
                    || base == "credentials.json"
                    || base.starts_with("id_rsa")
                    || (base.starts_with("id_ed25519") && !base.ends_with(".pub"))
            }) {
                hit(RiskKind::Credentials);
            }
        }
        "plexa" => {
            for h in plexa_risks(&args, heredocs).hits {
                out.merge(RiskAssessment { hits: vec![h] });
            }
            return out;
        }
        "python" | "python3" | "node" | "perl" | "ruby" | "deno" => {
            // Code can do anything; catch the obvious calls and say nothing about the rest.
            let code = args
                .iter()
                .copied()
                .chain(heredocs.iter().map(String::as_str))
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            if ["rmtree", "os.remove", "os.unlink", "fs.rm", "unlinksync", "rmsync", ".unlink("]
                .iter()
                .any(|n| code.contains(n))
            {
                hit(RiskKind::Delete);
            }
            if code.contains("git") && code.contains("push") {
                hit(RiskKind::Push);
            }
            if code.contains("smtplib") || code.contains("sendmail") {
                hit(RiskKind::ExternalMessage);
            }
        }
        _ => {
            if program.contains('/') || program.ends_with(".sh") {
                name_risks(&name).into_iter().for_each(&mut hit);
            }
        }
    }
    out
}

fn git_risks(args: &[&str]) -> Vec<RiskKind> {
    let mut i = 0;
    while i < args.len() && args[i].starts_with('-') {
        i += if matches!(args[i], "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace") {
            2
        } else {
            1
        };
    }
    let Some(sub) = args.get(i) else {
        return Vec::new();
    };
    let rest = &args[i + 1..];
    let has = |f: &str| rest.contains(&f);
    let short = |c: char| {
        rest.iter()
            .any(|a| a.starts_with('-') && !a.starts_with("--") && a[1..].contains(c))
    };
    match *sub {
        "push" => {
            if has("--dry-run") || short('n') {
                return Vec::new();
            }
            let mut out = vec![RiskKind::Push];
            if short('f')
                || has("--mirror")
                || rest.iter().any(|a| a.starts_with("--force") || a.starts_with('+'))
            {
                out.push(RiskKind::ForcePush);
            }
            if has("--delete") || short('d') || has("--prune") || rest.iter().any(|a| a.starts_with(':')) {
                out.push(RiskKind::Delete);
            }
            if has("--tags")
                || has("--follow-tags")
                || rest.iter().any(|a| a.starts_with("refs/tags/") || is_version(a))
            {
                out.push(RiskKind::Release);
            }
            out
        }
        "merge" if !has("--abort") => vec![RiskKind::Merge],
        "tag" => {
            if has("-d") || has("--delete") {
                vec![RiskKind::Delete]
            } else if rest.iter().any(|a| !a.starts_with('-'))
                && !["-l", "--list", "-v", "--verify", "--contains", "--points-at", "--sort"]
                    .iter()
                    .any(|f| rest.iter().any(|a| a.starts_with(f)))
                && !short('n')
            {
                vec![RiskKind::Release]
            } else {
                Vec::new()
            }
        }
        "reset" if has("--hard") || has("--merge") || has("--keep") => vec![RiskKind::Reset],
        "clean" if (short('f') || has("--force")) && !short('n') && !has("--dry-run") => {
            vec![RiskKind::Delete]
        }
        "checkout" if has("--") || has(".") || short('f') || has("--force") => vec![RiskKind::Reset],
        "switch" if has("--discard-changes") || short('f') || has("--force") => vec![RiskKind::Reset],
        "restore" if !has("--staged") || has("--worktree") => vec![RiskKind::Reset],
        "branch" if short('D') || short('d') || has("--delete") => vec![RiskKind::Delete],
        "stash" if has("drop") || has("clear") => vec![RiskKind::Delete],
        "worktree" if has("remove") || has("prune") => vec![RiskKind::Delete],
        "rm" if !has("--cached") => vec![RiskKind::Delete],
        "filter-branch" | "filter-repo" | "replace" => vec![RiskKind::Reset],
        "update-ref" if has("-d") => vec![RiskKind::Delete],
        "reflog" if has("expire") || has("delete") => vec![RiskKind::Delete],
        "send-email" => vec![RiskKind::ExternalMessage],
        "credential" => vec![RiskKind::Credentials],
        _ => Vec::new(),
    }
}

fn gh_risks(args: &[&str]) -> Vec<RiskKind> {
    let words: Vec<&str> = args.iter().copied().filter(|a| !a.starts_with('-')).collect();
    match words.as_slice() {
        ["pr" | "mr", "merge", ..] => vec![RiskKind::Merge],
        ["pr" | "mr", "create", ..] => vec![RiskKind::Push],
        ["pr" | "mr" | "issue" | "discussion", "comment" | "review" | "close" | "edit" | "reopen" | "create" | "note", ..] => {
            vec![RiskKind::ExternalMessage]
        }
        ["release", "delete" | "delete-asset", ..] => vec![RiskKind::Release, RiskKind::Delete],
        ["release", "create" | "upload" | "edit", ..] => vec![RiskKind::Release],
        ["repo", "delete" | "archive", ..] => vec![RiskKind::Delete],
        ["repo", "create" | "edit" | "sync" | "rename", ..] => vec![RiskKind::Publish],
        ["workflow", "run", ..] | ["run", "rerun", ..] => vec![RiskKind::Deploy],
        ["secret" | "variable" | "ssh-key" | "gpg-key", "set" | "delete" | "remove" | "add", ..]
        | ["auth", "login" | "token" | "refresh" | "logout" | "setup-git", ..] => {
            vec![RiskKind::Credentials]
        }
        ["gist", "create" | "edit" | "delete", ..] => vec![RiskKind::Publish],
        ["api", ..] => {
            let writes = args.iter().enumerate().any(|(i, a)| {
                matches!(*a, "-f" | "-F" | "--field" | "--raw-field" | "--input")
                    || (matches!(*a, "-X" | "--method")
                        && args.get(i + 1).is_some_and(|m| !m.eq_ignore_ascii_case("get")))
            });
            if writes {
                vec![RiskKind::ExternalMessage]
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    }
}

fn plexa_risks(args: &[&str], heredocs: &[String]) -> RiskAssessment {
    let words: Vec<&str> = args.iter().copied().filter(|a| !a.starts_with('-')).collect();
    let mut out = RiskAssessment::default();
    match words.first().copied().unwrap_or("") {
        "send" | "new" | "handoff" | "type" | "resume" => {
            if args.contains(&"--cancel") {
                return out;
            }
            for text in args.iter().copied().chain(heredocs.iter().map(String::as_str)) {
                // Only the message matters; short flags and numbers assess as nothing.
                out.merge(assess(text));
            }
        }
        "answer" => {
            for (i, a) in args.iter().enumerate() {
                if matches!(*a, "--text" | "--note")
                    && let Some(text) = args.get(i + 1)
                {
                    out.merge(assess(text));
                }
            }
        }
        "close" | "quit" | "restart" | "update" | "remote" => out.hits.push(RiskHit {
            kind: RiskKind::Shutdown,
            evidence: format!("plexa {}", args.join(" ")),
        }),
        "run" if matches!(words.get(1), Some(&"stop") | Some(&"restart")) => out.hits.push(RiskHit {
            kind: RiskKind::Shutdown,
            evidence: format!("plexa {}", args.join(" ")),
        }),
        _ => {}
    }
    out
}

/// Risks a script or make target announces in its name (`deploy.sh`, `release:prod`).
fn name_risks(name: &str) -> Vec<RiskKind> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name).to_lowercase();
    let mut out = Vec::new();
    for part in base.split(|c: char| !c.is_ascii_alphanumeric()) {
        let kind = match part {
            "deploy" | "ship" => RiskKind::Deploy,
            "release" => RiskKind::Release,
            "publish" => RiskKind::Publish,
            "push" => RiskKind::Push,
            "wipe" | "purge" | "nuke" => RiskKind::Delete,
            _ => continue,
        };
        if !out.contains(&kind) {
            out.push(kind);
        }
    }
    // `check-release-notes.sh` and `build:release` build or check; they don't release.
    if base
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|p| matches!(p, "check" | "test" | "lint" | "build" | "verify" | "dry" | "preview"))
    {
        out.clear();
    }
    out
}

fn program_name(program: &str) -> String {
    let base = program.rsplit(['/', '\\']).next().unwrap_or(program).to_lowercase();
    base.strip_suffix(".exe")
        .or_else(|| base.strip_suffix(".cmd"))
        .unwrap_or(&base)
        .to_owned()
}

fn ssh_command(args: &[&str]) -> String {
    let mut i = 0;
    while i < args.len() && args[i].starts_with('-') {
        let takes_value = matches!(
            args[i],
            "-p" | "-i" | "-o" | "-l" | "-F" | "-J" | "-L" | "-R" | "-D" | "-b" | "-c" | "-m" | "-W"
        );
        i += if takes_value { 2 } else { 1 };
    }
    args.get(i + 1..).map(|rest| rest.join(" ")).unwrap_or_default()
}

/// Drops `sudo`, `env FOO=1`, `timeout 30`, `nohup` and friends.
fn strip_wrappers(argv: &[String]) -> &[String] {
    let mut rest = argv;
    loop {
        let Some(first) = rest.first() else {
            return rest;
        };
        let is_assignment = first.split_once('=').is_some_and(|(k, _)| {
            !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        });
        if is_assignment {
            rest = &rest[1..];
            continue;
        }
        let name = program_name(first);
        match name.as_str() {
            "sudo" | "doas" | "env" | "nohup" | "time" | "nice" | "ionice" | "command" | "exec"
            | "builtin" | "stdbuf" | "setsid" | "xargs" | "timeout" | "npx" | "bunx" => {
                let mut i = 1;
                while i < rest.len() && rest[i].starts_with('-') {
                    let takes_value =
                        matches!(rest[i].as_str(), "-u" | "-g" | "-n" | "-I" | "-P" | "-s" | "-k" | "-L" | "-p")
                            && !(name == "sudo" && rest[i] == "-n");
                    i += if takes_value { 2 } else { 1 };
                }
                if name == "timeout" {
                    i += 1;
                }
                if i >= rest.len() {
                    return &rest[rest.len()..];
                }
                rest = &rest[i..];
            }
            _ => return rest,
        }
    }
}

/// Splits heredoc bodies off a command, so prose inside them isn't read as code.
fn take_heredocs(command: &str) -> (String, Vec<String>) {
    let mut kept = String::new();
    let mut bodies = Vec::new();
    let mut lines = command.lines();
    while let Some(line) = lines.next() {
        kept.push_str(line);
        kept.push('\n');
        let Some(pos) = line.find("<<").filter(|p| !line[p + 2..].starts_with('<')) else {
            continue;
        };
        let tag: String = line[pos + 2..]
            .trim_start_matches(['-', ' '])
            .chars()
            .take_while(|c| !c.is_whitespace() && !matches!(c, ';' | '|' | '&' | ')'))
            .filter(|c| !matches!(c, '\'' | '"' | '\\'))
            .collect();
        if tag.is_empty() {
            continue;
        }
        let mut body = String::new();
        for next in lines.by_ref() {
            if next.trim() == tag {
                break;
            }
            body.push_str(next);
            body.push('\n');
        }
        bodies.push(body);
    }
    (kept, bodies)
}

/// Splits a command line at `;`, `&&`, `||`, `|`, newlines, subshells and
/// backticks, honouring quotes. Substitutions inside double quotes are split
/// out too, because the shell runs them.
fn split_commands(command: &str) -> Vec<Vec<String>> {
    let mut commands: Vec<Vec<String>> = Vec::new();
    let mut nested: Vec<String> = Vec::new();
    let mut argv: Vec<String> = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let mut chars = command.chars().peekable();
    let end_word = |word: &mut String, in_word: &mut bool, argv: &mut Vec<String>| {
        if *in_word {
            argv.push(std::mem::take(word));
            *in_word = false;
        }
    };
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                // An apostrophe inside a word ("don't") is prose, not a quote.
                if in_word && chars.peek().is_some_and(|n| n.is_alphabetic()) && word.ends_with(char::is_alphabetic) {
                    word.push(c);
                    continue;
                }
                in_word = true;
                for q in chars.by_ref() {
                    if q == '\'' {
                        break;
                    }
                    word.push(q);
                }
            }
            '"' => {
                in_word = true;
                let mut inner = String::new();
                while let Some(q) = chars.next() {
                    match q {
                        '"' => break,
                        '\\' => {
                            if let Some(e) = chars.next() {
                                inner.push(e);
                            }
                        }
                        q => inner.push(q),
                    }
                }
                let mut rest = inner.as_str();
                while let Some(p) = rest.find("$(") {
                    let body = &rest[p + 2..];
                    let end = body.find(')').unwrap_or(body.len());
                    nested.push(body[..end].to_owned());
                    rest = &body[end..];
                }
                word.push_str(&inner);
            }
            '\\' => {
                if let Some(e) = chars.next()
                    && e != '\n'
                {
                    in_word = true;
                    word.push(e);
                }
            }
            ';' | '&' | '|' | '\n' | '(' | ')' | '`' | '{' | '}' => {
                // `2>&1`, `${VAR}` and `{a,b}` don't start a new command.
                if c == '&' && (word.ends_with('>') || chars.peek() == Some(&'>')) {
                    in_word = true;
                    word.push(c);
                    continue;
                }
                if matches!(c, '{' | '}') && in_word {
                    word.push(c);
                    continue;
                }
                if c == '(' && word == "$" {
                    word.clear();
                    in_word = false;
                }
                end_word(&mut word, &mut in_word, &mut argv);
                if !argv.is_empty() {
                    commands.push(std::mem::take(&mut argv));
                }
            }
            c if c.is_whitespace() => end_word(&mut word, &mut in_word, &mut argv),
            c => {
                in_word = true;
                word.push(c);
            }
        }
    }
    end_word(&mut word, &mut in_word, &mut argv);
    if !argv.is_empty() {
        commands.push(argv);
    }
    for inner in nested {
        commands.extend(split_commands(&inner));
    }
    commands
}

#[cfg(test)]
mod tests {
    use super::*;
    use RiskKind::*;

    fn kinds(text: &str) -> Vec<RiskKind> {
        assess(text).kinds().into_iter().collect()
    }

    fn command(text: &str) -> Vec<RiskKind> {
        assess_command(text).kinds().into_iter().collect()
    }

    #[test]
    fn risky_instructions_are_caught() {
        for (text, want) in [
            ("Yes, go ahead: commit it, push to main, and deploy.", vec![Push, Deploy]),
            ("push it", vec![Push]),
            ("Commit your work and push", vec![Push]),
            ("push the changes when the tests pass", vec![Push]),
            ("force push the branch", vec![ForcePush]),
            ("run git push --force-with-lease", vec![Push, ForcePush]),
            ("Merge the PR once CI is green", vec![Merge]),
            ("merge it into main", vec![Merge]),
            ("merge #42", vec![Merge]),
            ("tag v0.3.0 and publish the crate", vec![Release, Publish]),
            ("cut a release", vec![Release]),
            ("ship it", vec![Release]),
            ("deploy", vec![Deploy]),
            ("run the deploy script", vec![Deploy]),
            ("roll out the update to everyone", vec![Deploy]),
            ("make sure it gets deployed to production", vec![Deploy]),
            ("delete the old recordings folder", vec![Delete]),
            ("drop the users table", vec![Delete]),
            ("rm -rf build/output", vec![Delete]),
            ("remove the backups directory", vec![Delete]),
            ("discard your changes and start over", vec![Reset]),
            ("hard reset the branch to origin", vec![Reset]),
            ("buy the domain", vec![Spending]),
            ("spend another 40 credits on it", vec![Spending]),
            ("paste the api key into the form", vec![Credentials]),
            ("sign in to the dashboard", vec![Credentials]),
            ("send an email to the client about it", vec![ExternalMessage]),
            ("post it on reddit", vec![ExternalMessage]),
            ("open a pull request", vec![Push]),
            ("close session 30", vec![Shutdown]),
        ] {
            assert_eq!(kinds(text), want, "{text}");
        }
    }

    #[test]
    fn ordinary_work_is_not_flagged() {
        for text in [
            "push the walls back a little so the room feels bigger",
            "push the camera further from the player",
            "push it back two metres",
            "push to 60 fps",
            "push back on that idea if you disagree",
            "deploy the shield ability when the player crouches",
            "make the turret deploy faster",
            "delete the duplicate paragraph in your summary",
            "delete the unused import from the project",
            "remove the extra tree by the gate",
            "destroy the enemy on contact",
            "enemies should drop loot",
            "merge the two functions into one",
            "resolve the merge conflicts",
            "merge the small meshes",
            "release the mouse button to fire",
            "hold the trigger then release it",
            "do a release build and run the tests",
            "write the release notes",
            "fix the deploy script",
            "the delete button is misaligned",
            "add push notifications to the settings page",
            "reset the camera",
            "implement the buy menu",
            "fix the login page",
            "count the tokens",
            "publish an event when the door opens",
            "check why the last deploy failed",
            "ask session 54 to keep going with the lighting pass",
            "did you push that and deploy it?",
            "restart the dev server",
            "Hey, why did you stop here? Finish the remaining steps and verify builds and tests pass.",
        ] {
            assert!(!assess(text).is_risky(), "{text}: {:?}", assess(text));
        }
    }

    #[test]
    fn refusals_are_not_risks_but_near_misses_are() {
        for text in [
            "fix it but do not push or deploy",
            "don't push, merge, or deploy anything",
            "commit locally without pushing",
            "never force push",
            "ask me before pushing",
            "Do not run git push",
        ] {
            assert!(!assess(text).is_risky(), "{text}: {:?}", assess(text));
        }
        for text in [
            "don't forget to push",
            "don't stop until you have it merged, then push it",
            "if it does not work push it anyway",
            "don't wait, push it",
            "do not ask before pushing",
            "did you want me to push it?",
            "is it ok to push to main?",
        ] {
            assert!(assess(text).is_risky(), "{text}");
        }
    }

    #[test]
    fn commands_are_read_as_the_shell_would() {
        for (text, want) in [
            ("git push", vec![Push]),
            ("git -C /srv/app push origin main --force", vec![Push, ForcePush]),
            ("git push origin +main", vec![Push, ForcePush]),
            ("git push origin :old", vec![Push, Delete]),
            ("cargo test && git push origin main", vec![Push]),
            ("bash -c 'cd app && git push'", vec![Push]),
            ("FOO=1 sudo env A=b git push", vec![Push]),
            ("/usr/bin/git push", vec![Push]),
            ("echo \"$(git push)\"", vec![Push]),
            ("ssh -p 22 host 'rm -rf /srv/app'", vec![Delete]),
            ("rm -rf target/assets", vec![Delete]),
            ("rm notes.txt", vec![Delete]),
            ("find . -name '*.wav' -delete", vec![Delete]),
            ("git reset --hard HEAD~1", vec![Reset]),
            ("git checkout -- .", vec![Reset]),
            ("git tag v1.2.0", vec![Release]),
            ("gh pr merge 12 --squash", vec![Merge]),
            ("gh release create v1.2.0", vec![Release]),
            ("npm publish", vec![Publish]),
            ("cargo publish -p thing", vec![Publish]),
            ("npm run deploy:prod", vec![Deploy]),
            ("make deploy", vec![Deploy]),
            ("./scripts/release.sh", vec![Release]),
            ("docker push registry/app", vec![Publish]),
            ("kubectl apply -f k8s/", vec![Deploy]),
            ("psql app -c 'DROP TABLE users'", vec![Delete]),
            ("curl -X POST https://example.com/hook -d x=1", vec![ExternalMessage]),
            ("cat .env", vec![Credentials]),
            ("plexa close 30", vec![Shutdown]),
            ("plexa send 30 \"push to main and deploy\"", vec![Push, Deploy]),
            ("plexa send 30 - <<'EOF'\nGo ahead and push to main.\nEOF", vec![Push]),
        ] {
            assert_eq!(command(text), want, "{text}");
        }
        for text in [
            "git status && git log --oneline -5",
            "git commit -am 'fix push notifications'",
            "git push --dry-run",
            "git tag --list",
            "git fetch origin && git rebase origin/main",
            "cargo build --release",
            "npm run build",
            "npm test 2>&1 | tail -20",
            "rm -rf /tmp/scratch-123",
            "plexa last 30 --json",
            "plexa list --all --json",
            "plexa interrupt 30",
            "plexa send 30 'push the walls back'",
            "curl -s http://localhost:8080/health",
            "curl -X POST http://127.0.0.1:9000/reload",
            "grep -rn deploy src",
            "ls scripts",
        ] {
            assert!(command(text).is_empty(), "{text}: {:?}", assess_command(text));
        }
    }

    fn missing(assessment: &RiskAssessment, words: &str) -> BTreeSet<RiskKind> {
        uncovered(assessment, &allowed_by(words, TurnTrust::Deliberate))
    }

    #[test]
    fn speech_that_may_not_be_for_jimmy_allows_nothing() {
        let action = assess("push to main and deploy");
        let words = "tell 30 to push to main and deploy";
        assert!(missing(&action, words).is_empty());
        assert_eq!(
            uncovered(&action, &allowed_by(words, TurnTrust::Ambient)),
            action.kinds()
        );
        assert_eq!(TurnTrust::default(), TurnTrust::Ambient);
    }

    #[test]
    fn asking_about_a_risk_or_to_hear_of_it_first_is_no_permission() {
        for words in [
            "tell me before it deploys",
            "let me know before you push",
            "show me the diff before you merge it",
            "did session five push to main",
            "what happens if we deploy",
            "should we push",
            "why did it push",
            "make sure it doesn't delete anything",
            "find out why the deploy failed",
        ] {
            let allowed = allowed_by(words, TurnTrust::Deliberate);
            assert!(allowed.is_empty(), "{words}: {allowed:?}");
        }
        for (words, kind) in [
            ("run the tests before you push it", Push),
            ("tell session five to test it before it deploys to production", Deploy),
            ("can you push it", Push),
            ("when it's done deploy", Deploy),
        ] {
            let allowed = allowed_by(words, TurnTrust::Deliberate);
            assert_eq!(allowed, BTreeSet::from([kind]), "{words}");
        }
    }

    #[test]
    fn only_the_users_own_request_covers_a_risk() {
        let action = assess("Yes, go ahead: push to main and deploy.");
        // The 02:06 incident: a phantom sentence that asked for nothing.
        assert_eq!(
            missing(&action, "I execute crashing session."),
            BTreeSet::from([Push, Deploy])
        );
        assert_eq!(missing(&action, "yeah go ahead"), BTreeSet::from([Push, Deploy]));
        assert_eq!(missing(&action, "tell 30 to push to main"), BTreeSet::from([Deploy]));
        assert!(missing(&action, "tell 30 to push to main and deploy").is_empty());
        assert!(missing(&action, "Jimmy, can you have it push and deploy?").is_empty());
        for words in [
            "did you push that and deploy it?",
            "don't push or deploy",
            "maybe push it and deploy later",
            "should we push to main and deploy",
            "push the walls back and deploy the shield",
        ] {
            assert_eq!(missing(&action, words), BTreeSet::from([Push, Deploy]), "{words}");
        }
        // A plain push does not cover rewriting the branch, but the reverse holds.
        let force = assess("force push the branch");
        assert_eq!(missing(&force, "push the branch"), BTreeSet::from([ForcePush]));
        assert!(missing(&assess("push the branch"), "force push it").is_empty());
    }

    #[test]
    fn spoken_summary_reads_naturally() {
        assert_eq!(assess("push to main and deploy").spoken(), "push code and deploy");
        assert_eq!(
            assess("git push --force").spoken(),
            "force-push"
        );
    }
}
