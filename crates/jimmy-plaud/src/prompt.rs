//! What a session is asking right now, in full.
//!
//! Whoever judges a prompt has to see the whole command, edit list or plan, and
//! "Plexa didn't answer in time" must never be mistaken for "nothing is being
//! asked".
use crate::risk::{self, RiskAssessment};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Longest prompt handed to a model. Real commands and plans fit; a plan longer
/// than this is cut with a visible note.
const MAX_JUDGED_CHARS: usize = 12_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingPrompt {
    /// Plexa answered: this session isn't asking anything.
    None,
    /// Plexa didn't answer, or answered something unreadable. The session may
    /// well be waiting, so nothing may be dropped or approved on this basis.
    Unknown(String),
    Asking(PromptDetails),
}

impl PendingPrompt {
    pub fn details(&self) -> Option<&PromptDetails> {
        match self {
            Self::Asking(details) => Some(details),
            _ => None,
        }
    }

    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Reads `plexa answer N --json`.
    pub fn parse(success: bool, stdout: &str, stderr: &str) -> Self {
        let json = |text: &str| serde_json::from_str::<Value>(text.trim()).ok();
        if let Some(value) = json(stdout)
            && value.get("error").is_none()
            && success
        {
            return match PromptDetails::from_json(&value) {
                Some(details) => Self::Asking(details),
                None => Self::Unknown("Plexa's prompt had nothing readable in it".into()),
            };
        }
        let message = [stderr, stdout]
            .into_iter()
            .find_map(|text| {
                json(text).and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
            })
            .unwrap_or_else(|| format!("{} {}", stderr.trim(), stdout.trim()).trim().to_owned());
        if message.to_ascii_lowercase().contains("isn't asking for input") {
            Self::None
        } else if message.is_empty() {
            Self::Unknown("Plexa gave no answer".into())
        } else {
            Self::Unknown(message)
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptOption {
    pub label: String,
    #[serde(default)]
    pub description: Option<String>,
    /// Plexa's reading of what the option does: `Allow`, `AllowAlways`, `Deny`,
    /// `DenyWithNote` or `Answer`.
    #[serde(default)]
    pub role: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptQuestion {
    pub text: String,
    pub options: Vec<PromptOption>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptDetails {
    /// Plexa's ID, new each time a prompt appears.
    pub id: Option<u64>,
    pub kind: Option<String>,
    pub title: String,
    /// The shell command it wants to run.
    pub command: Option<String>,
    pub reason: Option<String>,
    /// Files it wants to change.
    pub paths: Vec<String>,
    /// Its plan, or anything else it said about what it asks.
    pub text: Option<String>,
    pub questions: Vec<PromptQuestion>,
}

impl PromptDetails {
    /// Accepts both shapes Plexa uses: the full prompt from `plexa answer`
    /// (`subject: {"Command": {...}}`) and the flat one in `session.needs_you`.
    pub fn from_json(v: &Value) -> Option<Self> {
        let text_of = |v: &Value| {
            v.as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        let mut subject = &v["subject"];
        for tag in ["Command", "Edit", "Plan", "Text", "command", "edit", "plan", "text"] {
            if subject[tag].is_object() {
                subject = &subject[tag];
                break;
            }
        }
        let options_of = |v: &Value| -> Vec<PromptOption> {
            v.as_array()
                .into_iter()
                .flatten()
                .filter_map(|o| {
                    Some(PromptOption {
                        label: text_of(o).or_else(|| text_of(&o["label"]))?,
                        description: text_of(&o["description"]),
                        role: text_of(&o["role"]),
                    })
                })
                .collect()
        };
        let mut questions: Vec<PromptQuestion> = v["questions"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|q| PromptQuestion {
                text: text_of(&q["text"]).or_else(|| text_of(&q["question"])).unwrap_or_default(),
                options: options_of(&q["options"]),
            })
            .filter(|q| !q.text.is_empty() || !q.options.is_empty())
            .collect();
        let flat = options_of(&v["options"]);
        if questions.is_empty() && !flat.is_empty() {
            questions.push(PromptQuestion {
                text: String::new(),
                options: flat,
            });
        }
        let details = Self {
            id: v["id"].as_u64(),
            kind: text_of(&v["kind"]).map(|k| k.to_ascii_lowercase()),
            title: text_of(&v["title"]).unwrap_or_default(),
            command: text_of(&subject["command"]),
            reason: text_of(&subject["reason"]),
            paths: subject["paths"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(text_of)
                .collect(),
            text: text_of(&subject["text"]),
            questions,
        };
        (!details.title.is_empty() || !details.questions.is_empty() || details.command.is_some())
            .then_some(details)
    }

    /// Everything the session asks, for whoever decides.
    pub fn full_text(&self) -> String {
        let mut parts = Vec::new();
        if let Some(kind) = &self.kind {
            parts.push(format!("Kind: {kind}"));
        }
        if !self.title.is_empty() {
            parts.push(self.title.clone());
        }
        if let Some(command) = &self.command {
            parts.push(format!("Command: {command}"));
        }
        if let Some(reason) = &self.reason {
            parts.push(format!("Reason given: {reason}"));
        }
        if !self.paths.is_empty() {
            parts.push(format!("Files: {}", self.paths.join(", ")));
        }
        if let Some(text) = &self.text {
            parts.push(text.clone());
        }
        for (i, q) in self.questions.iter().enumerate() {
            if !q.text.is_empty() && q.text != self.title {
                parts.push(q.text.clone());
            }
            if q.options.is_empty() {
                continue;
            }
            let header = if self.questions.len() > 1 {
                format!("Options for question {}:", i + 1)
            } else {
                "Options:".into()
            };
            let lines: Vec<String> = q
                .options
                .iter()
                .enumerate()
                .map(|(n, o)| match &o.description {
                    Some(d) => format!("{}. {} ({d})", n + 1, o.label),
                    None => format!("{}. {}", n + 1, o.label),
                })
                .collect();
            parts.push(format!("{header}\n{}", lines.join("\n")));
        }
        let full = parts.join("\n");
        if full.chars().count() <= MAX_JUDGED_CHARS {
            return full;
        }
        let kept: String = full.chars().take(MAX_JUDGED_CHARS).collect();
        format!("{kept}\n[cut: this prompt is longer than Jimmy can show; do not approve it unseen]")
    }

    /// The prompt was too long for a judge to see all of it.
    pub fn is_cut(&self) -> bool {
        self.full_text().contains("[cut: this prompt is longer")
    }

    /// One line for speech and lists.
    pub fn headline(&self) -> String {
        let what = match (&self.command, self.paths.as_slice()) {
            (Some(command), _) => {
                format!("run {}", command.split_whitespace().collect::<Vec<_>>().join(" "))
            }
            (None, [one]) => format!("change {one}"),
            (None, [_, ..]) => format!("change {} files", self.paths.len()),
            _ if !self.title.is_empty() => self.title.clone(),
            _ => self.questions.first().map(|q| q.text.clone()).unwrap_or_default(),
        };
        let mut short: String = what.chars().take(140).collect();
        if short.len() < what.len() {
            short.push_str("...");
        }
        short
    }

    pub fn option(&self, number: u32) -> Option<&PromptOption> {
        let index = usize::try_from(number).ok()?.checked_sub(1)?;
        self.questions.first()?.options.get(index)
    }

    /// What approving this prompt would let happen. The command is read as a
    /// shell command; the rest as prose. Turning a prompt down is never risky.
    pub fn risk_of(&self, option: Option<u32>, text: Option<&str>) -> RiskAssessment {
        let typed = text.map(risk::assess).unwrap_or_default();
        let picked = option.and_then(|n| self.option(n));
        if text.is_none()
            && let Some(role) = picked.and_then(|o| o.role.as_deref())
            && role.starts_with("Deny")
        {
            return RiskAssessment::default();
        }
        let mut out = typed;
        if let Some(command) = &self.command {
            out.merge(risk::assess_command(command));
        }
        for prose in [Some(self.title.as_str()), self.text.as_deref()].into_iter().flatten() {
            out.merge(risk::assess(prose));
            // "Allow Bash: rm -rf data/" puts the command in the title.
            if let Some((_, rest)) = prose.lines().next().unwrap_or("").split_once(": ") {
                out.merge(risk::assess_command(rest.trim_end_matches('?')));
            }
        }
        for q in &self.questions {
            out.merge(risk::assess(&q.text));
        }
        if let Some(option) = picked {
            out.merge(risk::assess(&option.label));
            if let Some(d) = &option.description {
                out.merge(risk::assess(d));
            }
        }
        out
    }

    /// Both describe the same prompt on screen. IDs decide when present.
    pub fn same_prompt(&self, other: &Self) -> bool {
        match (self.id, other.id) {
            (Some(a), Some(b)) => a == b && self.command == other.command,
            _ => self.full_text() == other.full_text(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::risk::RiskKind;
    use serde_json::json;

    fn command_prompt(command: &str) -> Value {
        json!({
            "id": 7, "kind": "Approval", "title": "Run a command",
            "subject": {"Command": {"command": command, "reason": "Needed for the release"}},
            "questions": [{"header": null, "text": "Do you want to proceed?", "multi": false, "options": [
                {"label": "Yes", "description": null, "role": "Allow"},
                {"label": "Yes, and don't ask again", "description": null, "role": "AllowAlways"},
                {"label": "No", "description": null, "role": "Deny"}
            ], "cursor": 0, "checked": [], "typed": null}],
            "current": 0, "blocking": true, "expires": null, "busy": null
        })
    }

    #[test]
    fn a_timeout_or_failure_is_not_no_prompt() {
        let none = r#"{"error":{"code":"impossible","message":"This session isn't asking for input."}}"#;
        assert_eq!(PendingPrompt::parse(false, "", none), PendingPrompt::None);
        assert_eq!(
            PendingPrompt::parse(false, "", "This session isn't asking for input."),
            PendingPrompt::None
        );
        for (ok, out, err) in [
            (false, "", "Plexa didn't answer in time."),
            (true, "not json", ""),
            (false, "", ""),
            (true, "{}", ""),
        ] {
            assert!(
                matches!(PendingPrompt::parse(ok, out, err), PendingPrompt::Unknown(_)),
                "{ok} {out} {err}"
            );
        }
    }

    #[test]
    fn the_whole_command_reaches_the_judge() {
        let long = format!("cargo test {} && git push origin main", "--package some-crate ".repeat(60));
        let prompt = PendingPrompt::parse(true, &command_prompt(&long).to_string(), "");
        let details = prompt.details().unwrap();
        let full = details.full_text();
        assert!(full.contains("git push origin main"), "{full}");
        assert!(full.contains("2. Yes, and don't ask again"));
        assert!(!details.is_cut());
        assert_eq!(
            details.risk_of(Some(1), None).kinds().into_iter().collect::<Vec<_>>(),
            vec![RiskKind::Push]
        );
        // Saying no is always allowed.
        assert!(!details.risk_of(Some(3), None).is_risky());
    }

    #[test]
    fn plans_edits_and_event_payloads_are_read_too() {
        let plan = json!({
            "id": 1, "kind": "Plan", "title": "Ready to code?",
            "subject": {"Plan": {"text": "1. Fix the bug\n2. Push to main and deploy"}},
            "questions": [{"text": "Go ahead?", "options": [{"label": "Yes", "role": "Allow"}]}]
        });
        let details = PromptDetails::from_json(&plan).unwrap();
        assert!(details.full_text().contains("Push to main and deploy"));
        assert!(details.risk_of(Some(1), None).is_risky());

        let edit = json!({"id": 2, "kind": "approval", "title": "Edit files",
            "subject": {"paths": ["src/a.rs", "src/b.rs"]}, "options": ["Yes", "No"]});
        let details = PromptDetails::from_json(&edit).unwrap();
        assert!(details.full_text().contains("src/a.rs, src/b.rs"));
        assert_eq!(details.option(2).unwrap().label, "No");
        assert_eq!(details.option(0), None);
        assert!(!details.risk_of(Some(1), None).is_risky());

        let titled = json!({"title": "Allow Bash: git push --force origin main?", "options": []});
        let details = PromptDetails::from_json(&titled).unwrap();
        assert!(details.risk_of(Some(1), None).kinds().contains(&RiskKind::ForcePush));
    }

    #[test]
    fn oversized_plans_say_they_were_cut() {
        let plan = json!({"title": "Plan", "subject": {"Plan": {"text": "step ".repeat(4_000)}}});
        assert!(PromptDetails::from_json(&plan).unwrap().is_cut());
    }
}
