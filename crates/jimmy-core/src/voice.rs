//! What the engine knows about who is talking and why a turn began.
use jimmy_proto::{Transcript, Turn};
use std::fmt;

/// Whose voice a stretch of audio is.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum Speaker {
    /// The person who uses Jimmy, with how closely the voice matched.
    User(f32),
    /// Somebody else, a television, or Jimmy itself.
    Other(f32),
    /// Too short, too unclear, or no voice has been learned yet.
    #[default]
    Unsure,
}

impl Speaker {
    pub fn is_user(self) -> bool {
        matches!(self, Self::User(_))
    }

    pub fn is_other(self) -> bool {
        matches!(self, Self::Other(_))
    }
}

/// Recognizes the voice of the person who uses Jimmy.
pub trait VoiceMatch {
    /// Judges 16 kHz mono speech.
    fn identify(&mut self, audio: &[i16]) -> Speaker;

    /// Whether the user's voice has been learned, so that it can be told apart.
    fn knows_user(&self) -> bool {
        true
    }

    /// Offers speech that was surely meant for Jimmy, to learn the voice from.
    fn learn(&mut self, _audio: &[i16]) {}
}

/// What made a turn begin.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TurnSource {
    /// The full wake phrase.
    Wake,
    /// The name alone, over Jimmy's speech or right after it spoke up.
    Name,
    /// "Stop", "hold on" and the like over Jimmy's speech.
    Stop,
    PushToTalk,
    /// Speech right after a reply, without any of the above.
    #[default]
    FollowUp,
}

/// Where a finished turn came from. Hosts use it to decide how far to trust
/// the words, for instance before acting on an approval.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TurnInfo {
    pub turn: Turn,
    pub source: TurnSource,
    pub speaker: Speaker,
    /// The turn ran into the length limit, so it may hold background sound.
    pub capped: bool,
}

impl TurnInfo {
    /// Whether the person addressed Jimmy on purpose: push-to-talk, or by
    /// name in a voice that is not known to be someone else's.
    pub fn deliberate(&self) -> bool {
        !self.capped
            && match self.source {
                TurnSource::PushToTalk => true,
                TurnSource::Wake | TurnSource::Name => !self.speaker.is_other(),
                TurnSource::Stop | TurnSource::FollowUp => self.speaker.is_user(),
            }
    }
}

/// Something the engine decided about what it heard. Hosts log these, so that
/// "it did not wake" and "it cut itself off" can be looked up afterwards.
#[derive(Debug, Clone, PartialEq)]
pub enum Note {
    /// Jimmy stopped talking because of what it heard.
    Interrupted { by: &'static str, heard: String },
    /// The name was heard but did not count as a call.
    NotCalled { why: &'static str, heard: String },
    /// Speech in an open turn was dropped.
    Ignored { why: &'static str, heard: String },
    /// The turn was ended early.
    Ended { why: &'static str },
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Interrupted { by, heard } => write!(f, "interrupted by {by}: \"{heard}\""),
            Self::NotCalled { why, heard } => write!(f, "did not wake ({why}): \"{heard}\""),
            Self::Ignored { why, heard } => write!(f, "ignored ({why}): \"{heard}\""),
            Self::Ended { why } => write!(f, "ended the turn ({why})"),
        }
    }
}

/// Keeps a note to one readable line.
pub(crate) fn excerpt(transcript: &Transcript) -> String {
    const LIMIT: usize = 120;
    let text = transcript.text.trim();
    match text.char_indices().nth(LIMIT) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_owned(),
    }
}
