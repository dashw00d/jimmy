//! Persistent, streaming CLI text-chat mode (`jimmy chat` / `jimmy cli`) with
//! full live Plexa context on every turn (sessions, live terminal dossier,
//! unresolved go-aheads, recent action log, and watchdog state).
use crate::{
    plaud::{load_assistant_prefs, resolve_vault},
    print_json,
};
use anyhow::Result;
use clap::Args;
use jimmy_plaud::{
    BackendKind, BackendRole, BackendSpec, CHAT_OPERATOR_INSTRUCTIONS, CliPlexaClient,
    DEFAULT_OPERATOR_MODEL, DEFAULT_STALE_HOURS, DetectedBackend, DetectedEnvironment,
    MissingCliBackend, OperatorBackend, OperatorConfig, PlexaClient, PlexaOperator,
    STANDALONE_CHAT_INSTRUCTIONS, StreamCallbacks, WatchdogConfig, build_operator_backend,
    format_filtered_session_index_now,
};
use std::{
    cell::Cell,
    io::{self, BufRead, IsTerminal, Read, Write},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

#[derive(Args, Debug, Clone)]
pub struct ChatArgs {
    /// Optional one-shot message to send immediately (omit to start an interactive persistent chat).
    pub prompt: Vec<String>,
    /// Assistant CLI backend (`auto`, `agy`, `claude`, `codex`, `opencode`).
    #[arg(long, env = "JIMMY_BACKEND")]
    pub backend: Option<String>,
    /// Assistant model (defaults to your saved Jimmy preference or backend default).
    #[arg(long, alias = "router-model", env = "JIMMY_ROUTER_MODEL")]
    pub model: Option<String>,
    /// Hide inactive sessions older than this many hours from each turn snapshot (0 = show all).
    #[arg(long, env = "JIMMY_STALE_HOURS", default_value_t = DEFAULT_STALE_HOURS)]
    pub stale_hours: u64,
    /// Allow read-only Plexa queries while preventing any mutating commands.
    #[arg(long)]
    pub dry_run: bool,
    /// Also save each typed prompt as a Markdown/JSON note in the Plaud vault (action-log is always updated).
    #[arg(long)]
    pub save_notes: bool,
    /// Rotate the underlying persistent CLI backend after this many turns.
    #[arg(long, default_value_t = 24)]
    pub max_turns: u32,
    /// Directory storing Jimmy's action log, unresolved tracker, watchdog state, and notes.
    #[arg(long, env = "JIMMY_NOTES_DIR")]
    pub notes_dir: Option<PathBuf>,
    /// Optional extra custom instructions file (defaults to ~/.config/jimmy/operator.md if present).
    #[arg(long, env = "JIMMY_OPERATOR_INSTRUCTIONS")]
    pub instructions_file: Option<PathBuf>,
}

pub struct ChatOperatorBundle {
    pub op: PlexaOperator<CliPlexaClient, Box<dyn OperatorBackend>>,
    pub backend: Option<DetectedBackend>,
    pub model: String,
    pub plexa_bin: String,
    pub plexa_enabled: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn build_chat_operator(
    explicit_backend: Option<&str>,
    explicit_model: Option<String>,
    config_model: Option<String>,
    notes_dir: Option<PathBuf>,
    config_notes_dir: Option<PathBuf>,
    instructions_file: Option<PathBuf>,
    stale_hours: u64,
    dry_run: bool,
    max_turns: u32,
    cwd_name: &str,
) -> Result<ChatOperatorBundle> {
    let vault = resolve_vault(notes_dir, config_notes_dir)?;
    let detected = DetectedEnvironment::probe();
    let saved = load_assistant_prefs();
    let parsed_backend = explicit_backend
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .map(|raw| {
            BackendKind::parse(raw).ok_or_else(|| {
                anyhow::anyhow!(
                    "Unknown --backend \"{raw}\" (expected: auto, agy, claude, codex, or opencode)"
                )
            })
        })
        .transpose()?;
    let chosen = detected.choose_backend(parsed_backend.or(saved.backend));
    let plexa_enabled = detected.has_plexa();
    let plexa_bin = detected
        .plexa_bin
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "plexa".into());
    let explicit_m = explicit_model
        .or(config_model)
        .filter(|s| !s.trim().is_empty());
    let saved_m = if chosen.as_ref().map(|b| b.kind) == saved.backend {
        saved.model.filter(|s| !s.trim().is_empty())
    } else {
        None
    };
    let model = explicit_m.or(saved_m).unwrap_or_else(|| {
        chosen
            .as_ref()
            .map(|b| b.kind.default_model().to_owned())
            .unwrap_or_else(|| DEFAULT_OPERATOR_MODEL.to_owned())
    });
    let cfg = OperatorConfig {
        model: model.clone(),
        plexa_bin: plexa_bin.clone(),
        plexa_enabled,
        dry_run,
        max_turns_per_process: max_turns.max(1),
        turn_timeout: Duration::from_secs(180),
        stale_hours,
        custom_instructions_file: instructions_file.clone(),
        ..OperatorConfig::default()
    };
    let backend: Box<dyn OperatorBackend> = match &chosen {
        Some(det) => build_operator_backend(BackendSpec {
            kind: det.kind,
            program: det.program.clone(),
            model: model.clone(),
            notes_dir: vault.root().to_path_buf(),
            cwd_name: cwd_name.to_owned(),
            system_instructions: if plexa_enabled {
                CHAT_OPERATOR_INSTRUCTIONS.to_owned()
            } else {
                STANDALONE_CHAT_INSTRUCTIONS.to_owned()
            },
            custom_instructions_file: instructions_file,
            max_turns: cfg.max_turns_per_process,
            timeout: cfg.turn_timeout,
            role: BackendRole::Action,
        }),
        None => Box::new(MissingCliBackend::new(
            "No AI CLI detected (install Claude Code, Codex, OpenCode, or Agy).",
        )),
    };
    let op = PlexaOperator::new(vault, CliPlexaClient::new(plexa_bin.clone()), backend, cfg);
    Ok(ChatOperatorBundle {
        op,
        backend: chosen,
        model,
        plexa_bin,
        plexa_enabled,
    })
}

pub fn run(
    args: ChatArgs,
    config_notes_dir: Option<PathBuf>,
    config_model: Option<String>,
    json: bool,
) -> Result<()> {
    let mut bundle = build_chat_operator(
        args.backend.as_deref(),
        args.model,
        config_model,
        args.notes_dir,
        config_notes_dir,
        args.instructions_file,
        args.stale_hours,
        args.dry_run,
        args.max_turns,
        ".chat-cwd",
    )?;

    // One-shot mode: positional prompt OR piped stdin.
    let one_shot = if !args.prompt.is_empty() {
        Some(args.prompt.join(" "))
    } else if !io::stdin().is_terminal() {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        let trimmed = buf.trim().to_owned();
        (!trimmed.is_empty()).then_some(trimmed)
    } else {
        None
    };

    if let Some(message) = one_shot {
        let cancel = Arc::new(AtomicBool::new(false));
        let sig_cancel = cancel.clone();
        let _ = ctrlc::set_handler(move || {
            sig_cancel.store(true, Ordering::Release);
        });
        let streamed_any = Cell::new(false);
        let outcome = bundle.op.handle_chat_turn(
            &message,
            args.save_notes,
            &cancel,
            StreamCallbacks {
                on_delta: &mut |delta| {
                    if !json {
                        print!("{delta}");
                        let _ = io::stdout().flush();
                        streamed_any.set(true);
                    }
                },
                on_tool: &mut |tool| {
                    if !json {
                        if streamed_any.replace(false) {
                            println!();
                        }
                        eprintln!("\x1b[2m  ▸ {tool}\x1b[0m");
                    }
                },
            },
        )?;
        if json {
            print_json(&outcome)?;
        } else {
            if !streamed_any.get() && !outcome.spoken_reply.is_empty() {
                print!("{}", outcome.spoken_reply);
            }
            println!();
        }
        return Ok(());
    }

    // Interactive persistent terminal chat loop.
    let in_turn = Arc::new(AtomicBool::new(false));
    let turn_cancel = Arc::new(AtomicBool::new(false));
    let sig_in_turn = in_turn.clone();
    let sig_cancel = turn_cancel.clone();
    let _ = ctrlc::set_handler(move || {
        if sig_in_turn.load(Ordering::Acquire) {
            sig_cancel.store(true, Ordering::Release);
            eprintln!("\n\x1b[33m(cancelling turn...)\x1b[0m");
        } else {
            eprintln!();
            std::process::exit(0);
        }
    });

    let backend_label = bundle
        .backend
        .as_ref()
        .map(|b| b.kind.display_name())
        .unwrap_or("No AI CLI");
    let model_disp = if bundle.model.is_empty() {
        "default"
    } else {
        bundle.model.as_str()
    };
    let dry_tag = if bundle.op.dry_run() {
        " · DRY-RUN"
    } else {
        ""
    };
    let (sess_summary, unresolved_count) = live_header_counts(&bundle.op);
    eprintln!(
        "\x1b[1mJimmy CLI Chat\x1b[0m · {backend_label} ({model_disp}){dry_tag} · {sess_summary} · Unresolved: {unresolved_count}"
    );
    eprintln!(
        "\x1b[2mFull live Plexa context is injected on every turn. Type /help for commands, Ctrl+C to cancel a turn, Ctrl+D or /exit to quit.\x1b[0m"
    );
    if let Err(err) = bundle.op.warm_up() {
        eprintln!("\x1b[33m(backend warm-up deferred: {err:#})\x1b[0m");
    }

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    loop {
        print!("\n\x1b[1;36myou>\x1b[0m ");
        let _ = io::stdout().flush();
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            println!();
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if let Some(should_exit) = handle_slash_command(input, &mut bundle.op, &turn_cancel)? {
            if should_exit {
                break;
            }
            continue;
        }

        turn_cancel.store(false, Ordering::Release);
        in_turn.store(true, Ordering::Release);
        let streamed_any = Cell::new(false);
        let res = bundle.op.handle_chat_turn(
            input,
            args.save_notes,
            &turn_cancel,
            StreamCallbacks {
                on_delta: &mut |delta| {
                    if !streamed_any.replace(true) {
                        print!("\x1b[1;32mjimmy>\x1b[0m ");
                    }
                    print!("{delta}");
                    let _ = io::stdout().flush();
                },
                on_tool: &mut |tool| {
                    if streamed_any.replace(false) {
                        println!();
                    }
                    eprintln!("\x1b[2m  ▸ {tool}\x1b[0m");
                },
            },
        );
        in_turn.store(false, Ordering::Release);

        match res {
            Ok(outcome) => {
                if !streamed_any.get() && !outcome.spoken_reply.is_empty() {
                    print!("\x1b[1;32mjimmy>\x1b[0m {}", outcome.spoken_reply);
                }
                println!();
            }
            Err(err) => {
                if turn_cancel.load(Ordering::Acquire) {
                    eprintln!("\x1b[33m(turn cancelled)\x1b[0m");
                } else {
                    eprintln!("\x1b[31merror: {err:#}\x1b[0m");
                }
            }
        }
    }
    Ok(())
}

fn live_header_counts(op: &PlexaOperator<CliPlexaClient, Box<dyn OperatorBackend>>) -> (String, usize) {
    let unresolved = op.unresolved().open_count();
    if !op.is_plexa_enabled() {
        return ("Standalone mode (no Plexa)".into(), unresolved);
    }
    match op.plexa().list_sessions() {
        Ok(sessions) => {
            let routable = sessions.iter().filter(|s| s.is_routable()).count();
            let working = sessions
                .iter()
                .filter(|s| s.is_routable() && s.is_working())
                .count();
            let fresh = sessions
                .iter()
                .filter(|s| s.is_routable() && s.is_fresh_in_snapshot_now(&sessions, op.stale_hours()))
                .count();
            (
                format!("Plexa: {routable} sessions ({working} working, {fresh} fresh)"),
                unresolved,
            )
        }
        Err(_) => ("Plexa: offline".into(), unresolved),
    }
}

/// Handles instant local `/commands` inside `jimmy chat`.
/// Returns `Ok(Some(true))` to exit, `Ok(Some(false))` if handled, `Ok(None)` if normal message.
fn handle_slash_command(
    input: &str,
    op: &mut PlexaOperator<CliPlexaClient, Box<dyn OperatorBackend>>,
    cancel: &AtomicBool,
) -> Result<Option<bool>> {
    if !input.starts_with('/') {
        return Ok(None);
    }
    let mut parts = input.split_whitespace();
    let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
    match cmd.as_str() {
        "/exit" | "/quit" | "/q" => Ok(Some(true)),
        "/help" | "/?" => {
            println!("Commands:");
            println!("  /status              Show fresh live Plexa sessions, unresolved items, & watchdog");
            println!("  /unresolved          List open unresolved go-aheads");
            println!("  /dismiss <N|all>     Dismiss an unresolved item (or all)");
            println!("  /log [N]             Show the last N entries from action-log.jsonl (default 10)");
            println!("  /watchdog [--dry-run] Run an Auto-Pilot Watchdog sweep now");
            println!("  /model <name>        Switch assistant model for this chat");
            println!("  /stale <hours>       Change stale-session window (0 = show all)");
            println!("  /reset               Reset persistent LLM context");
            println!("  /exit                Quit Jimmy chat");
            Ok(Some(false))
        }
        "/status" | "/s" => {
            if op.is_plexa_enabled() {
                match op.plexa().list_sessions() {
                    Ok(sessions) => {
                        let _ = op
                            .unresolved()
                            .sync_with_sessions_and_stale_hours(&sessions, op.stale_hours());
                        let (table, hidden) =
                            format_filtered_session_index_now(&sessions, op.stale_hours());
                        println!(
                            "Model: {} | Stale filter: {}h | Hidden older/stale: {hidden}",
                            if op.model_name().is_empty() {
                                "default"
                            } else {
                                op.model_name()
                            },
                            op.stale_hours()
                        );
                        print!("{table}");
                    }
                    Err(err) => println!("Plexa unreachable: {err:#}"),
                }
            } else {
                println!("Standalone mode (Plexa not detected).");
            }
            print!("{}", op.unresolved().format_for_prompt());
            print!("{}", op.watchdog_store().format_for_prompt());
            Ok(Some(false))
        }
        "/unresolved" => {
            print!("{}", op.unresolved().format_for_prompt());
            Ok(Some(false))
        }
        "/dismiss" => {
            match parts.next() {
                Some("all") => {
                    let n = op.unresolved().dismiss_all("dismissed in jimmy chat")?;
                    println!("Dismissed {n} unresolved item(s).");
                }
                Some(num_str) => {
                    if let Ok(num) = num_str.trim_start_matches('#').parse::<u32>() {
                        if op.unresolved().dismiss(num, "dismissed in jimmy chat")? {
                            println!("Dismissed session #{num}.");
                        } else {
                            println!("No open unresolved item found for #{num}.");
                        }
                    } else {
                        println!("Usage: /dismiss <session_number|all>");
                    }
                }
                None => println!("Usage: /dismiss <session_number|all>"),
            }
            Ok(Some(false))
        }
        "/log" => {
            let limit = parts
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            print!("{}", op.action_log().format_recent_within_for_prompt(limit, 0));
            Ok(Some(false))
        }
        "/watchdog" => {
            let dry = parts.any(|p| p == "--dry-run" || p == "dry");
            let cfg = WatchdogConfig::from_stale_hours(op.stale_hours(), dry || op.dry_run());
            cancel.store(false, Ordering::Release);
            match op.run_watchdog_sweep(&cfg, cancel) {
                Ok(rep) => {
                    println!("{}", rep.summary_line());
                    for o in &rep.outcomes {
                        println!(
                            "  - #{} {} ({}) => {:?}: {}",
                            o.session_number, o.project, o.title, o.decision, o.reason
                        );
                    }
                }
                Err(err) => println!("Watchdog error: {err:#}"),
            }
            Ok(Some(false))
        }
        "/model" => {
            if let Some(m) = parts.next() {
                op.set_model(m.to_owned());
                let _ = op.warm_up();
                println!("Switched model -> {m}");
            } else {
                println!("Current model: {}", op.model_name());
            }
            Ok(Some(false))
        }
        "/stale" => {
            if let Some(h) = parts.next().and_then(|s| s.parse::<u64>().ok()) {
                op.set_stale_hours(h);
                println!("Stale session filter -> {h}h");
            } else {
                println!("Current stale session filter: {}h", op.stale_hours());
            }
            Ok(Some(false))
        }
        "/reset" => {
            op.reset_context();
            let _ = op.warm_up();
            println!("Context reset.");
            Ok(Some(false))
        }
        _ => Ok(None),
    }
}

/// Converts Markdown text into clean, natural plain text suitable for Phonon TTS
/// so the companion app can show rich Markdown on screen while speaking smoothly.
pub fn strip_markdown_for_tts(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_code_block = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_code_block = !in_code_block;
            continue;
        }
        if in_code_block {
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        // Skip Markdown table separator lines like |---|---|
        if trimmed
            .chars()
            .all(|c| matches!(c, '|' | '-' | ':' | ' '))
        {
            continue;
        }
        let cleaned = trimmed
            .trim_start_matches('#')
            .trim_start_matches(['-', '*', '•'])
            .trim();
        let cleaned = strip_inline_markdown(cleaned);
        if !cleaned.is_empty() {
            if !out.is_empty() {
                if !out.ends_with(['.', '!', '?', ':']) {
                    out.push('.');
                }
                out.push(' ');
            }
            out.push_str(&cleaned);
        }
    }
    out
}

fn strip_inline_markdown(line: &str) -> String {
    // Strip markdown links `[label](url)` -> `label`, inline code backticks, and emphasis markers.
    let mut s = String::with_capacity(line.len());
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '['
            && let Some(close_br) = chars[i + 1..].iter().position(|&c| c == ']')
        {
            let br_end = i + 1 + close_br;
            if br_end + 1 < chars.len()
                && chars[br_end + 1] == '('
                && let Some(close_pa) = chars[br_end + 2..].iter().position(|&c| c == ')')
            {
                let label: String = chars[i + 1..br_end].iter().collect();
                s.push_str(&label);
                i = br_end + 2 + close_pa + 1;
                continue;
            }
        }
        let c = chars[i];
        if !matches!(c, '`' | '*' | '_' | '~') {
            s.push(if c == '|' { ',' } else { c });
        }
        i += 1;
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_markdown_for_clean_tts_speech() {
        let md = "### Status\n- **oathproof** — [Map Overhaul](file:///tmp/a) `#54` finished.\n```rust\nlet x = 1;\n```\n- Ready to review.";
        let spoken = strip_markdown_for_tts(md);
        assert_eq!(
            spoken,
            "Status. oathproof — Map Overhaul #54 finished. Ready to review."
        );
    }
}
