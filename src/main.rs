#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const WYOMING_TCP_PORT: u16 = 10400;
const VOICE_SUPPORT_HTTP_PORT: u16 = 10900;
const HUD_HTTP_PORT: u16 = 8090;

/// Household speaker authorization role returned alongside local ASR transcripts.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeakerRole {
    Admin,
    Member,
    Child,
    Guest,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("-h") | Some("--help") | Some("help") => {
            print_help();
            ExitCode::SUCCESS
        }
        Some("-V") | Some("--version") => {
            println!("wyoming-one {VERSION}");
            ExitCode::SUCCESS
        }
        Some("serve") => {
            println!("wyoming-one {VERSION} (scaffold)");
            println!("Wyoming TCP       : 0.0.0.0:{WYOMING_TCP_PORT} (ASR + Kokoro-82M TTS + Speaker ID)");
            println!(
                "HA Voice Support  : 0.0.0.0:{VOICE_SUPPORT_HTTP_PORT} (/info, /run, /health)"
            );
            println!("Latency HUD       : http://127.0.0.1:{HUD_HTTP_PORT}");
            ExitCode::SUCCESS
        }
        Some("enroll") => {
            println!("wyoming-one enroll (scaffold): household voiceprint enrollment CLI.");
            ExitCode::SUCCESS
        }
        Some("doctor") => {
            println!("wyoming-one doctor (scaffold): ready to verify ONNX models and Home Assistant endpoints.");
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("error: unknown command '{other}'. Run `wyoming-one --help` for usage.");
            ExitCode::from(2)
        }
    }
}

fn print_help() {
    println!("wyoming-one {VERSION}");
    println!(
        "Single-binary Rust CPU ONNX voice engine for Home Assistant 2026.12 & Wyoming protocol."
    );
    println!();
    println!("USAGE:");
    println!("  wyoming-one <COMMAND>");
    println!();
    println!("COMMANDS:");
    println!("  serve       Start Wyoming (:{WYOMING_TCP_PORT}), HA Voice Support (:{VOICE_SUPPORT_HTTP_PORT}) & HUD (:{HUD_HTTP_PORT})");
    println!("  enroll      Enroll a household voiceprint profile locally");
    println!("  doctor      Verify clean-room ONNX weights and Home Assistant connectivity");
    println!("  --help      Print help information");
    println!("  --version   Print version information");
}

/// Checks whether a household speaker role is allowed to trigger restricted actions (e.g., door unlock).
#[cfg(test)]
fn can_execute_restricted_action(role: SpeakerRole) -> bool {
    matches!(role, SpeakerRole::Admin | SpeakerRole::Member)
}

#[cfg(test)]
mod tests {
    use super::{can_execute_restricted_action, SpeakerRole};

    #[test]
    fn speaker_role_gate_blocks_guest_and_child_from_restricted_actions() {
        assert!(can_execute_restricted_action(SpeakerRole::Admin));
        assert!(can_execute_restricted_action(SpeakerRole::Member));
        assert!(!can_execute_restricted_action(SpeakerRole::Child));
        assert!(!can_execute_restricted_action(SpeakerRole::Guest));
    }
}
