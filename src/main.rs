#![forbid(unsafe_code)]

use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::sync::Arc;

use tokio::net::TcpListener;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use wyoming_one::audio::read_wav_16k_mono;
use wyoming_one::config::{AsrProfile, Config, VERSION};
use wyoming_one::hud::{self, HudState};
use wyoming_one::onnx::models::{
    audit_models_for_profile, pull_clean_room_models_for_profile, pull_turn_model,
    scan_prohibited_models,
};
use wyoming_one::onnx::OnnxPool;
use wyoming_one::speaker::{SpeakerRole, SpeakerStore};
use wyoming_one::trace::{current_process_rss_mb, TraceHub};
use wyoming_one::turn::SemanticTurnDetector;
use wyoming_one::voice_support::state::SatelliteArbiter;
use wyoming_one::voice_support::{self, VoiceSupportState};
use wyoming_one::wyoming::{self, WyomingState};

fn main() -> ExitCode {
    init_tracing();
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut config = Config::from_env();
    let args = match parse_global_flags(&raw_args, &mut config) {
        Ok(rest) => rest,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

    match args.first().map(String::as_str) {
        None | Some("-h") | Some("--help") | Some("help") => {
            print_help(&config);
            ExitCode::SUCCESS
        }
        Some("-V") | Some("--version") => {
            println!("wyoming-one {VERSION}");
            ExitCode::SUCCESS
        }
        Some("serve") => run_serve(config),
        Some("pull-models") => run_pull_models(&config, &args[1..]),
        Some("enroll") => run_enroll(&config, &args[1..]),
        Some("doctor") => run_doctor(&config),
        Some(other) => {
            eprintln!("error: unknown command '{other}'. Run `wyoming-one --help` for usage.");
            ExitCode::from(2)
        }
    }
}

/// Extracts shared CLI flags (`--asr-profile`, `--no-speech-grace-ms`, `--pause-seconds`) before
/// dispatching subcommands, accepting flags either before or after the subcommand name.
fn parse_global_flags(raw_args: &[String], config: &mut Config) -> Result<Vec<String>, String> {
    let mut rest = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    while i < raw_args.len() {
        let arg = raw_args[i].as_str();
        if let Some(val) = arg.strip_prefix("--asr-profile=") {
            config.asr_profile = AsrProfile::from_str(val)?;
            i += 1;
        } else if arg == "--asr-profile" {
            let val = raw_args
                .get(i + 1)
                .ok_or("missing value for --asr-profile (whisper|sensevoice|parakeet)")?;
            config.asr_profile = AsrProfile::from_str(val)?;
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--no-speech-grace-ms=") {
            config.no_speech_grace_ms = parse_u64_flag("--no-speech-grace-ms", val)?.min(5_000);
            i += 1;
        } else if arg == "--no-speech-grace-ms" {
            let val = raw_args
                .get(i + 1)
                .ok_or("missing value for --no-speech-grace-ms")?;
            config.no_speech_grace_ms = parse_u64_flag("--no-speech-grace-ms", val)?.min(5_000);
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--pause-seconds=") {
            config.no_speech_grace_ms = parse_pause_seconds_flag(val)?;
            i += 1;
        } else if arg == "--pause-seconds" {
            let val = raw_args
                .get(i + 1)
                .ok_or("missing value for --pause-seconds")?;
            config.no_speech_grace_ms = parse_pause_seconds_flag(val)?;
            i += 2;
        } else {
            rest.push(raw_args[i].clone());
            i += 1;
        }
    }
    Ok(rest)
}

fn parse_u64_flag(flag: &str, raw: &str) -> Result<u64, String> {
    raw.trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid integer '{raw}' for {flag}"))
}

fn parse_pause_seconds_flag(raw: &str) -> Result<u64, String> {
    let secs = raw
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid seconds '{raw}' for --pause-seconds"))?;
    Ok((secs.clamp(0.0, 5.0) * 1000.0).round() as u64)
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn run_serve(config: Config) -> ExitCode {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("failed to start async runtime: {err}");
            return ExitCode::FAILURE;
        }
    };

    rt.block_on(async move {
        let speakers = match SpeakerStore::load_or_empty(config.speakers_file()) {
            Ok(s) => Arc::new(s),
            Err(err) => {
                error!(%err, "failed to load household speaker store");
                return ExitCode::FAILURE;
            }
        };
        let traces = Arc::new(TraceHub::default());
        let onnx = OnnxPool::new(config.clone());
        onnx.spawn_idle_reaper();

        let turn = Arc::new(SemanticTurnDetector::new(
            config.semantic_turn_enabled,
            config.semantic_turn_threshold,
            config.semantic_turn_grace_ms,
            config.models_dir.clone(),
        ));

        let wyoming_addr = format!("{}:{}", config.bind_host, config.wyoming_port);
        let vs_addr = format!("{}:{}", config.bind_host, config.voice_support_port);
        let hud_addr = format!("{}:{}", config.bind_host, config.hud_port);

        let wyoming_listener = match TcpListener::bind(&wyoming_addr).await {
            Ok(l) => l,
            Err(err) => {
                error!(addr = %wyoming_addr, %err, "failed to bind Wyoming TCP port");
                return ExitCode::FAILURE;
            }
        };
        let vs_listener = match TcpListener::bind(&vs_addr).await {
            Ok(l) => l,
            Err(err) => {
                error!(addr = %vs_addr, %err, "failed to bind HA Voice Support HTTP/WS port");
                return ExitCode::FAILURE;
            }
        };
        let hud_listener = match TcpListener::bind(&hud_addr).await {
            Ok(l) => l,
            Err(err) => {
                error!(addr = %hud_addr, %err, "failed to bind Latency Waterfall HUD port");
                return ExitCode::FAILURE;
            }
        };

        let models = audit_models_for_profile(&config.models_dir, config.asr_profile);
        let req_ready = models.iter().filter(|m| !m.optional && m.present).count();
        let req_total = models.iter().filter(|m| !m.optional).count();
        info!(
            version = VERSION,
            asr_profile = %config.asr_profile,
            no_speech_grace_ms = config.no_speech_grace_ms,
            models_ready = req_ready,
            models_total = req_total,
            semantic_turn = turn.is_enabled(),
            semantic_turn_onnx = turn.has_onnx_model(),
            speakers = speakers.list().len(),
            keep_warm = config.keep_warm,
            "wyoming-one starting (Wyoming :{}, HA Voice Support :{}, HUD + OpenAI API :{})",
            config.wyoming_port,
            config.voice_support_port,
            config.hud_port
        );

        let wyoming_state = Arc::new(WyomingState {
            config: config.clone(),
            onnx: Arc::clone(&onnx),
            speakers: Arc::clone(&speakers),
            traces: Arc::clone(&traces),
        });
        let vs_state = Arc::new(VoiceSupportState {
            config: config.clone(),
            onnx: Arc::clone(&onnx),
            turn: Arc::clone(&turn),
            traces: Arc::clone(&traces),
            arbiter: Arc::new(SatelliteArbiter::default()),
        });
        let hud_state = Arc::new(HudState {
            config,
            onnx,
            turn,
            speakers,
            traces,
        });

        let wyoming_task = tokio::spawn(wyoming::serve(wyoming_state, wyoming_listener));
        let vs_task = tokio::spawn(voice_support::serve(vs_state, vs_listener));
        let hud_task = tokio::spawn(hud::serve(hud_state, hud_listener));

        tokio::select! {
            _ = shutdown_signal() => {
                info!("shutdown signal received, stopping wyoming-one");
            }
            res = wyoming_task => {
                error!(?res, "Wyoming server exited unexpectedly");
                return ExitCode::FAILURE;
            }
            res = vs_task => {
                error!(?res, "Voice Support server exited unexpectedly");
                return ExitCode::FAILURE;
            }
            res = hud_task => {
                error!(?res, "HUD server exited unexpectedly");
                return ExitCode::FAILURE;
            }
        }
        ExitCode::SUCCESS
    })
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

fn run_pull_models(config: &Config, args: &[String]) -> ExitCode {
    let with_turn = args.iter().any(|a| a == "--with-turn");
    println!(
        "Pulling Clean-Room ONNX models (asr_profile={}) into {} ...",
        config.asr_profile,
        config.models_dir.display()
    );
    if let Err(err) = pull_clean_room_models_for_profile(&config.models_dir, config.asr_profile) {
        eprintln!("error: failed to download models: {err}");
        return ExitCode::FAILURE;
    }
    if with_turn {
        println!(
            "Pulling optional semantic end-of-turn model ({}) ...",
            config.semantic_turn_repo
        );
        if let Err(err) = pull_turn_model(&config.models_dir, &config.semantic_turn_repo) {
            eprintln!("warning: optional semantic turn download skipped: {err}");
        }
    }
    println!("All Clean-Room models are ready.");
    ExitCode::SUCCESS
}

fn run_enroll(config: &Config, args: &[String]) -> ExitCode {
    let store = match SpeakerStore::load_or_empty(config.speakers_file()) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: failed to open speaker store: {err}");
            return ExitCode::FAILURE;
        }
    };

    match args.first().map(String::as_str) {
        Some("--list") | Some("list") => {
            let list = store.list();
            if list.is_empty() {
                println!(
                    "No enrolled household speakers in {}.",
                    store.path().display()
                );
            } else {
                for s in list {
                    println!(
                        "  {:16} role={:<6} dim={} samples={}",
                        s.name, s.role, s.embedding_dim, s.sample_count
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Some("--remove") | Some("remove") => {
            let Some(target) = args.get(1) else {
                eprintln!("usage: wyoming-one enroll --remove <NAME_OR_ID>");
                return ExitCode::from(2);
            };
            match store.remove(target) {
                Ok(true) => {
                    println!("Removed speaker '{target}'.");
                    ExitCode::SUCCESS
                }
                Ok(false) => {
                    eprintln!("Speaker '{target}' not found.");
                    ExitCode::FAILURE
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            if args.len() < 3 {
                eprintln!("usage:");
                eprintln!("  wyoming-one enroll <NAME> <admin|member|child|guest> <WAV_PATH>");
                eprintln!("  wyoming-one enroll --list");
                eprintln!("  wyoming-one enroll --remove <NAME_OR_ID>");
                return ExitCode::from(2);
            }
            let name = &args[0];
            let role = match SpeakerRole::from_str(&args[1]) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::from(2);
                }
            };
            let wav_path = PathBuf::from(&args[2]);
            let samples = match read_wav_16k_mono(&wav_path) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("error reading WAV '{}': {err}", wav_path.display());
                    return ExitCode::FAILURE;
                }
            };
            let pool = OnnxPool::new(config.clone());
            let embedding = match pool.extract_speaker_blocking(&samples) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("error extracting voiceprint: {err}");
                    return ExitCode::FAILURE;
                }
            };
            match store.enroll(name, role, &embedding) {
                Ok(summary) => {
                    println!(
                        "Enrolled '{}' (id={}, role={}, dim={}, samples={}) -> {}",
                        summary.name,
                        summary.id,
                        summary.role,
                        summary.embedding_dim,
                        summary.sample_count,
                        store.path().display()
                    );
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error saving voiceprint: {err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

fn run_doctor(config: &Config) -> ExitCode {
    println!("wyoming-one {VERSION} · Clean-Room & Endpoint Doctor");
    println!("  Models dir        : {}", config.models_dir.display());
    println!("  Data dir          : {}", config.data_dir.display());
    println!(
        "  Ports             : Wyoming :{} | Voice Support :{} | HUD & OpenAI /v1 :{}",
        config.wyoming_port, config.voice_support_port, config.hud_port
    );
    println!(
        "  ASR profile       : {} | No-speech grace: {}ms",
        config.asr_profile, config.no_speech_grace_ms
    );
    println!(
        "  TTS loudness      : {} (target={:.1}dBFS, gain={:+.1}dB) | Chime: {} | Timeout: {}s",
        config.tts_normalize_mode,
        config.tts_target_dbfs,
        config.tts_gain_db,
        if config.chime_enabled { "on" } else { "off" },
        config.inference_timeout_secs
    );
    println!(
        "  SemanticTurn      : {} (threshold={:.2}, grace={}ms)",
        if config.semantic_turn_enabled {
            "enabled"
        } else {
            "disabled"
        },
        config.semantic_turn_threshold,
        config.semantic_turn_grace_ms
    );
    if let Some(rss) = current_process_rss_mb() {
        println!("  Current RSS       : {rss:.1} MB");
    }

    let mut ok = true;
    println!("\nClean-Room ONNX Models (non-NC-ND commercial-friendly weights only):");
    for item in audit_models_for_profile(&config.models_dir, config.asr_profile) {
        let status = if item.present {
            "OK"
        } else if item.optional {
            "OPT"
        } else {
            ok = false;
            "MISSING"
        };
        println!(
            "  [{status:7}] {:8} {:32} ({:10}) {:.1} MB",
            item.slot, item.model_name, item.license, item.total_mb
        );
    }

    let prohibited = scan_prohibited_models(&config.models_dir);
    if !prohibited.is_empty() {
        ok = false;
        eprintln!("\n[FAIL] Prohibited non-commercial (CC-BY-NC-ND) model artifacts detected:");
        for p in prohibited {
            eprintln!("  - {}", p.display());
        }
    } else {
        println!("\n  [OK     ] Clean-Room audit: zero prohibited NC-ND audio weights detected.");
    }

    match SpeakerStore::load_or_empty(config.speakers_file()) {
        Ok(store) => {
            println!(
                "  [OK     ] Household voiceprints: {} enrolled ({})",
                store.list().len(),
                store.path().display()
            );
        }
        Err(err) => {
            ok = false;
            eprintln!("  [FAIL   ] Speaker store error: {err}");
        }
    }

    for (label, path_opt) in [
        ("wake chime", config.chime_wake_wav.as_deref()),
        ("response chime", config.chime_response_wav.as_deref()),
    ] {
        if let Some(path) = path_opt {
            match read_wav_16k_mono(path) {
                Ok(_) => println!("  [OK     ] Custom {label}: {}", path.display()),
                Err(err) => {
                    ok = false;
                    eprintln!("  [FAIL   ] Custom {label} '{}': {err}", path.display());
                }
            }
        }
    }

    let ha_addr = env::var("WYOMING_ONE_HA_ADDR").unwrap_or_else(|_| "127.0.0.1:8123".to_string());
    if let Ok(sock) = ha_addr.parse::<SocketAddr>() {
        let reachable =
            std::net::TcpStream::connect_timeout(&sock, std::time::Duration::from_millis(500))
                .is_ok();
        println!(
            "  [{}] Home Assistant endpoint {ha_addr}",
            if reachable { "OK     " } else { "INFO   " }
        );
    }

    if ok {
        ExitCode::SUCCESS
    } else {
        println!("\nRun `wyoming-one pull-models` to download missing Clean-Room ONNX weights.");
        ExitCode::FAILURE
    }
}

fn print_help(config: &Config) {
    println!("wyoming-one {VERSION}");
    println!(
        "Single-binary Rust CPU ONNX voice engine for Home Assistant 2026.12 & Wyoming protocol."
    );
    println!();
    println!("USAGE:");
    println!("  wyoming-one <COMMAND>");
    println!();
    println!("COMMANDS:");
    println!(
        "  serve       Start Wyoming (:{}), HA Voice Support (:{}) & HUD / OpenAI Audio API (:{})",
        config.wyoming_port, config.voice_support_port, config.hud_port
    );
    println!("  pull-models Download Clean-Room models (--with-turn for openturn-zh-onnx)");
    println!("  enroll      Enroll, list, or revoke local household voiceprint profiles");
    println!(
        "  doctor      Audit Clean-Room ONNX weights, voiceprint store & Home Assistant endpoint"
    );
    println!("  --help      Print help information");
    println!("  --version   Print version information");
    println!();
    println!("OPTIONS:");
    println!(
        "  --asr-profile <whisper|sensevoice|parakeet>  Select ASR backend (current: {})",
        config.asr_profile
    );
    println!(
        "  --no-speech-grace-ms <0..5000>               Post-wake wait before stt-vad-waiting (default: 1500)"
    );
    println!(
        "  --pause-seconds <0..5.0>                     Alias for --no-speech-grace-ms in seconds"
    );
}
