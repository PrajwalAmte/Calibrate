//! `calibrate diagnose`: check everything the other commands need.

use std::path::Path;

use nvml_wrapper::error::NvmlError;
use nvml_wrapper::Nvml;

use crate::collectors::{cpu, dcgm::DcgmReader, gpm::Gpm, hook, proc_tree};
use crate::error::CalibrateError;
use crate::process::{container, discover};

/// Outcome of a check, from harmless to serious.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Level {
    Info,
    Pass,
    Warn,
    Fail,
}

impl Level {
    fn mark(self) -> &'static str {
        match self {
            Level::Info => "·",
            Level::Pass => "✓",
            Level::Warn => "⚠",
            Level::Fail => "✗",
        }
    }
}

type Check = (Level, String);

fn info(message: impl Into<String>) -> Check {
    (Level::Info, message.into())
}
fn pass(message: impl Into<String>) -> Check {
    (Level::Pass, message.into())
}
fn warn(message: impl Into<String>) -> Check {
    (Level::Warn, message.into())
}
fn fail(message: impl Into<String>) -> Check {
    (Level::Fail, message.into())
}

pub async fn run() -> anyhow::Result<()> {
    println!("calibrate diagnose — system capability check\n");
    let mut sections = vec![("Platform", check_platform())];
    if cfg!(target_os = "linux") {
        let nvml = Nvml::init();
        sections.push(("NVIDIA GPU", check_nvidia(&nvml)));
        let profiling = match &nvml {
            Ok(nvml) => check_profiling(nvml),
            Err(_) => vec![info("skipped — NVML unavailable")],
        };
        sections.push(("GPU profiling (MFU accuracy)", profiling));
    }
    #[cfg(target_os = "macos")]
    sections.push(("Apple GPU", check_apple_gpu()));
    sections.push(("Process visibility", check_processes()));
    sections.push(("Configuration & network", check_config_and_network().await));

    for (title, checks) in &sections {
        println!("[ {title} ]");
        for (level, message) in checks {
            println!("  {}  {message}", level.mark());
        }
        println!();
    }

    let levels = sections.iter().flat_map(|(_, checks)| checks);
    match levels.map(|(level, _)| *level).max() {
        Some(Level::Fail) => {
            println!("Result: FAIL — one or more required components are missing.");
            println!("        Fix the items marked ✗ above, then re-run `calibrate diagnose`.");
            std::process::exit(1);
        }
        Some(Level::Warn) => {
            println!("Result: WARN — calibrate will work with limited functionality.");
            println!("        Review the items marked ⚠ above for full support.");
        }
        _ => println!("Result: OK — all checks passed. calibrate is ready to use."),
    }
    Ok(())
}

fn check_platform() -> Vec<Check> {
    let os = std::env::consts::OS;
    let mut out = vec![
        info(format!(
            "OS: {os}  arch: {}  •  calibrate {}",
            std::env::consts::ARCH,
            env!("CARGO_PKG_VERSION")
        )),
        match os {
            "linux" => pass("Linux — NVIDIA NVML support available"),
            "macos" => pass("macOS — Apple GPU support via IOKit (system-wide figures)"),
            other => warn(format!(
                "Platform '{other}' — only `calibrate bench` and `calibrate plan` are supported"
            )),
        },
    ];
    if let Some(runtime) = container::detect() {
        out.push(info(format!(
            "Running inside a container ({runtime}) — use `watch --gpus all` if PIDs cannot be \
             mapped"
        )));
    }
    out
}

fn check_nvidia(nvml: &Result<Nvml, NvmlError>) -> Vec<Check> {
    let mut out = vec![match crate::util::which("nvidia-smi") {
        Some(p) => pass(format!("nvidia-smi found: {}", p.display())),
        None => warn(
            "nvidia-smi not in PATH (not required, but usually ships with the driver)\n\
             \n\
             To install the driver:\n\
               Ubuntu/Debian: sudo ubuntu-drivers autoinstall\n\
               RHEL/CentOS:   sudo dnf install -y nvidia-driver",
        ),
    }];

    let device = Path::new("/dev/nvidiactl");
    out.push(match std::fs::File::open(device) {
        Ok(_) => pass("/dev/nvidiactl is accessible"),
        Err(e) if device.exists() => fail(format!(
            "/dev/nvidiactl is not accessible ({e})\n\
             \n\
             To fix:\n\
               sudo usermod -aG video $USER && newgrp video"
        )),
        Err(_) => fail(
            "/dev/nvidiactl not found — NVIDIA kernel module not loaded\n\
             \n\
             To fix:\n\
               sudo modprobe nvidia\n\
               Check for errors: sudo dmesg | grep -i nvidia\n\
               In Docker: run with --gpus all (nvidia-container-toolkit)",
        ),
    });

    let nvml = match nvml {
        Ok(nvml) => nvml,
        Err(e) => {
            out.push(fail(CalibrateError::NvmlInit(e.to_string()).to_string()));
            return out;
        }
    };
    let count = nvml.device_count().unwrap_or(0);
    let driver = nvml
        .sys_driver_version()
        .unwrap_or_else(|_| "unknown".into());
    out.push(pass(format!(
        "NVML initialized — {count} device(s), driver {driver}"
    )));
    let specs = crate::gpu_specs::SpecDb::builtin();
    for device in (0..count).filter_map(|i| nvml.device_by_index(i).ok()) {
        let index = device.index().unwrap_or(0);
        let name = device.name().unwrap_or_else(|_| "Unknown".into());
        let memory = device
            .memory_info()
            .map(|m| crate::metrics::units::fmt_mib(m.total / 1024 / 1024))
            .unwrap_or_else(|_| "unknown VRAM".into());
        out.push(info(format!("  [{index}] {name}  •  {memory}")));
        if !specs.resolve(&name).known() {
            out.push(warn(format!(
                "  '{name}' is not in the built-in GPU spec database — TFLOPS figures will be \
                 unavailable (please open an issue with this name)"
            )));
        }
    }
    out
}

fn check_profiling(nvml: &Nvml) -> Vec<Check> {
    let count = nvml.device_count().unwrap_or(0);
    let gpm = Gpm::load().map(|gpm| gpm.supported_devices(nvml));
    let has_dcgm = DcgmReader::available();
    let mut out = vec![
        match gpm {
            Some(n) if n == count && count > 0 => pass(format!(
                "NVML GPM supported on all {count} GPU(s) — tensor-core activity available"
            )),
            Some(n) => info(format!(
                "NVML GPM supported on {n}/{count} GPU(s) (requires Hopper or newer)"
            )),
            None => info("NVML GPM symbols not present (driver older than R520)"),
        },
        if has_dcgm {
            pass("DCGM (`dcgmi`) available — profiling metrics usable")
        } else {
            info("DCGM not available (install datacenter-gpu-manager and start nv-hostengine)")
        },
    ];
    if gpm.unwrap_or(0) < count && !has_dcgm {
        out.push(warn(
            "Without GPM or DCGM, `watch` can only show an MFU *upper bound* (GPU busy time). \
             Use the calibrate Python hook for measured MFU — see docs/hook.md",
        ));
    }
    out
}

#[cfg(target_os = "macos")]
fn check_apple_gpu() -> Vec<Check> {
    use crate::collectors::apple_gpu;

    let mut out = vec![info(format!("Chip: {}", apple_gpu::gpu_name()))];
    let sw_vers = std::process::Command::new("sw_vers")
        .arg("-productVersion")
        .output();
    if let Ok(o) = sw_vers {
        let version = String::from_utf8_lossy(&o.stdout).trim().to_string();
        let major: u32 = version
            .split('.')
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        out.push(if major >= 12 {
            pass(format!("macOS {version} — IOKit GPU statistics supported"))
        } else {
            warn(format!(
                "macOS {version} — IOKit GPU statistics require macOS 12 or later"
            ))
        });
    }
    out.push(match apple_gpu::AppleBackend::new() {
        Ok(_) => pass("IOKit GPU service found (AGXAccelerator / IOAccelerator)"),
        Err(e) => fail(format!(
            "IOKit GPU probe failed: {e}\n\
             \n\
             To fix:\n\
               • Run from a standard Terminal session (not a sandbox)\n\
               • Upgrade to macOS 12 (Monterey) or later"
        )),
    });
    out.push(info(
        "GPU temperature/power are not available without root (powermetrics); shown as N/A",
    ));
    out
}

fn check_processes() -> Vec<Check> {
    let me = std::process::id();
    let mut out = vec![
        if proc_tree::is_alive(me) {
            pass(format!(
                "Can observe own PID ({me}) — process visibility OK"
            ))
        } else {
            fail(format!(
                "Cannot observe own PID ({me}) — /proc may be restricted (hidepid)"
            ))
        },
        if cpu::process_cpu_ns(me).is_some() {
            pass("Process CPU accounting readable")
        } else {
            warn("Process CPU accounting not readable — input-pipeline analysis disabled")
        },
    ];
    let jobs = discover::training_processes();
    out.push(info(if jobs.is_empty() {
        "No active training processes detected (python/torch/launchers)".to_string()
    } else {
        format!("Detected {} likely training job(s):", jobs.len())
    }));
    out.extend(jobs.iter().map(|job| {
        info(format!(
            "  {job}\n        → calibrate watch --pid {}",
            job.pid
        ))
    }));
    out
}

async fn check_config_and_network() -> Vec<Check> {
    let s = crate::config::get();
    let mut out = Vec::new();
    if let Some(path) = crate::config::default_config_path() {
        out.push(if path.exists() {
            pass(format!("Config file: {}", path.display()))
        } else {
            info(format!("No config file (optional): {}", path.display()))
        });
    }

    let dir = hook::default_dir();
    let probe = tempfile::Builder::new()
        .prefix(".calibrate-probe")
        .tempfile_in(&dir);
    out.push(match probe {
        Ok(_) => pass(format!("Hook socket directory writable: {}", dir.display())),
        Err(e) => warn(format!(
            "Hook socket directory {} is not writable ({e}) — set CALIBRATE_HOOK_DIR",
            dir.display()
        )),
    });

    let is_set = |key: &Option<String>| if key.is_some() { "set" } else { "not set" };
    out.push(info(format!(
        "Credentials: HF_TOKEN {}, LAMBDA_API_KEY {}, RUNPOD_API_KEY {}",
        is_set(&s.hf_token),
        is_set(&s.lambda_api_key),
        is_set(&s.runpod_api_key),
    )));

    if s.offline {
        out.push(info("--offline: network checks skipped"));
        return out;
    }
    let client = match crate::net::client(Some(std::time::Duration::from_secs(5))) {
        Ok(client) => client,
        Err(e) => {
            out.push(warn(format!("HTTP client unavailable: {e}")));
            return out;
        }
    };
    out.push(match client.head(&s.specs_url).send().await {
        Ok(r) if r.status().is_success() => {
            pass(format!("GPU spec database reachable ({})", s.specs_url))
        }
        Ok(r) => warn(format!(
            "GPU spec database returned HTTP {} — the built-in table will be used",
            r.status()
        )),
        Err(e) => warn(format!(
            "Network unavailable ({e}) — built-in GPU specs are used; `plan` needs --prices-file. \
             Behind a proxy? Set HTTPS_PROXY."
        )),
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_worst_level_decides_the_result() {
        assert!(
            Level::Fail > Level::Warn && Level::Warn > Level::Pass && Level::Pass > Level::Info
        );
    }

    #[test]
    fn platform_check_reports_os() {
        let checks = check_platform();
        assert!(checks.iter().any(|(_, m)| m.contains(std::env::consts::OS)));
    }

    #[test]
    fn own_process_is_visible() {
        let checks = check_processes();
        assert!(checks
            .iter()
            .any(|(level, m)| *level == Level::Pass && m.contains("own PID")));
    }
}
