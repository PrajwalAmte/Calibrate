use crate::collectors::proc_tree;
use crate::error::CalibrateError;

/// Validate that `pid` exists and is observable.
///
/// A process that has not created a GPU context yet is *not* an error — jobs
/// often spend their first minute loading data. That situation is reported
/// as a warning and shown live instead. Returns such warnings for the user.
pub fn attach(pid: u32) -> Result<Vec<String>, CalibrateError> {
    let in_container = crate::process::container::detect().is_some();
    if !proc_tree::is_alive(pid) {
        return Err(if in_container {
            CalibrateError::ContainerPidIsolation { pid }
        } else {
            CalibrateError::ProcessNotFound { pid }
        });
    }

    let mut warnings = Vec::new();
    if in_container {
        warnings.push(
            "calibrate is running inside a container: only processes in this PID namespace are \
             visible (use `--gpus all` for device-level monitoring)"
                .to_string(),
        );
    }
    if crate::collectors::cpu::process_cpu_ns(pid).is_none() {
        #[cfg(target_os = "linux")]
        return Err(CalibrateError::PermissionDenied { pid });
        #[cfg(not(target_os = "linux"))]
        warnings.push(format!(
            "cannot read CPU usage of PID {pid} (owned by another user?) — run with sudo for \
             CPU and input-pipeline analysis"
        ));
    }

    #[cfg(target_os = "linux")]
    warnings.extend(gpu_presence_warning(pid, in_container));

    Ok(warnings)
}

/// Why no process of the tree holds a GPU context, if none does, with a
/// specific hint when NVML's PIDs are not visible here (container namespace).
#[cfg(target_os = "linux")]
fn gpu_presence_warning(pid: u32, in_container: bool) -> Option<String> {
    let backend = crate::collectors::nvml::NvmlBackend::new(
        crate::cli::MetricsSource::Nvml,
        std::time::Duration::from_secs(1),
    )
    .ok()?;
    let tree = proc_tree::descendants(pid);
    let devices = backend.devices_for_pids(&tree).unwrap_or_default();
    if !devices.is_empty() {
        return None;
    }
    let gpu_pids = backend.all_gpu_pids();
    let invisible = !gpu_pids.is_empty() && gpu_pids.iter().all(|p| !proc_tree::is_alive(*p));
    Some(if invisible || in_container {
        format!(
            "PID {pid} is not listed on any GPU, and the GPU's process IDs are not visible in \
             this PID namespace (container). Use `--gpus all` to monitor the devices directly, \
             or run calibrate on the host / with hostPID."
        )
    } else {
        format!(
            "PID {pid} and its children have no GPU context yet — waiting for the job to start \
             using a GPU"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // A PID that can never exist (Linux max is 4_194_304; macOS 99_999).
    const NONEXISTENT_PID: u32 = 4_000_001;

    #[test]
    fn nonexistent_pid_is_an_actionable_error() {
        match attach(NONEXISTENT_PID).unwrap_err() {
            CalibrateError::ProcessNotFound { pid }
            | CalibrateError::ContainerPidIsolation { pid } => {
                assert_eq!(pid, NONEXISTENT_PID)
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn own_process_attaches() {
        attach(std::process::id()).expect("self attach");
    }

    #[test]
    fn error_messages_are_actionable() {
        let msg = CalibrateError::ProcessNotFound { pid: 99999 }.to_string();
        assert!(msg.contains("pgrep"), "{msg}");
        let msg = CalibrateError::PermissionDenied { pid: 1 }.to_string();
        assert!(msg.contains("sudo"), "{msg}");
        let msg = CalibrateError::ContainerPidIsolation { pid: 7 }.to_string();
        assert!(
            msg.contains("docker exec") && msg.contains("--gpus all"),
            "{msg}"
        );
        let msg = CalibrateError::NvmlInit("x".into()).to_string();
        assert!(
            msg.contains("modprobe") && msg.contains("calibrate diagnose"),
            "{msg}"
        );
    }
}
