use std::path::Path;

/// The container runtime calibrate itself runs in, or `None` on a host.
///
/// Only positive markers count: `/.dockerenv`, Podman's `/run/.containerenv`,
/// the Kubernetes service-account mount, and runtime-specific cgroup paths.
/// An arbitrary non-root cgroup is *not* evidence of a container — systemd
/// puts every login session under `/user.slice/...`.
pub fn detect() -> Option<&'static str> {
    classify(
        &std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default(),
        Path::new("/.dockerenv").exists(),
        Path::new("/run/.containerenv").exists(),
        Path::new("/var/run/secrets/kubernetes.io").exists()
            || std::env::var_os("KUBERNETES_SERVICE_HOST").is_some(),
    )
}

fn classify(
    cgroup: &str,
    dockerenv: bool,
    containerenv: bool,
    kubernetes: bool,
) -> Option<&'static str> {
    let in_cgroup = |markers: &[&str]| markers.iter().any(|m| cgroup.contains(m));
    if kubernetes || in_cgroup(&["kubepods"]) {
        Some("Kubernetes")
    } else if dockerenv || in_cgroup(&["/docker", "docker-"]) {
        Some("Docker")
    } else if containerenv
        || in_cgroup(&["libpod", "/lxc/", "crio-", "containerd", "/actions_job/"])
    {
        Some("unknown runtime")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::classify;

    #[test]
    fn systemd_login_session_is_host() {
        // Regression: this used to be reported as a container.
        for cgroup in [
            "0::/user.slice/user-1000.slice/session-2.scope\n",
            "0::/system.slice/sshd.service\n",
            "0::/\n",
        ] {
            assert_eq!(classify(cgroup, false, false, false), None, "{cgroup}");
        }
    }

    #[test]
    fn runtimes_are_recognised_by_cgroup() {
        for (cgroup, runtime) in [
            ("0::/system.slice/docker-abc.scope", "Docker"),
            ("12:pids:/docker/abc", "Docker"),
            (
                "0::/kubepods.slice/kubepods-burstable.slice/x",
                "Kubernetes",
            ),
            ("0::/machine.slice/libpod-123.scope", "unknown runtime"),
        ] {
            assert_eq!(classify(cgroup, false, false, false), Some(runtime));
        }
    }

    #[test]
    fn runtimes_are_recognised_by_marker_files() {
        assert_eq!(classify("0::/", true, false, false), Some("Docker"));
        assert_eq!(
            classify("0::/", false, true, false),
            Some("unknown runtime")
        );
        assert_eq!(classify("0::/", false, false, true), Some("Kubernetes"));
    }
}
