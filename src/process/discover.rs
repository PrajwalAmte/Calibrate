//! Finding the training job to watch.

use std::io::IsTerminal;

use anyhow::{anyhow, bail, Context, Result};
use regex::Regex;

use crate::collectors::proc_tree;

/// A running process that looks like a training job.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingProcess {
    pub pid: u32,
    pub command: String,
}

/// Truncate to at most `max` characters, on a char boundary.
fn truncate_chars(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

impl std::fmt::Display for TrainingProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PID {:6}  {}",
            self.pid,
            truncate_chars(&self.command, 80)
        )
    }
}

/// One process per line, for messages.
fn list(processes: &[TrainingProcess]) -> String {
    let lines: Vec<String> = processes.iter().map(|p| format!("  {p}")).collect();
    lines.join("\n")
}

/// The process whose command line matches `pattern` (`--process-name`).
pub fn by_pattern(pattern: &str) -> Result<u32> {
    let re = Regex::new(pattern).map_err(|e| {
        anyhow!(
            "invalid regex '{pattern}': {e}\n\
             \n\
             Examples of valid patterns:\n\
               --process-name \"train\\.py\"\n\
               --process-name \"torch|lightning\"\n\
               --process-name \"minerva\""
        )
    })?;
    let (matches, found) = search(|command| re.is_match(command));
    match found.as_slice() {
        [] => bail!(
            "no running process matches the pattern '{pattern}'.\n\
             \n\
             Check currently visible processes with:\n\
               ps aux | grep python\n\
             Or use --auto to scan for training jobs automatically."
        ),
        [one] => {
            if matches > 1 {
                eprintln!(
                    "[calibrate] {matches} matching processes belong to one tree — attaching to \
                     its root (children are included):\n  {one}"
                );
            }
            Ok(one.pid)
        }
        several => bail!(
            "{} unrelated processes match '{pattern}' — be more specific:\n\n\
             {}\n\n\
             Use --pid <N> to attach to a specific one, or refine your pattern.",
            several.len(),
            list(several)
        ),
    }
}

/// The running training job (`--auto`); asks which one if there are several.
pub fn auto() -> Result<u32> {
    let found = training_processes();
    match found.as_slice() {
        [] => bail!(
            "no active training processes detected.\n\
             \n\
             calibrate looks for Python processes and launchers (torchrun, accelerate,\n\
             deepspeed) that use torch, tensorflow, jax, keras or lightning, or whose\n\
             command line contains 'train', 'finetune' or 'pretrain'.\n\
             \n\
             If your process is running, try:\n\
               calibrate watch --process-name \"<script_name>\"\n\
               calibrate watch --pid $(pgrep -f train.py)"
        ),
        [one] => {
            eprintln!("[calibrate] Auto-detected training process:\n  {one}");
            Ok(one.pid)
        }
        several if !std::io::stdin().is_terminal() => bail!(
            "{} training processes found and stdin is not a terminal, so no menu \
             can be shown:\n\n{}\n\nUse --pid <N>.",
            several.len(),
            list(several)
        ),
        several => choose(several),
    }
}

/// A numbered menu on stderr.
fn choose(processes: &[TrainingProcess]) -> Result<u32> {
    let n = processes.len();
    eprintln!("[calibrate] Multiple training processes found. Select one:\n");
    for (i, p) in processes.iter().enumerate() {
        eprintln!("  [{:>2}]  {p}", i + 1);
    }
    eprint!("\nEnter number [1-{n}]: ");
    let mut input = String::new();
    std::io::stdin()
        .read_line(&mut input)
        .context("failed to read selection")?;
    let input = input.trim();
    input
        .parse::<usize>()
        .ok()
        .and_then(|choice| processes.get(choice.checked_sub(1)?))
        .map(|p| p.pid)
        .ok_or_else(|| anyhow!("invalid selection '{input}' — expected a number between 1 and {n}"))
}

/// Training-like processes, one per process tree.
pub fn training_processes() -> Vec<TrainingProcess> {
    search(is_training_cmd).1
}

/// Processes whose command line passes `wanted`: how many there are, and the
/// root of each process tree they form.
fn search(wanted: impl Fn(&str) -> bool) -> (usize, Vec<TrainingProcess>) {
    let table = proc_tree::process_table();
    let mut found = exclude_self(all_processes(&table), &table);
    found.retain(|p| wanted(&p.command));
    (found.len(), collapse_trees(found, &table))
}

/// Keep only candidates none of whose ancestors are also candidates, so a
/// torchrun launcher and its ranks collapse into the launcher (calibrate
/// follows children automatically).
fn collapse_trees(cands: Vec<TrainingProcess>, table: &[(u32, u32)]) -> Vec<TrainingProcess> {
    let pids: Vec<u32> = cands.iter().map(|c| c.pid).collect();
    cands
        .into_iter()
        .filter(|c| {
            !proc_tree::ancestors_in(table, c.pid)
                .iter()
                .any(|a| pids.contains(a))
        })
        .collect()
}

/// Exclude calibrate itself and its ancestors (`sudo`, the invoking shell),
/// whose command lines contain the user's pattern.
fn exclude_self(mut procs: Vec<TrainingProcess>, table: &[(u32, u32)]) -> Vec<TrainingProcess> {
    let me = std::process::id();
    let mut skip = proc_tree::ancestors_in(table, me);
    skip.push(me);
    procs.retain(|p| !skip.contains(&p.pid));
    procs
}

/// All visible processes with their full command lines.
#[cfg(target_os = "linux")]
fn all_processes(table: &[(u32, u32)]) -> Vec<TrainingProcess> {
    table
        .iter()
        .filter_map(|&(pid, _)| {
            let cmdline = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
            let args: Vec<_> = cmdline
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(String::from_utf8_lossy)
                .collect();
            (!args.is_empty()).then(|| TrainingProcess {
                pid,
                command: args.join(" "),
            })
        })
        .collect()
}

/// All visible processes with their full command lines.
#[cfg(not(target_os = "linux"))]
fn all_processes(_table: &[(u32, u32)]) -> Vec<TrainingProcess> {
    let ps = std::process::Command::new("ps")
        .args(["-axo", "pid=,command="])
        .output();
    let Ok(ps) = ps else {
        return vec![];
    };
    String::from_utf8_lossy(&ps.stdout)
        .lines()
        .filter_map(|line| {
            let (pid, command) = line.trim_start().split_once(' ')?;
            Some(TrainingProcess {
                pid: pid.parse().ok()?,
                command: command.trim().to_string(),
            })
        })
        .collect()
}

/// Whether `cmd` looks like a training job.
fn is_training_cmd(cmd: &str) -> bool {
    let lower = cmd.to_lowercase();
    let launcher = [
        "torchrun",
        "accelerate launch",
        "deepspeed ",
        "torch.distributed.run",
    ]
    .iter()
    .any(|k| lower.contains(k));
    let is_python = lower.contains("python");
    let has_training_keyword = ["train", "finetune", "fine_tune", "pretrain", "sft"]
        .iter()
        .any(|k| lower.contains(k));
    let has_framework = ["torch", "tensorflow", "jax", "keras", "lightning"]
        .iter()
        .any(|f| lower.contains(f));
    launcher || (is_python && (has_training_keyword || has_framework))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_regex_gives_actionable_error() {
        let msg = by_pattern("[invalid").unwrap_err().to_string();
        assert!(msg.contains("invalid regex"), "{msg}");
        assert!(msg.contains("Examples"), "{msg}");
    }

    #[test]
    fn truncation_is_utf8_safe() {
        // 79 ASCII bytes then multi-byte characters straddling byte 80.
        let cmd = format!("{}日本語のパス/train.py", "a".repeat(79));
        let p = TrainingProcess {
            pid: 1,
            command: cmd,
        };
        let shown = p.to_string();
        assert!(shown.ends_with('…'));
        assert_eq!(truncate_chars("short", 80), "short");
        assert_eq!(truncate_chars("héllo", 2), "hé…");
    }

    #[test]
    fn launcher_and_ranks_collapse_to_launcher() {
        let table = vec![(1, 0), (100, 1), (101, 100), (102, 100), (300, 1)];
        let mk = |pid| TrainingProcess {
            pid,
            command: "python train.py".into(),
        };
        let out = collapse_trees(vec![mk(100), mk(101), mk(102)], &table);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].pid, 100);
        let out = collapse_trees(vec![mk(101), mk(300)], &table);
        assert_eq!(out.len(), 2, "unrelated jobs stay separate");
    }

    #[test]
    fn calibrate_does_not_match_itself_or_its_ancestors() {
        let table = proc_tree::process_table();
        let me = std::process::id();
        let procs = vec![TrainingProcess {
            pid: me,
            command: "calibrate watch --process-name train".into(),
        }];
        assert!(exclude_self(procs, &table).is_empty());
    }

    #[test]
    fn training_command_detection() {
        assert!(is_training_cmd("python3 train.py --data /data"));
        assert!(is_training_cmd("python finetune.py --model llama"));
        assert!(is_training_cmd("python3 run.py --backend torch"));
        assert!(is_training_cmd(
            "python3 -m lightning fit --config cfg.yaml"
        ));
        assert!(is_training_cmd(
            "/usr/bin/torchrun --nproc-per-node 8 main.py"
        ));
        assert!(is_training_cmd("accelerate launch sft.py"));
        assert!(!is_training_cmd("python3 serve.py --port 8080"));
        assert!(!is_training_cmd("node train.js"));
        assert!(!is_training_cmd(""));
        assert!(is_training_cmd("PYTHON3 TRAIN.PY"));
    }
}
