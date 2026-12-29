//! `calibrate load` against a small model server with known behaviour.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use assert_cmd::Command;
use predicates::prelude::*;
use predicates::str::contains;
use serde_json::{json, Value};

/// Tokens per prompt that the server adds to the words it gets.
const TEMPLATE: usize = 40;

#[derive(Default)]
struct Behaviour {
    models: Vec<&'static str>,
    /// Requests worked on at once; the others wait.
    slots: u32,
    token_ms: u64,
    /// Answer 429 to everything after the first request.
    overloaded: bool,
    /// Refuse fields that are not in the OpenAI API.
    strict: bool,
}

struct Server {
    behaviour: Behaviour,
    busy: Mutex<u32>,
    free: Condvar,
    waiting: AtomicU32,
    requests: Mutex<Vec<Value>>,
}

impl Server {
    /// Serve on a free port. The threads end with the test.
    fn start(behaviour: Behaviour) -> (Arc<Self>, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = Arc::new(Self {
            behaviour,
            busy: Mutex::new(0),
            free: Condvar::new(),
            waiting: AtomicU32::new(0),
            requests: Mutex::new(vec![]),
        });
        let this = server.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let this = this.clone();
                std::thread::spawn(move || while this.answer(&stream).is_some() {});
            }
        });
        (server, url)
    }

    /// Answer one request. `None` ends the connection.
    fn answer(&self, mut stream: &TcpStream) -> Option<()> {
        let mut reader = BufReader::new(stream);
        let (mut path, mut length, mut key) = (String::new(), 0, String::new());
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).ok()? == 0 {
                return None;
            }
            let line = line.trim();
            if line.is_empty() {
                break;
            }
            match line.split_once(": ") {
                Some((k, v)) if k.eq_ignore_ascii_case("content-length") => {
                    length = v.parse().ok()?;
                }
                Some((k, v)) if k.eq_ignore_ascii_case("authorization") => key = v.into(),
                Some(_) => (),
                None => path = line.split(' ').nth(1)?.into(),
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).ok()?;
        let mut send = |status: u16, body: String| {
            let length = body.len();
            write!(
                stream,
                "HTTP/1.1 {status} X\r\ncontent-length: {length}\r\n\r\n{body}"
            )
            .ok()
        };
        match path.as_str() {
            "/v1/models" => {
                let models = self.behaviour.models.iter();
                let models: Vec<Value> = models.map(|m| json!({"id": m})).collect();
                send(200, json!({"data": models}).to_string())
            }
            "/metrics" => send(
                200,
                format!(
                    "vllm:num_requests_running {}\nvllm:num_requests_waiting {}\n\
                     vllm:kv_cache_usage_perc 0.25\n",
                    self.busy.lock().unwrap(),
                    self.waiting.load(Ordering::Relaxed)
                ),
            ),
            "/v1/chat/completions" => {
                let mut request: Value = serde_json::from_slice(&body).ok()?;
                request["key"] = key.into();
                let first = {
                    let mut requests = self.requests.lock().unwrap();
                    requests.push(request.clone());
                    requests.len() == 1
                };
                if self.behaviour.strict && request.get("ignore_eos").is_some() {
                    return send(400, json!({"message": "unknown field"}).to_string());
                }
                if self.behaviour.overloaded && !first {
                    return send(429, json!({"error": {"message": "too busy"}}).to_string());
                }
                self.stream_reply(stream, &request)
            }
            _ => send(404, "nothing here".into()),
        }
    }

    fn stream_reply(&self, mut stream: &TcpStream, request: &Value) -> Option<()> {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let busy = self.busy.lock().unwrap();
        let mut busy = self
            .free
            .wait_while(busy, |busy| *busy >= self.behaviour.slots)
            .unwrap();
        *busy += 1;
        drop(busy);
        self.waiting.fetch_sub(1, Ordering::Relaxed);

        let tokens = request["max_tokens"].as_u64()?;
        let words = request["messages"][0]["content"].as_str()?;
        let words = words.split_whitespace().count();
        let mut send = |text: &str| stream.write_all(text.as_bytes()).ok();
        let chunk = |data: String| format!("{:x}\r\ndata: {data}\n\n\r\n", data.len() + 8);
        let mut reply = || {
            send("HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n")?;
            let empty = json!({"choices": [{"delta": {"role": "assistant"}}]});
            send(&chunk(empty.to_string()))?;
            for _ in 0..tokens {
                std::thread::sleep(Duration::from_millis(self.behaviour.token_ms));
                let word = json!({"choices": [{"delta": {"content": "word "}}]});
                send(&chunk(word.to_string()))?;
            }
            let usage = json!({"prompt_tokens": words + TEMPLATE, "completion_tokens": tokens});
            send(&chunk(json!({"choices": [], "usage": usage}).to_string()))?;
            send(&(chunk("[DONE]".into()) + "0\r\n\r\n"))
        };
        let sent = reply();
        *self.busy.lock().unwrap() -= 1;
        self.free.notify_one();
        sent?;
        // Like llama.cpp, hang up a moment later without having said so.
        std::thread::sleep(Duration::from_millis(1));
        None
    }
}

fn calibrate(home: &tempfile::TempDir) -> Command {
    let mut c = Command::cargo_bin("calibrate").unwrap();
    c.current_dir(home.path())
        .env("HOME", home.path())
        .env("XDG_CACHE_HOME", home.path())
        .env("XDG_CONFIG_HOME", home.path())
        .env("CALIBRATE_OFFLINE", "1")
        .env("CALIBRATE_API_KEY", "a-key")
        // A server on this machine is reached directly.
        .env("HTTP_PROXY", "http://127.0.0.1:1")
        .env_remove("CALIBRATE_CONFIG")
        .env_remove("RUST_LOG");
    c
}

fn test(home: &tempfile::TempDir, url: &str, levels: &str, save: &str) -> Command {
    let mut c = calibrate(home);
    c.args([
        "load",
        "--url",
        url,
        "--concurrency",
        levels,
        "--save",
        save,
    ])
    .args([
        "--duration",
        "1.5",
        "--output-tokens",
        "20",
        "--prompt-tokens",
        "100",
    ]);
    c
}

#[test]
fn measures_a_server_then_reports_and_compares_it() {
    let home = tempfile::tempdir().unwrap();
    let behaviour = |token_ms| Behaviour {
        models: vec!["tiny"],
        slots: 4,
        token_ms,
        ..Default::default()
    };
    let (server, url) = Server::start(behaviour(5));
    let (_, slow_url) = Server::start(behaviour(15));

    test(&home, &url, "12,2,2", "a.json")
        .args(["--cost-per-hour", "3.6"])
        .assert()
        .success()
        .stdout(contains("Load test of tiny on vLLM").and(contains("Requests wait in line")));
    let report: Value =
        serde_json::from_slice(&std::fs::read(home.path().join("a.json")).unwrap()).unwrap();
    let levels = report["levels"].as_array().unwrap();
    let number = |v: &Value| v.as_f64().unwrap_or_else(|| panic!("no number in {v}"));
    assert_eq!(levels.len(), 2, "sorted, without the repeated one");
    let (few, many) = (&levels[0], &levels[1]);
    assert_eq!(
        (&few["concurrency"], &many["concurrency"]),
        (&json!(2), &json!(12))
    );
    // A token takes at least 5 ms, and more on a busy test machine.
    for level in levels {
        let per_token = number(&level["itl"]["p50_ms"]);
        assert!((5.0..30.0).contains(&per_token), "{per_token} ms per token");
        assert_eq!(level["output_tokens"], 20.0);
        assert_eq!(level["failed"], 0);
        let cost = number(&level["usd_per_million_tokens"]) * number(&level["tokens_per_sec"]);
        assert!(
            (cost - 1000.0).abs() < 0.01,
            "3.60 per hour is 0.001 per second"
        );
    }
    // Four slots: 8 of 12 wait, for two replies of others.
    assert!(number(&many["ttft"]["p50_ms"]) > number(&few["ttft"]["p50_ms"]) * 5.0);
    assert!((6.0..=8.5).contains(&number(&many["server"]["waiting"])));
    assert_eq!(many["server"]["kv_cache_pct"], 25.0);

    let requests = server.requests.lock().unwrap();
    let prompt = |r: &Value| r["messages"][0]["content"].as_str().unwrap().to_string();
    let starts: std::collections::HashSet<String> = requests
        .iter()
        .map(|r| prompt(r).split(' ').take(12).collect::<Vec<_>>().join(" "))
        .collect();
    assert_eq!(
        starts.len(),
        requests.len(),
        "no prompt begins like another"
    );
    let last = requests.last().unwrap();
    let length = prompt(last).split_whitespace().count() + TEMPLATE;
    assert!((99..=101).contains(&length), "{length} tokens, 100 wanted");
    assert_eq!(last["ignore_eos"], true);
    assert_eq!(last["key"], "Bearer a-key");
    drop(requests);

    let run = |args: &[&str]| calibrate(&home).args(args).assert();
    run(&["report", "a.json"]).success();
    let page = std::fs::read_to_string(home.path().join("a.html")).unwrap();
    assert!(page.contains(r#""load":{"calibrate_load":1"#));
    assert!(report["url"].as_str().unwrap().starts_with(&url));
    assert!(!page.contains(&url), "a report is made to be shared");

    test(&home, &slow_url, "2", "b.json").assert().success();
    let gate = ["--fail-on-regression", "10"];
    run(&["compare", "a.json", "a.json", gate[0], gate[1]]).success();
    run(&["compare", "a.json", "b.json", gate[0], gate[1]])
        .code(3)
        .stdout(contains("Tokens/s, 2 at once").and(contains("worse")))
        .stderr(contains("regression:"));
}

#[test]
fn a_server_that_refuses_gives_its_reason_and_a_failure() {
    let home = tempfile::tempdir().unwrap();
    let (_, url) = Server::start(Behaviour {
        models: vec!["tiny"],
        slots: 9,
        overloaded: true,
        ..Default::default()
    });
    test(&home, &url, "2,4", "a.json")
        .assert()
        .code(1)
        .stdout(contains("Every request fails with 2 at once").and(contains("HTTP 429: too busy")))
        .stderr(contains("no request was answered").and(contains("2 of 2").not()));

    let (_, url) = Server::start(Behaviour {
        models: vec!["one", "two"],
        ..Default::default()
    });
    calibrate(&home)
        .args(["load", "--url", &url])
        .assert()
        .code(1)
        .stderr(contains("choose a model with --model: one, two"));
    calibrate(&home)
        .args(["load", "--url", "http://example.com"])
        .assert()
        .code(1)
        .stderr(contains("--offline"));
}

#[test]
fn a_strict_server_gets_only_standard_fields() {
    let home = tempfile::tempdir().unwrap();
    let (server, url) = Server::start(Behaviour {
        models: vec!["tiny"],
        slots: 9,
        token_ms: 1,
        strict: true,
        ..Default::default()
    });
    test(&home, &format!("{url}/v1/"), "1", "a.json")
        .assert()
        .success();
    let requests = server.requests.lock().unwrap();
    let extra = requests.iter().filter(|r| r.get("ignore_eos").is_some());
    assert_eq!(extra.count(), 1, "only the first try");
}

/// The GitHub Action's script with its `load` input.
#[test]
fn action_script_load_tests_a_server_and_fails_when_it_got_slower() {
    let home = tempfile::tempdir().unwrap();
    let path = |name: &str| home.path().join(name);
    let server = |token_ms| {
        let behaviour = Behaviour {
            models: vec!["tiny"],
            slots: 4,
            token_ms,
            ..Default::default()
        };
        Server::start(behaviour).1
    };
    let action = |url: &str, command: &str| {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let options = format!(
            "--url {url} --concurrency 2 --duration 1 --output-tokens 20 --prompt-tokens 100"
        );
        let mut c = Command::new(root.join("scripts/action.sh"));
        c.env("HOME", home.path())
            .env("CALIBRATE_OFFLINE", "1")
            .env("CALIBRATE_BIN", env!("CARGO_BIN_EXE_calibrate"))
            .env("CALIBRATE_OUT", path("out"))
            .env("CALIBRATE_LOAD", options)
            .env("CALIBRATE_COMMAND", command)
            .env("CALIBRATE_BASELINE", path("base.json"))
            .env("GITHUB_STEP_SUMMARY", path("summary.md"));
        c.assert()
    };
    let summary = || std::fs::read_to_string(path("summary.md")).unwrap();

    action(&server(5), "").success();
    assert!(path("out/report.html").is_file());
    assert!(summary().contains("Download `current.json`"));

    std::fs::copy(path("out/current.json"), path("base.json")).unwrap();
    action(&server(25), "").code(3);
    assert!(summary().contains("Tokens/s, 2 at once"));

    action("http://127.0.0.1:9", "sleep 1")
        .code(1)
        .stdout(contains("not both"));
}
