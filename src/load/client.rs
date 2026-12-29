//! Sends requests to an OpenAI-compatible server and times the reply as it
//! streams in.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use calibrate_core::load::{Reply, Server, Workload};
use reqwest::{RequestBuilder, Response, Url};
use serde_json::{json, Value};

/// Sent as a bearer token. Never a flag, which other users of the machine could see.
const KEY_VARIABLE: &str = "CALIBRATE_API_KEY";

/// Everyday words that are one token each in common tokenizers.
const WORDS: [&str; 64] = [
    "time",
    "people",
    "water",
    "house",
    "world",
    "school",
    "state",
    "family",
    "student",
    "group",
    "country",
    "problem",
    "hand",
    "part",
    "place",
    "case",
    "week",
    "company",
    "system",
    "program",
    "question",
    "work",
    "night",
    "point",
    "home",
    "room",
    "mother",
    "area",
    "money",
    "story",
    "fact",
    "month",
    "right",
    "study",
    "book",
    "eye",
    "job",
    "word",
    "business",
    "issue",
    "side",
    "kind",
    "head",
    "service",
    "friend",
    "father",
    "power",
    "hour",
    "game",
    "line",
    "end",
    "member",
    "law",
    "car",
    "city",
    "community",
    "name",
    "president",
    "team",
    "minute",
    "idea",
    "body",
    "information",
    "back",
];

/// Why a request brought no reply.
#[derive(Debug, Clone)]
pub struct Failure {
    pub status: Option<u16>,
    pub reason: String,
}

impl Failure {
    fn new(reason: impl Into<String>) -> Self {
        Self {
            status: None,
            reason: reason.into(),
        }
    }
}

pub struct Client {
    http: reqwest::Client,
    base: Url,
    pub model: String,
    workload: Workload,
    /// Words per prompt that make `workload.prompt_tokens` tokens.
    words: u32,
    /// Ask for replies of exactly the wanted length. Not every server can.
    exact_length: bool,
    /// Different in every run, so that no prompt is ever sent twice.
    seed: u64,
    sent: AtomicU64,
    /// Times in replies count from here.
    pub epoch: Instant,
    timeout: Duration,
}

/// Whether the server runs on this machine.
pub fn is_local(url: &Url) -> bool {
    let host = url.host_str().unwrap_or_default();
    let ip = host.trim_matches(['[', ']']).parse::<std::net::IpAddr>();
    host == "localhost"
        || host.ends_with(".localhost")
        || ip.is_ok_and(|ip| ip.is_loopback() || ip.is_unspecified())
}

impl Client {
    /// `model` may be empty until [`Client::find_model`] has chosen one.
    pub fn new(base: Url, model: String, workload: Workload, timeout: Duration) -> Result<Self> {
        if !is_local(&base) {
            crate::net::ensure_online("testing a server on another machine")?;
        }
        Ok(Self {
            http: crate::net::load_client(timeout, is_local(&base))?,
            words: workload.prompt_tokens,
            base,
            model,
            workload,
            exact_length: true,
            seed: crate::collectors::now_ms(),
            sent: AtomicU64::new(0),
            epoch: Instant::now(),
            timeout,
        })
    }

    fn authorized(request: RequestBuilder) -> RequestBuilder {
        match std::env::var(KEY_VARIABLE) {
            Ok(key) if !key.is_empty() => request.bearer_auth(key),
            _ => request,
        }
    }

    /// Choose the served model unless the user named one, and tell which software
    /// lists it.
    pub async fn find_model(&mut self) -> Result<Server> {
        let request = Self::authorized(self.http.get(format!("{}/models", self.base)));
        let listed = match self.checked(request.timeout(Duration::from_secs(10))).await {
            Ok(response) => response.json::<Value>().await.unwrap_or_default(),
            // Some servers have no list; that only matters if we need one.
            Err(_) if !self.model.is_empty() => return Ok(Server::Unknown),
            Err(e) => bail!("cannot list the models of {}: {}", self.base, e.reason),
        };
        let models: Vec<(&str, &str)> = listed["data"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| Some((m["id"].as_str()?, m["owned_by"].as_str().unwrap_or(""))))
            .collect();
        if self.model.is_empty() {
            match &models[..] {
                [(only, _)] => self.model = (*only).to_string(),
                [] => bail!("{} serves no model; name one with --model", self.base),
                several => {
                    let ids: Vec<&str> = several.iter().map(|m| m.0).collect();
                    bail!("choose a model with --model: {}", ids.join(", "));
                }
            }
        }
        let owner = models.iter().find(|m| m.0 == self.model).map(|m| m.1);
        Ok(match owner {
            Some("vllm") => Server::Vllm,
            Some("sglang") => Server::Sglang,
            Some("llamacpp") => Server::LlamaCpp,
            Some("library") => Server::Ollama,
            _ => Server::Unknown,
        })
    }

    /// The text of the server's `/metrics` page, if it has one.
    pub async fn metrics(&self) -> Option<String> {
        let request = Self::authorized(self.http.get(self.base.join("/metrics").ok()?));
        let response = self.checked(request.timeout(Duration::from_secs(5))).await;
        response.ok()?.text().await.ok()
    }

    /// How long a request takes that needs no model, in ms: the time to connect and
    /// the network's delay. The quickest of three.
    pub async fn network_ms(&self) -> Option<f64> {
        let mut quickest = None::<Duration>;
        for _ in 0..3 {
            let request = Self::authorized(self.http.get(format!("{}/models", self.base)));
            let sent = Instant::now();
            // Any answer will do, even "not found".
            let answer = request.timeout(Duration::from_secs(5)).send().await;
            if answer.is_ok() {
                let took = sent.elapsed();
                quickest = Some(quickest.map_or(took, |q| q.min(took)));
            }
        }
        quickest.map(|q| q.as_secs_f64() * 1e3)
    }

    /// Send two requests, to load the model and to learn what the server accepts and
    /// how many words make the wanted number of tokens. Returns what to warn about.
    pub async fn warm_up(&mut self) -> Result<Option<String>> {
        let tokens = self.workload.output_tokens.min(8);
        let mut reply = self.ask(tokens).await;
        if matches!(&reply, Err(f) if matches!(f.status, Some(400 | 422))) {
            self.exact_length = false;
            reply = self.ask(tokens).await;
        }
        let reply = reply.map_err(|f| anyhow::anyhow!("{}: {}", self.base, f.reason))?;
        let Some(counted) = reply.prompt_tokens.filter(|n| *n > 0) else {
            return Ok(Some(
                "The server does not count tokens. Each piece of a reply counts as one token, \
                 and the length of the prompts is approximate."
                    .into(),
            ));
        };
        let words = self.words;
        self.words = words_for(self.workload.prompt_tokens, (words, counted), None);
        if self.words != words {
            let again = self.ask(tokens).await.ok().and_then(|r| r.prompt_tokens);
            let second = again.map(|counted| (self.words, counted));
            self.words = words_for(self.workload.prompt_tokens, (words, counted), second);
        }
        Ok(None)
    }

    fn body(&self, output_tokens: u32) -> Value {
        let text = prompt(
            self.seed,
            self.sent.fetch_add(1, Ordering::Relaxed),
            self.words,
        );
        let mut body = json!({
            "model": self.model,
            "max_tokens": output_tokens,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if self.workload.api == "chat" {
            body["messages"] = json!([{"role": "user", "content": text}]);
        } else {
            body["prompt"] = text.into();
        }
        if self.exact_length {
            body["ignore_eos"] = true.into();
            body["temperature"] = 0.into();
        }
        body
    }

    /// Send a new prompt and read the reply to its end.
    pub async fn ask(&self, output_tokens: u32) -> Result<Reply, Failure> {
        let path = match self.workload.api.as_str() {
            "chat" => "chat/completions",
            _ => "completions",
        };
        let request = Self::authorized(self.http.post(format!("{}/{path}", self.base)))
            .json(&self.body(output_tokens));
        let mut reply = Reply {
            sent: self.epoch.elapsed().as_secs_f64(),
            ..Default::default()
        };
        let mut response = self.checked(request).await?;
        let mut stream = EventStream::default();
        while let Some(bytes) = response.chunk().await.map_err(|e| self.explain(e))? {
            let now = self.epoch.elapsed().as_secs_f64();
            for event in stream.feed(&bytes) {
                if let Some(reason) = event.error {
                    return Err(Failure::new(reason));
                }
                if event.has_text {
                    reply.pieces.push(now);
                }
                reply.prompt_tokens = event.prompt_tokens.or(reply.prompt_tokens);
                reply.output_tokens = event.output_tokens.or(reply.output_tokens);
            }
        }
        if reply.pieces.is_empty() {
            return Err(Failure::new(no_text(
                reply.output_tokens,
                &self.workload.api,
            )));
        }
        Ok(reply)
    }

    /// Send a request; a refusal becomes the server's own explanation.
    async fn checked(&self, request: RequestBuilder) -> Result<Response, Failure> {
        let response = request.send().await.map_err(|e| self.explain(e))?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let text = response.text().await.unwrap_or_default();
        let said = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| error_text(&v))
            .unwrap_or(text);
        let reason = match plain(&said) {
            said if said.is_empty() => format!("HTTP {status}"),
            said => format!("HTTP {}: {said}", status.as_u16()),
        };
        Err(Failure {
            status: Some(status.as_u16()),
            reason,
        })
    }

    fn explain(&self, e: reqwest::Error) -> Failure {
        if e.is_timeout() && !e.is_connect() {
            let limit = self.timeout;
            return Failure::new(format!("no full reply within {limit:?} (--timeout)"));
        }
        // The last cause is the operating system's, e.g. "Connection refused".
        let mut cause: &dyn std::error::Error = &e;
        while let Some(next) = cause.source() {
            cause = next;
        }
        Failure::new(match e.is_connect() {
            true => format!("cannot connect: {cause}"),
            false => format!("connection lost: {cause}"),
        })
    }
}

/// One line of text from a server, short enough to print.
fn plain(s: &str) -> String {
    let line = s.split_whitespace().collect::<Vec<_>>().join(" ");
    line.chars().filter(|c| !c.is_control()).take(200).collect()
}

/// The explanation in an error reply, wherever this server puts it.
fn error_text(v: &Value) -> Option<String> {
    [
        &v["error"]["message"],
        &v["error"],
        &v["message"],
        &v["detail"],
    ]
    .into_iter()
    .find_map(|t| t.as_str().map(plain))
}

/// Why a finished reply can be empty.
fn no_text(counted: Option<u32>, api: &str) -> String {
    let advice = match api {
        "completions" => "; if the model thinks before it answers, use --api chat",
        _ => "",
    };
    match counted {
        Some(n) if n > 0 => {
            format!("the server counted {n} tokens but streamed no text{advice}")
        }
        _ => "the server streamed no text".into(),
    }
}

/// How many words make a prompt of `wanted` tokens, from the tokens that one or two
/// prompts turned out to have. Servers add a fixed number to every prompt, which
/// takes two to tell from the tokens per word.
fn words_for(wanted: u32, first: (u32, u32), second: Option<(u32, u32)>) -> u32 {
    let point = |(words, tokens): (u32, u32)| (f64::from(words), f64::from(tokens));
    let (w1, t1) = point(first);
    let (w2, t2) = second.map_or((0.0, 0.0), point);
    let words = w1 + (f64::from(wanted) - t1) * (w1 - w2) / (t1 - t2);
    if words.is_finite() {
        // No word is less than a token.
        words.round().clamp(1.0, f64::from(wanted)) as u32
    } else {
        first.0
    }
}

/// Random words, then the task. The words come first so that no two prompts begin
/// alike: servers keep the work done for a known beginning, which would make the
/// test look faster than new prompts are.
fn prompt(seed: u64, number: u64, words: u32) -> String {
    let mut state = seed ^ number.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut text = String::new();
    for _ in 0..words {
        // SplitMix64
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        text += WORDS[((z ^ (z >> 31)) % WORDS.len() as u64) as usize];
        text.push(' ');
    }
    text + "\nWrite a very long story with these words."
}

#[derive(Debug, Default, PartialEq)]
struct Event {
    has_text: bool,
    prompt_tokens: Option<u32>,
    output_tokens: Option<u32>,
    error: Option<String>,
}

impl Event {
    fn parse(data: &str) -> Option<Self> {
        let v: Value = serde_json::from_str(data).ok()?;
        let choice = &v["choices"][0];
        let delta = &choice["delta"];
        // Reasoning models stream their thoughts in a field of their own.
        let has_text = [
            &delta["content"],
            &delta["reasoning_content"],
            &delta["reasoning"],
            &choice["text"],
        ]
        .iter()
        .any(|t| t.as_str().is_some_and(|t| !t.is_empty()));
        let count = |name: &str| v["usage"][name].as_u64().map(|n| n as u32);
        let error = (!v["error"].is_null())
            .then(|| error_text(&v).unwrap_or_else(|| "the server reported an error".into()));
        Some(Self {
            has_text,
            prompt_tokens: count("prompt_tokens"),
            output_tokens: count("completion_tokens"),
            error,
        })
    }
}

/// Puts server-sent events back together, however the network cut them.
#[derive(Default)]
struct EventStream {
    rest: Vec<u8>,
}

impl EventStream {
    fn feed(&mut self, bytes: &[u8]) -> Vec<Event> {
        self.rest.extend_from_slice(bytes);
        let Some(end) = self.rest.iter().rposition(|b| *b == b'\n') else {
            return vec![];
        };
        let lines: Vec<u8> = self.rest.drain(..=end).collect();
        String::from_utf8_lossy(&lines)
            .lines()
            .filter_map(|line| Event::parse(line.strip_prefix("data:")?.trim()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_survive_any_cut_and_every_dialect() {
        let text = concat!(
            ": comment\r\n",
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Grüße\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hm\"}}]}\n\n",
            "data: {\"choices\":[{\"text\":\"b\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3}}\n\n",
            "data: {\"error\":{\"message\":\"out of\\nmemory\"}}\n\n",
            "data: [DONE]\n\n",
        );
        for size in [1, 7, 1000] {
            let mut stream = EventStream::default();
            let events: Vec<Event> = text
                .as_bytes()
                .chunks(size)
                .flat_map(|c| stream.feed(c))
                .collect();
            let has_text: Vec<bool> = events.iter().map(|e| e.has_text).collect();
            assert_eq!(has_text, [false, true, true, true, false, false]);
            assert_eq!(events[4].output_tokens, Some(3));
            assert_eq!(events[5].error.as_deref(), Some("out of memory"));
        }
    }

    #[test]
    fn prompts_never_repeat_and_have_the_wanted_length() {
        let first = |seed, n| prompt(seed, n, 50);
        assert_eq!(first(1, 1), first(1, 1));
        let start = |s: String| s.split(' ').take(8).collect::<Vec<_>>().join(" ");
        assert_ne!(start(first(1, 1)), start(first(1, 2)), "another request");
        assert_ne!(start(first(1, 1)), start(first(2, 1)), "another run");
        let words = |n| {
            prompt(1, 1, n)
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .count()
        };
        assert_eq!((words(1), words(500)), (1, 500));
    }

    #[test]
    fn hidden_thoughts_are_explained() {
        let hint = "use --api chat";
        assert!(no_text(Some(8), "completions").contains(hint));
        assert!(!no_text(Some(8), "chat").contains(hint));
        assert_eq!(no_text(None, "chat"), "the server streamed no text");
    }

    #[test]
    fn two_prompts_reveal_what_the_server_adds() {
        // 1.25 tokens per word, and 40 more for the chat template.
        let tokens = |words: u32| (words, words * 5 / 4 + 40);
        let first = tokens(100);
        let guess = words_for(100, first, None);
        assert_eq!(guess, 61);
        assert_eq!(words_for(100, first, Some(tokens(guess))), 48);
        assert_eq!(
            words_for(10, first, Some(tokens(guess))),
            1,
            "less than it adds"
        );
        assert_eq!(
            words_for(100, (100, 90), Some((100, 90))),
            100,
            "nothing learnt"
        );
    }

    #[test]
    fn knows_a_local_address() {
        for (url, local) in [
            ("http://localhost:8000/v1", true),
            ("http://127.0.0.1:8000/v1", true),
            ("http://[::1]:8000/v1", true),
            ("http://0.0.0.0:8000/v1", true),
            ("http://localhost.example.com/v1", false),
            ("http://192.168.1.5:8000/v1", false),
        ] {
            assert_eq!(is_local(&url.parse().unwrap()), local, "{url}");
        }
    }
}
