//! OpenAI-compatible request and response translation for the private client (used by
//! `latent0 serve`): chat messages with text and image parts, structured output
//! (`response_format` json_schema / json_object), function calling (`tools`), and the typed
//! decisions endpoint (`/v1/decisions`).
//!
//! Structured output, tool calls and decisions all run as JSON-Schema-constrained decoding on
//! this device (`latent0_engine::constrain`): the answer is always a schema-conforming JSON value,
//! so typed clients (the AI SDK's `generateObject`/`generateText` with zod schemas, OpenAI SDK
//! `parse`) get values of the declared type.

use crate::inference::{ChatMessage, Completion};
use serde_json::{Value, json};

/// Bad requests are reported as `400 invalid_request_error` with this message.
pub type BadRequest = String;

#[derive(Debug, Clone)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone)]
pub enum OutputMode {
    Text,
    /// the answer is a JSON value conforming to `schema`
    Json { schema: Value },
    /// a tool call or (unless `required`) a text answer; `only` = one forced tool
    Tools { tools: Vec<Tool>, required: bool },
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub image: Option<Vec<u8>>,
    pub max_tokens: usize,
    pub stream: bool,
    pub include_usage: bool,
    pub mode: OutputMode,
}

const MAX_IMAGE_BYTES: usize = 8 << 20;

fn bad<T>(m: impl Into<String>) -> Result<T, BadRequest> {
    Err(m.into())
}

/// A `data:image/...;base64,...` URL to image bytes (remote URLs are not fetched: the image
/// stays on this device and nothing is downloaded on the caller's behalf).
pub fn data_url_image(url: &str) -> Result<Vec<u8>, BadRequest> {
    use base64::Engine;
    let Some(rest) = url.strip_prefix("data:") else {
        return bad("image_url must be a data: URL (base64 PNG or JPEG); remote URLs are not fetched");
    };
    let Some((meta, data)) = rest.split_once(',') else { return bad("malformed data: URL") };
    if !meta.ends_with(";base64") || !(meta.starts_with("image/png") || meta.starts_with("image/jpeg") || meta.starts_with("image/jpg")) {
        return bad("image_url must be base64 image/png or image/jpeg");
    }
    if data.len() > MAX_IMAGE_BYTES * 4 / 3 + 4 {
        return bad("image larger than 8 MiB");
    }
    base64::engine::general_purpose::STANDARD.decode(data.trim()).map_err(|e| format!("invalid base64 image: {e}"))
}

fn content_text(c: &Value, image: &mut Option<Vec<u8>>) -> Result<String, BadRequest> {
    match c {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for p in parts {
                match p["type"].as_str() {
                    Some("text") | Some("input_text") => text.push_str(p["text"].as_str().unwrap_or("")),
                    Some("image_url") => {
                        let url = p["image_url"]["url"].as_str().or(p["image_url"].as_str()).unwrap_or("");
                        if image.is_some() {
                            return bad("at most one image per request");
                        }
                        *image = Some(data_url_image(url)?);
                    }
                    other => return bad(format!("unsupported content part {other:?}")),
                }
            }
            Ok(text)
        }
        _ => bad("message content must be a string or a list of parts"),
    }
}

/// Parse an OpenAI `chat.completions` request body.
pub fn parse_chat(req: &Value) -> Result<ChatRequest, BadRequest> {
    let mut image = None;
    let mut messages = Vec::new();
    let Some(list) = req["messages"].as_array().filter(|l| !l.is_empty()) else { return bad("messages must be a non-empty list") };
    for m in list {
        let role = m["role"].as_str().unwrap_or("user").to_owned();
        let mut content = content_text(&m["content"], &mut image)?;
        // earlier tool calls and their results, as the model saw them
        if role == "assistant" {
            for c in m["tool_calls"].as_array().into_iter().flatten() {
                let args: Value = c["function"]["arguments"].as_str().and_then(|a| serde_json::from_str(a).ok()).unwrap_or(json!({}));
                content.push_str(&json!({"tool": c["function"]["name"], "arguments": args}).to_string());
            }
        }
        let role = match role.as_str() {
            "system" | "developer" => "system",
            "assistant" => "assistant",
            "tool" | "function" => "tool",
            _ => "user",
        }
        .to_owned();
        messages.push(ChatMessage { role, content });
    }
    let max_tokens = req["max_completion_tokens"].as_u64().or(req["max_tokens"].as_u64()).unwrap_or(256).clamp(1, 4096) as usize;
    let mut mode = OutputMode::Text;
    match req["response_format"]["type"].as_str() {
        None | Some("text") => {}
        Some("json_object") => mode = OutputMode::Json { schema: json!({"type": "object"}) },
        Some("json_schema") => {
            let s = &req["response_format"]["json_schema"]["schema"];
            if !s.is_object() {
                return bad("response_format.json_schema.schema must be a JSON Schema object");
            }
            latent0_engine::constrain::Schema::new(s.clone()).map_err(|e| format!("unsupported JSON schema: {e:#}"))?;
            mode = OutputMode::Json { schema: s.clone() };
        }
        Some(other) => return bad(format!("unsupported response_format {other}")),
    }
    let tools: Vec<Tool> = req["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|t| t["type"] == "function")
        .map(|t| Tool {
            name: t["function"]["name"].as_str().unwrap_or("").to_owned(),
            description: t["function"]["description"].as_str().unwrap_or("").to_owned(),
            parameters: if t["function"]["parameters"].is_object() { t["function"]["parameters"].clone() } else { json!({"type": "object"}) },
        })
        .collect();
    if tools.iter().any(|t| t.name.is_empty() || t.name.len() > 64) {
        return bad("every tool needs a function name (1-64 characters)");
    }
    let choice = &req["tool_choice"];
    if !tools.is_empty() && choice != "none" {
        if matches!(mode, OutputMode::Json { .. }) {
            return bad("use either tools or response_format json_schema, not both");
        }
        let forced = choice["function"]["name"].as_str();
        let tools: Vec<Tool> = match forced {
            Some(n) => tools.into_iter().filter(|t| t.name == n).collect(),
            None => tools,
        };
        if tools.is_empty() {
            return bad("tool_choice names an unknown function");
        }
        for t in &tools {
            latent0_engine::constrain::Schema::new(t.parameters.clone()).map_err(|e| format!("tool {}: unsupported parameters schema: {e:#}", t.name))?;
        }
        mode = OutputMode::Tools { required: forced.is_some() || choice == "required", tools };
    }
    Ok(ChatRequest {
        messages,
        image,
        max_tokens,
        stream: req["stream"].as_bool() == Some(true),
        include_usage: req["stream_options"]["include_usage"].as_bool() == Some(true),
        mode,
    })
}

impl ChatRequest {
    /// The JSON Schema the answer must conform to (None = free text).
    pub fn schema(&self) -> Option<Value> {
        match &self.mode {
            OutputMode::Text => None,
            OutputMode::Json { schema } => Some(schema.clone()),
            OutputMode::Tools { tools, required } => {
                let mut alts: Vec<Value> = tools
                    .iter()
                    .map(|t| json!({"type": "object", "properties": {"tool": {"const": t.name}, "arguments": t.parameters}, "required": ["tool", "arguments"], "additionalProperties": false}))
                    .collect();
                if !required {
                    alts.push(json!({"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": false}));
                }
                Some(json!({"anyOf": alts}))
            }
        }
    }

    /// The messages the model sees: the caller's, plus an instruction describing the
    /// required output (structured output and tools).
    pub fn model_messages(&self) -> Vec<ChatMessage> {
        let note = match &self.mode {
            OutputMode::Text => return self.messages.clone(),
            OutputMode::Json { schema } => format!("Reply only with a JSON value that conforms to this JSON Schema:\n{schema}"),
            OutputMode::Tools { tools, required } => {
                let mut s = String::from("You can call these tools:\n");
                for t in tools {
                    s.push_str(&format!("- {}: {} Parameters (JSON Schema): {}\n", t.name, t.description, t.parameters));
                }
                s.push_str("To call a tool, reply only with {\"tool\": \"<name>\", \"arguments\": {...}}.");
                if !required {
                    s.push_str(" To answer directly, reply only with {\"answer\": \"<text>\"}.");
                }
                s
            }
        };
        let mut out = self.messages.clone();
        if self.image.is_some() {
            // VLM prompts carry no system turn: the instruction goes with the first question
            if let Some(m) = out.iter_mut().find(|m| m.role == "user") {
                m.content = format!("{note}\n\n{}", m.content);
            }
        } else {
            let at = out.iter().take_while(|m| m.role == "system").count();
            out.insert(at, ChatMessage { role: "system".into(), content: note });
        }
        out
    }

    /// The assistant message and finish reason for a finished generation.
    pub fn message(&self, text: &str, finish: &str) -> (Value, String) {
        if let OutputMode::Tools { .. } = &self.mode {
            let v: Value = serde_json::from_str(text).unwrap_or(Value::Null);
            if let Some(name) = v["tool"].as_str() {
                let call = json!({"id": format!("call_{}", short_id()), "type": "function", "function": {"name": name, "arguments": v["arguments"].to_string()}});
                return (json!({"role": "assistant", "content": null, "tool_calls": [call]}), "tool_calls".into());
            }
            return (json!({"role": "assistant", "content": v["answer"].as_str().unwrap_or(text)}), finish.into());
        }
        (json!({"role": "assistant", "content": text}), finish.into())
    }

    /// A complete `chat.completion` response.
    pub fn response(&self, model: &str, c: &Completion) -> Value {
        let (message, finish) = self.message(&c.text, &c.finish_reason);
        json!({
            "id": format!("chatcmpl-{}", c.report["job_id"].as_str().unwrap_or("local")),
            "object": "chat.completion",
            "created": now_s(),
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage(c),
            "latent0": verification(c),
        })
    }
}

/// What this response's verification amounted to (per request; for research and audits).
pub fn verification(c: &Completion) -> Value {
    let st = &c.report["stats"];
    let v = &st["secret_sharing"]["verified"];
    json!({
        "verified": true,
        "client": "local",
        "job_id": c.report["job_id"],
        "receipts_verified": v["receipts_verified"],
        "receipts_rejected": v["receipts_rejected"],
        "round_trips": st["round_trips"],
        "workers_paid": c.worker_usage.len(),
        "wall_s": c.wall_s,
    })
}

pub fn usage(c: &Completion) -> Value {
    json!({"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens, "total_tokens": c.prompt_tokens + c.completion_tokens})
}

pub fn now_s() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn short_id() -> String {
    let mut b = [0u8; 8];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = std::io::Read::read_exact(&mut f, &mut b);
    } else {
        b = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) as u64).to_le_bytes();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// ------------------------------------------------------------------ decisions

/// A typed decision: pick exactly one of `options` for `input` (optionally with a short
/// reason). `POST /v1/decisions`.
#[derive(Debug, Clone)]
pub struct DecisionRequest {
    pub input: Vec<ChatMessage>,
    pub image: Option<Vec<u8>>,
    pub options: Vec<String>,
    pub instructions: Option<String>,
    pub explain: bool,
    pub max_tokens: usize,
}

pub fn parse_decision(req: &Value) -> Result<DecisionRequest, BadRequest> {
    let options: Vec<String> = req["options"].as_array().into_iter().flatten().filter_map(|o| o.as_str().map(str::to_owned)).collect();
    if options.len() < 2 || options.len() > 64 {
        return bad("options must list 2 to 64 strings");
    }
    if options.iter().any(|o| o.is_empty() || o.len() > 200) {
        return bad("every option must have 1 to 200 characters");
    }
    let mut dedup = options.clone();
    dedup.sort();
    dedup.dedup();
    if dedup.len() != options.len() {
        return bad("options must be distinct");
    }
    let mut image = None;
    let input = match &req["input"] {
        Value::String(s) => vec![ChatMessage { role: "user".into(), content: s.clone() }],
        Value::Array(_) => parse_chat(&json!({"messages": req["input"]}))
            .map(|c| {
                image = c.image;
                c.messages
            })?,
        _ => return bad("input must be a string or a list of chat messages"),
    };
    if image.is_none() {
        if let Some(url) = req["image"].as_str() {
            image = Some(data_url_image(url)?);
        }
    }
    Ok(DecisionRequest {
        input,
        image,
        options,
        instructions: req["instructions"].as_str().map(str::to_owned),
        explain: req["explain"].as_bool() == Some(true),
        max_tokens: req["max_tokens"].as_u64().unwrap_or(if req["explain"].as_bool() == Some(true) { 160 } else { 64 }).clamp(8, 1024) as usize,
    })
}

impl DecisionRequest {
    pub fn schema(&self) -> Value {
        let mut props = serde_json::Map::new();
        let mut required = vec![];
        if self.explain {
            // the reason comes first: the choice can follow from it
            props.insert("reason".into(), json!({"type": "string", "maxLength": 400}));
            required.push("reason");
        }
        props.insert("decision".into(), json!({"enum": self.options}));
        required.push("decision");
        json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
    }

    pub fn chat(&self) -> ChatRequest {
        let mut messages = self.input.clone();
        let mut note = format!("Decide. Choose exactly one of these options: {}.", serde_json::to_string(&self.options).unwrap_or_default());
        if let Some(i) = &self.instructions {
            note = format!("{i}\n{note}");
        }
        if self.explain {
            note.push_str(" Give a short reason first.");
        }
        messages.insert(0, ChatMessage { role: "system".into(), content: note });
        ChatRequest { messages, image: self.image.clone(), max_tokens: self.max_tokens, stream: false, include_usage: false, mode: OutputMode::Json { schema: self.schema() } }
    }

    pub fn response(&self, model: &str, c: &Completion) -> Value {
        let v: Value = serde_json::from_str(&c.text).unwrap_or(Value::Null);
        let mut out = json!({
            "id": format!("dec-{}", c.report["job_id"].as_str().unwrap_or("local")),
            "object": "decision",
            "created": now_s(),
            "model": model,
            "decision": v["decision"],
            "options": self.options,
            "usage": usage(c),
            "latent0": verification(c),
        });
        if self.explain {
            out["reason"] = v["reason"].clone();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_become_a_constrained_choice() {
        let r = parse_chat(&json!({
            "messages": [{"role": "user", "content": "Weather in Oslo?"}],
            "tools": [{"type": "function", "function": {"name": "weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        }))
        .unwrap();
        let s = latent0_engine::constrain::Schema::new(r.schema().unwrap()).unwrap();
        assert!(s.complete(r#"{"tool":"weather","arguments":{"city":"Oslo"}}"#));
        assert!(s.complete(r#"{"answer":"hi"}"#));
        assert!(!s.valid_prefix(r#"{"tool":"rain""#));
        let (m, f) = r.message(r#"{"tool":"weather","arguments":{"city":"Oslo"}}"#, "stop");
        assert_eq!(f, "tool_calls");
        assert_eq!(m["tool_calls"][0]["function"]["arguments"], r#"{"city":"Oslo"}"#);
        let (m, f) = r.message(r#"{"answer":"sunny"}"#, "stop");
        assert_eq!((m["content"].as_str(), f.as_str()), (Some("sunny"), "stop"));
        assert_eq!(r.model_messages()[0].role, "system");
    }

    #[test]
    fn requests_validate() {
        assert!(parse_chat(&json!({"messages": []})).is_err());
        assert!(parse_chat(&json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]})).is_err());
        let img = parse_chat(&json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "What?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]})).unwrap();
        assert_eq!(img.image.as_deref(), Some(&b"\x89PNG\r\n\x1a\n"[..]));
        let j = parse_chat(&json!({"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "json_schema", "json_schema": {"name": "t", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}}})).unwrap();
        assert!(matches!(j.mode, OutputMode::Json { .. }));
        assert!(parse_decision(&json!({"input": "x", "options": ["a"]})).is_err());
        assert!(parse_decision(&json!({"input": "x", "options": ["a", "a"]})).is_err());
        let d = parse_decision(&json!({"input": "Go?", "options": ["left", "right"], "explain": true})).unwrap();
        let s = latent0_engine::constrain::Schema::new(d.schema()).unwrap();
        assert!(s.complete(r#"{"reason":"walls","decision":"left"}"#) && !s.valid_prefix(r#"{"decision":"up"#));
    }
}
