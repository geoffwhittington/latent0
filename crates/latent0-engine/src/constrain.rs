//! Structured output: JSON-Schema-constrained greedy decoding on the private client.
//!
//! The client already turns the last hidden state into logits (the LM head runs on this
//! device), so it can choose tokens under a constraint without telling the workers anything:
//! at every step the highest-scoring token whose text keeps the output a valid *prefix* of
//! some JSON value conforming to the schema is taken; the end-of-turn token is allowed only
//! once the value is complete, and generation ends as soon as it is. The released text is
//! re-validated in full against the schema.
//!
//! Supported schema subset (what zod / the AI SDK / OpenAI structured outputs produce):
//! `type` (object, array, string, number, integer, boolean, null, or a list of them),
//! `properties` + `required` (+ `additionalProperties`; with `properties` only declared keys are
//! allowed), `items`, `minItems`/`maxItems`, `enum`, `const`, `anyOf`/`oneOf`, `maxLength`,
//! `minLength`, `$ref` into `$defs`/`definitions`, and `{}`/`true` (any JSON). Whitespace
//! outside strings is not generated (compact JSON). Unsupported keywords (pattern, format,
//! minimum...) are ignored by the decoder; callers that need them validate the result.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const MAX_DEPTH: usize = 32;

/// Prefix-parse outcome of one value starting at some position: the positions where a
/// complete value can end (several when the schema is a union), and whether the input ran out
/// inside a still-valid value.
#[derive(Default, Debug, Clone)]
struct Out {
    ends: Vec<usize>,
    partial: bool,
}

impl Out {
    fn invalid() -> Self {
        Self::default()
    }
    fn end(i: usize) -> Self {
        Self { ends: vec![i], partial: false }
    }
    fn partial() -> Self {
        Self { ends: Vec::new(), partial: true }
    }
    fn merge(&mut self, o: Out) {
        for e in o.ends {
            if !self.ends.contains(&e) {
                self.ends.push(e);
            }
        }
        self.partial |= o.partial;
    }
}

/// A compiled JSON-Schema constraint.
#[derive(Clone, Debug)]
pub struct Schema {
    root: Value,
    /// parser steps left for the current check (adversarial unions could otherwise make one
    /// check exponential); exhausted = the check fails and `pick` reports it
    budget: std::cell::Cell<u64>,
    exhausted: std::cell::Cell<bool>,
}

/// Parser steps per validity check, and the schema limits checked up front.
const STEP_BUDGET: u64 = 200_000;
const MAX_UNION: usize = 64;
const MAX_NODES: usize = 20_000;

/// Keywords that constrain a value (anything else, like description/title, is ignored).
const CONSTRAINING: [&str; 13] = ["type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems", "enum", "const", "minLength", "maxLength", "$ref", "anyOf"];

impl Schema {
    pub fn new(schema: Value) -> Result<Self> {
        ensure!(schema.is_object() || schema.is_boolean(), "a JSON schema must be an object");
        let s = Self { root: schema, budget: std::cell::Cell::new(STEP_BUDGET), exhausted: std::cell::Cell::new(false) };
        // fail early on unresolvable references and unsupported shapes
        s.check_refs(&s.root, 0)?;
        let mut nodes = 0;
        s.check_shape(&s.root, 0, &mut nodes)?;
        Ok(s)
    }

    /// Shapes the prefix parser cannot enforce exactly are refused up front (rather than
    /// accepting prefixes that can never complete): unions combined with other constraints,
    /// huge unions, reference loops that consume nothing, oversized schemas.
    fn check_shape(&self, v: &Value, depth: usize, nodes: &mut usize) -> Result<()> {
        *nodes += 1;
        ensure!(*nodes <= MAX_NODES, "schema too large (over {MAX_NODES} nodes)");
        ensure!(depth < 64, "schema nested too deeply");
        let Some(m) = v.as_object() else {
            if let Some(a) = v.as_array() {
                for x in a {
                    self.check_shape(x, depth + 1, nodes)?;
                }
            }
            return Ok(());
        };
        for k in ["anyOf", "oneOf"] {
            if let Some(alts) = m.get(k).and_then(Value::as_array) {
                ensure!(!alts.is_empty() && alts.len() <= MAX_UNION, "{k} needs 1 to {MAX_UNION} branches");
                let others: Vec<&str> = CONSTRAINING.iter().copied().filter(|c| *c != "anyOf" && m.contains_key(*c)).collect();
                ensure!(others.is_empty(), "{k} together with {others:?} in one schema is not supported; put the constraints inside each branch");
            }
        }
        if let Some(r) = m.get("$ref").and_then(Value::as_str) {
            // a chain of references must reach a schema that is not just another reference
            let mut cur = r.to_owned();
            for _ in 0..32 {
                match self.resolve(&cur)?.get("$ref").and_then(Value::as_str) {
                    Some(next) => cur = next.to_owned(),
                    None => break,
                }
            }
            ensure!(self.resolve(&cur)?.get("$ref").is_none(), "$ref {r} loops without a schema");
        }
        for (k, x) in m {
            if k != "enum" && k != "const" && k != "default" && k != "examples" {
                self.check_shape(x, depth + 1, nodes)?;
            }
        }
        Ok(())
    }

    fn start_check(&self) {
        self.budget.set(STEP_BUDGET);
        self.exhausted.set(false);
    }

    /// One parser step; false once the budget is spent.
    fn step(&self) -> bool {
        let b = self.budget.get();
        if b == 0 {
            self.exhausted.set(true);
            return false;
        }
        self.budget.set(b - 1);
        true
    }

    /// The last check ran out of its step budget (the schema is too complex to decode under).
    pub fn exhausted(&self) -> bool {
        self.exhausted.get()
    }

    fn check_refs(&self, v: &Value, depth: usize) -> Result<()> {
        ensure!(depth < 64, "schema nested too deeply");
        match v {
            Value::Object(m) => {
                if let Some(r) = m.get("$ref").and_then(Value::as_str) {
                    self.resolve(r)?;
                }
                for (k, x) in m {
                    if k != "enum" && k != "const" && k != "default" && k != "examples" {
                        self.check_refs(x, depth + 1)?;
                    }
                }
            }
            Value::Array(a) => a.iter().try_for_each(|x| self.check_refs(x, depth + 1))?,
            _ => {}
        }
        Ok(())
    }

    fn resolve<'a>(&'a self, r: &str) -> Result<&'a Value> {
        let path = r.strip_prefix("#/").with_context(|| format!("only local $ref is supported: {r}"))?;
        let mut cur = &self.root;
        for part in path.split('/') {
            let part = part.replace("~1", "/").replace("~0", "~");
            cur = cur.get(&part).with_context(|| format!("unresolved $ref {r}"))?;
        }
        Ok(cur)
    }

    /// Every property name listed as required anywhere in the schema (budget estimates).
    pub fn required_keys(&self) -> Vec<String> {
        fn walk(v: &Value, out: &mut Vec<String>, depth: usize) {
            if depth > 16 {
                return;
            }
            match v {
                Value::Object(m) => {
                    for r in m.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
                        if !out.iter().any(|x| x == r) {
                            out.push(r.to_owned());
                        }
                    }
                    for (k, x) in m {
                        if k != "required" && k != "enum" && k != "const" && k != "anyOf" && k != "oneOf" {
                            walk(x, out, depth + 1);
                        }
                    }
                }
                Value::Array(a) => a.iter().for_each(|x| walk(x, out, depth + 1)),
                _ => {}
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut out, 0);
        out
    }

    /// `text` is a prefix of (or equal to) some conforming value.
    pub fn valid_prefix(&self, text: &str) -> bool {
        self.start_check();
        let o = self.value(&self.root, text.as_bytes(), 0, 0);
        o.partial || o.ends.contains(&text.len())
    }

    /// `text` is a complete conforming value.
    pub fn complete(&self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        // a top-level number ends at the end of input; `,` closes it for the parser
        self.start_check();
        let o = self.value(&self.root, text.as_bytes(), 0, 0);
        if o.ends.contains(&text.len()) {
            return self.validate(text).is_ok();
        }
        let closed = format!("{text},");
        self.start_check();
        let c = self.value(&self.root, closed.as_bytes(), 0, 0);
        c.ends.contains(&text.len()) && self.validate(text).is_ok()
    }

    /// Full validation of a finished value (parses it and checks it against the schema).
    pub fn validate(&self, text: &str) -> Result<Value> {
        let v: Value = serde_json::from_str(text).context("not valid JSON")?;
        self.check(&self.root, &v, 0)?;
        Ok(v)
    }

    fn check(&self, s: &Value, v: &Value, depth: usize) -> Result<()> {
        ensure!(depth < MAX_DEPTH, "value nested too deeply");
        let Some(m) = s.as_object() else {
            return if s == &Value::Bool(false) { bail!("schema false") } else { Ok(()) };
        };
        if let Some(r) = m.get("$ref").and_then(Value::as_str) {
            return self.check(self.resolve(r)?, v, depth + 1);
        }
        if let Some(c) = m.get("const") {
            ensure!(c == v, "value is not the const");
        }
        if let Some(e) = m.get("enum").and_then(Value::as_array) {
            ensure!(e.contains(v), "value is not one of the enum");
        }
        for k in ["anyOf", "oneOf"] {
            if let Some(alts) = m.get(k).and_then(Value::as_array) {
                ensure!(alts.iter().any(|a| self.check(a, v, depth + 1).is_ok()), "no {k} branch matches");
            }
        }
        if let Some(t) = m.get("type") {
            let types: Vec<&str> = match t {
                Value::String(s) => vec![s.as_str()],
                Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
                _ => vec![],
            };
            let ok = types.iter().any(|t| match *t {
                "object" => v.is_object(),
                "array" => v.is_array(),
                "string" => v.is_string(),
                "number" => v.is_number(),
                "integer" => v.is_i64() || v.is_u64(),
                "boolean" => v.is_boolean(),
                "null" => v.is_null(),
                _ => false,
            });
            ensure!(types.is_empty() || ok, "wrong type");
        }
        if let (Some(o), Some(props)) = (v.as_object(), m.get("properties").and_then(Value::as_object)) {
            for (k, x) in o {
                match props.get(k) {
                    Some(ps) => self.check(ps, x, depth + 1)?,
                    None => ensure!(m.get("additionalProperties") != Some(&Value::Bool(false)), "unexpected property {k}"),
                }
            }
            for r in m.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
                ensure!(o.contains_key(r), "missing required property {r}");
            }
        }
        if let Some(a) = v.as_array() {
            if let Some(items) = m.get("items") {
                for x in a {
                    self.check(items, x, depth + 1)?;
                }
            }
            if let Some(n) = m.get("minItems").and_then(Value::as_u64) {
                ensure!(a.len() as u64 >= n, "too few items");
            }
            if let Some(n) = m.get("maxItems").and_then(Value::as_u64) {
                ensure!(a.len() as u64 <= n, "too many items");
            }
        }
        if let Some(s) = v.as_str() {
            if let Some(n) = m.get("maxLength").and_then(Value::as_u64) {
                ensure!(s.chars().count() as u64 <= n, "string too long");
            }
            if let Some(n) = m.get("minLength").and_then(Value::as_u64) {
                ensure!(s.chars().count() as u64 >= n, "string too short");
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ prefix parser

    fn value(&self, s: &Value, b: &[u8], i: usize, depth: usize) -> Out {
        if depth > MAX_DEPTH || !self.step() {
            return Out::invalid();
        }
        let m = match s {
            Value::Bool(true) => return self.any(b, i, depth),
            Value::Object(m) => m,
            _ => return Out::invalid(),
        };
        if let Some(r) = m.get("$ref").and_then(Value::as_str) {
            return match self.resolve(r) {
                Ok(t) => self.value(t, b, i, depth + 1),
                Err(_) => Out::invalid(),
            };
        }
        if let Some(c) = m.get("const") {
            return literal_choices(std::slice::from_ref(c), b, i);
        }
        if let Some(e) = m.get("enum").and_then(Value::as_array) {
            return literal_choices(e, b, i);
        }
        for k in ["anyOf", "oneOf"] {
            if let Some(alts) = m.get(k).and_then(Value::as_array) {
                let mut o = Out::invalid();
                for a in alts {
                    o.merge(self.value(a, b, i, depth + 1));
                }
                return o;
            }
        }
        let types: Vec<&str> = match m.get("type") {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
            _ => {
                // no type: infer from keywords, else any JSON
                if m.contains_key("properties") {
                    vec!["object"]
                } else if m.contains_key("items") {
                    vec!["array"]
                } else {
                    return self.any(b, i, depth);
                }
            }
        };
        let mut o = Out::invalid();
        for t in types {
            o.merge(match t {
                "object" => self.object(m, b, i, depth),
                "array" => self.array(m, b, i, depth),
                "string" => string(b, i, m.get("maxLength").and_then(Value::as_u64), m.get("minLength").and_then(Value::as_u64)),
                "number" => number(b, i, false),
                "integer" => number(b, i, true),
                "boolean" => literal_choices(&[Value::Bool(true), Value::Bool(false)], b, i),
                "null" => literal_choices(&[Value::Null], b, i),
                _ => Out::invalid(),
            });
        }
        o
    }

    /// Any JSON value (free-form).
    fn any(&self, b: &[u8], i: usize, depth: usize) -> Out {
        if i >= b.len() {
            return Out::partial();
        }
        match b[i] {
            b'{' => self.object(&serde_json::Map::new(), b, i, depth),
            b'[' => self.array(&serde_json::Map::new(), b, i, depth),
            b'"' => string(b, i, None, None),
            b't' | b'f' | b'n' => literal_choices(&[Value::Bool(true), Value::Bool(false), Value::Null], b, i),
            b'-' | b'0'..=b'9' => number(b, i, false),
            _ => Out::invalid(),
        }
    }

    fn object(&self, m: &serde_json::Map<String, Value>, b: &[u8], i: usize, depth: usize) -> Out {
        if i >= b.len() {
            return Out::partial();
        }
        if b[i] != b'{' {
            return Out::invalid();
        }
        let props = m.get("properties").and_then(Value::as_object);
        let required: Vec<&str> = m.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect();
        let free_extra = props.is_none() && m.get("additionalProperties") != Some(&Value::Bool(false));
        let mut out = Out::invalid();
        self.members(props, &required, free_extra, b, i + 1, &mut Vec::new(), depth, &mut out);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn members(&self, props: Option<&serde_json::Map<String, Value>>, required: &[&str], free: bool, b: &[u8], i: usize, used: &mut Vec<String>, depth: usize, out: &mut Out) {
        if !self.step() {
            return;
        }
        if i >= b.len() {
            out.partial = true;
            return;
        }
        // close?
        if b[i] == b'}' {
            if required.iter().all(|r| used.iter().any(|u| u == r)) && !out.ends.contains(&(i + 1)) {
                out.ends.push(i + 1);
            }
            return;
        }
        if !used.is_empty() {
            // a comma only when another allowed key can follow (else a dead end)
            let more = free || props.is_some_and(|p| p.keys().any(|k| !used.contains(k)));
            if b[i] != b',' || !more {
                return;
            }
            return self.key_value(props, required, free, b, i + 1, used, depth, out);
        }
        self.key_value(props, required, free, b, i, used, depth, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn key_value(&self, props: Option<&serde_json::Map<String, Value>>, required: &[&str], free: bool, b: &[u8], i: usize, used: &mut Vec<String>, depth: usize, out: &mut Out) {
        if i >= b.len() {
            out.partial = true;
            return;
        }
        if b[i] != b'"' {
            return;
        }
        // candidate keys: declared and unused (or any key for a free-form object)
        let rest = &b[i + 1..];
        let close = find_string_end(rest);
        let (key, after) = match close {
            None => {
                // key still being written: valid if it prefixes an allowed key
                let typed = rest;
                let ok = if free { valid_string_body(typed) } else { props.is_some_and(|p| p.keys().any(|k| !used.contains(k) && json_body(k).as_bytes().starts_with(typed))) };
                if ok {
                    out.partial = true;
                }
                return;
            }
            Some(n) => {
                let body = &rest[..n];
                let Ok(k) = serde_json::from_slice::<String>(&b[i..i + n + 2]) else { return };
                let _ = body;
                (k, i + n + 2)
            }
        };
        if used.contains(&key) {
            return;
        }
        let vs = match props.and_then(|p| p.get(&key)) {
            Some(s) => s.clone(),
            None if free => Value::Bool(true),
            None => return,
        };
        if after >= b.len() {
            out.partial = true;
            return;
        }
        if b[after] != b':' {
            return;
        }
        let v = self.value(&vs, b, after + 1, depth + 1);
        if v.partial {
            out.partial = true;
        }
        used.push(key);
        for e in v.ends {
            self.members(props, required, free, b, e, used, depth, out);
        }
        used.pop();
    }

    fn array(&self, m: &serde_json::Map<String, Value>, b: &[u8], i: usize, depth: usize) -> Out {
        if i >= b.len() {
            return Out::partial();
        }
        if b[i] != b'[' {
            return Out::invalid();
        }
        let items = m.get("items").cloned().unwrap_or(Value::Bool(true));
        let min = m.get("minItems").and_then(Value::as_u64).unwrap_or(0) as usize;
        let max = m.get("maxItems").and_then(Value::as_u64).map(|x| x as usize);
        let mut out = Out::invalid();
        self.elements(&items, min, max, b, i + 1, 0, depth, &mut out);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn elements(&self, items: &Value, min: usize, max: Option<usize>, b: &[u8], i: usize, n: usize, depth: usize, out: &mut Out) {
        if !self.step() {
            return;
        }
        if i >= b.len() {
            out.partial = true;
            return;
        }
        if b[i] == b']' {
            if n >= min && !out.ends.contains(&(i + 1)) {
                out.ends.push(i + 1);
            }
            return;
        }
        if max.is_some_and(|m| n >= m) {
            return;
        }
        let start = if n > 0 {
            if b[i] != b',' {
                return;
            }
            i + 1
        } else {
            i
        };
        let v = self.value(items, b, start, depth + 1);
        if v.partial {
            out.partial = true;
        }
        for e in v.ends {
            self.elements(items, min, max, b, e, n + 1, depth, out);
        }
    }
}

/// The JSON-escaped body of a string (without quotes).
fn json_body(s: &str) -> String {
    let q = serde_json::to_string(s).unwrap_or_default();
    q[1..q.len() - 1].to_owned()
}

/// Index of the closing quote within a string body (after the opening quote), honouring escapes.
fn find_string_end(rest: &[u8]) -> Option<usize> {
    let mut j = 0;
    while j < rest.len() {
        match rest[j] {
            b'\\' => j += 2,
            b'"' => return Some(j),
            _ => j += 1,
        }
    }
    None
}

/// A (possibly unfinished) string body has valid escapes and no raw control characters.
fn valid_string_body(body: &[u8]) -> bool {
    let mut j = 0;
    while j < body.len() {
        match body[j] {
            0..=0x1f => return false,
            b'\\' => {
                let Some(&c) = body.get(j + 1) else { return true };
                match c {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => j += 2,
                    b'u' => {
                        let hex = &body[j + 2..body.len().min(j + 6)];
                        if !hex.iter().all(u8::is_ascii_hexdigit) {
                            return false;
                        }
                        j += 6;
                    }
                    _ => return false,
                }
            }
            _ => j += 1,
        }
    }
    true
}

fn string(b: &[u8], i: usize, max_len: Option<u64>, min_len: Option<u64>) -> Out {
    if i >= b.len() {
        return Out::partial();
    }
    if b[i] != b'"' {
        return Out::invalid();
    }
    let rest = &b[i + 1..];
    match find_string_end(rest) {
        None => {
            if !valid_string_body(rest) {
                return Out::invalid();
            }
            // decoded characters so far (an escape counts once, an unfinished one too): past
            // maxLength the string could never be closed validly
            if let Some(m) = max_len {
                if decoded_chars(rest) > m {
                    return Out::invalid();
                }
            }
            Out::partial()
        }
        Some(n) => {
            if !valid_string_body(&rest[..n]) {
                return Out::invalid();
            }
            let Ok(s) = serde_json::from_slice::<String>(&b[i..i + n + 2]) else { return Out::invalid() };
            let c = s.chars().count() as u64;
            if max_len.is_some_and(|m| c > m) || min_len.is_some_and(|m| c < m) {
                return Out::invalid();
            }
            Out::end(i + n + 2)
        }
    }
}

/// Characters a (possibly unfinished) JSON string body decodes to.
fn decoded_chars(body: &[u8]) -> u64 {
    let text = String::from_utf8_lossy(body);
    let mut n = 0;
    let mut it = text.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('u') => {
                    for _ in 0..4 {
                        it.next();
                    }
                }
                Some(_) | None => {}
            }
        }
        n += 1;
    }
    n
}

/// Digits allowed in an `integer` (it must stay an i64/u64 to validate).
const MAX_INT_DIGITS: usize = 18;

/// A JSON number; at the end of input it is partial (it could continue).
fn number(b: &[u8], i: usize, integer: bool) -> Out {
    let mut j = i;
    if j < b.len() && b[j] == b'-' {
        j += 1;
    }
    let ds = j;
    while j < b.len() && b[j].is_ascii_digit() {
        j += 1;
    }
    if integer && j - ds > MAX_INT_DIGITS {
        return Out::invalid();
    }
    if j >= b.len() {
        // "-" or digits so far; leading zeros are invalid JSON
        return if j - ds > 1 && b[ds] == b'0' { Out::invalid() } else { Out::partial() };
    }
    if j == ds || (j - ds > 1 && b[ds] == b'0') {
        return Out::invalid();
    }
    if !integer && b[j] == b'.' {
        j += 1;
        let fs = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j >= b.len() {
            return Out::partial();
        }
        if j == fs {
            return Out::invalid();
        }
    }
    if !integer && (b[j] == b'e' || b[j] == b'E') {
        j += 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let es = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j >= b.len() {
            return Out::partial();
        }
        if j == es {
            return Out::invalid();
        }
    }
    Out::end(j)
}

/// One of several fixed JSON literals (enum / const / true / false / null).
fn literal_choices(choices: &[Value], b: &[u8], i: usize) -> Out {
    let rest = &b[i.min(b.len())..];
    let mut o = Out::invalid();
    for c in choices {
        let lit = serde_json::to_string(c).unwrap_or_default();
        let lb = lit.as_bytes();
        if rest.len() < lb.len() {
            if lb.starts_with(rest) {
                o.partial = true;
            }
        } else if rest.starts_with(lb) && !o.ends.contains(&(i + lb.len())) {
            o.ends.push(i + lb.len());
        }
    }
    o
}

// ------------------------------------------------------------------ decoding

/// Per-model text of every token id (single-token decode); tokens whose text is not clean
/// UTF-8 on its own (partial multi-byte pieces) are `None` and never chosen under a constraint.
pub fn token_texts(public: &latent0::model::PublicModel, vocab: usize) -> Arc<Vec<Option<String>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<Vec<Option<String>>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = format!("{}#{vocab}", public.model_id);
    if let Some(t) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return t.clone();
    }
    let t: Vec<Option<String>> = (0..vocab as u32)
        .map(|id| {
            let s = public.decode(&[id]);
            (!s.is_empty() && !s.contains('\u{FFFD}')).then_some(s)
        })
        .collect();
    let t = Arc::new(t);
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, t.clone());
    t
}

/// The next token under the constraint: the best-scoring token that keeps `text` a valid
/// prefix, or None when the value is complete (generation ends; complete values never grow:
/// a token is only taken while the value is still open). `remaining` = tokens left in the
/// budget: when it gets close to what closing the open strings and brackets needs, the valid
/// token that closes the most is preferred (closing mode), so outputs finish within budget.
pub fn pick(schema: &Schema, texts: &[Option<String>], logits: &[f64], text: &str, remaining: usize) -> Result<Option<u32>> {
    if schema.complete(text) {
        // a complete object/array/string/literal cannot be extended validly; a complete
        // top-level number could, but ending is always allowed and preferred
        return Ok(None);
    }
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_unstable_by(|a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap_or(std::cmp::Ordering::Equal));
    // budget still needed: closing the open strings/brackets, plus ~8 tokens per required key
    // not yet written (its name and a short value)
    let missing = schema.required_keys().iter().filter(|k| !text.contains(&format!("\"{k}\":"))).count();
    let closing = remaining <= open_distance(text) + 4 + 8 * missing;
    let mut best: Option<(usize, u32)> = None;
    let mut cand = String::with_capacity(text.len() + 32);
    for (rank, id) in order.into_iter().enumerate() {
        let Some(Some(piece)) = texts.get(id as usize) else { continue };
        if piece.chars().any(|c| c.is_whitespace()) && !inside_string(text) {
            continue;
        }
        cand.clear();
        cand.push_str(text);
        cand.push_str(piece);
        if !schema.valid_prefix(&cand) {
            ensure!(!schema.exhausted(), "the JSON schema is too complex for constrained decoding (simplify unions or nesting)");
            continue;
        }
        if !closing {
            return Ok(Some(id));
        }
        if schema.complete(&cand) {
            return Ok(Some(id));
        }
        let d = open_distance(&cand);
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, id));
        }
        // closing mode looks further down the ranking, but not through the whole vocabulary
        if rank > 20_000 && best.is_some() {
            break;
        }
    }
    match best {
        Some((_, id)) => Ok(Some(id)),
        None => bail!("no token can continue the structured output {text:?}"),
    }
}

/// How far `text` is from closed: an open string counts 1, every open bracket 1.
fn open_distance(text: &str) -> usize {
    let b = text.as_bytes();
    let (mut inside, mut depth) = (false, 0usize);
    let mut j = 0;
    while j < b.len() {
        match b[j] {
            b'\\' if inside => j += 1,
            b'"' => inside = !inside,
            b'{' | b'[' if !inside => depth += 1,
            b'}' | b']' if !inside => depth = depth.saturating_sub(1),
            _ => {}
        }
        j += 1;
    }
    depth + usize::from(inside)
}

/// The output currently ends inside an open string (whitespace is only generated there).
fn inside_string(text: &str) -> bool {
    let b = text.as_bytes();
    let mut inside = false;
    let mut j = 0;
    while j < b.len() {
        match b[j] {
            b'\\' if inside => j += 1,
            b'"' => inside = !inside,
            _ => {}
        }
        j += 1;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn person() -> Schema {
        Schema::new(json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "bc"]}, "maxItems": 2},
                "kind": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/k"}]}
            },
            "required": ["name", "age"],
            "additionalProperties": false,
            "$defs": {"k": {"type": "string", "enum": ["x", "y"]}}
        }))
        .unwrap()
    }

    #[test]
    fn prefixes_and_completions() {
        let s = person();
        for p in ["", "{", "{\"", "{\"na", "{\"name\":\"Jo", "{\"name\":\"Jo\",\"age\":4", "{\"name\":\"Jo\",\"age\":42,\"tags\":[\"b", "{\"name\":\"Jo\",\"age\":42,\"kind\":n"] {
            assert!(s.valid_prefix(p), "{p}");
            assert!(!s.complete(p), "{p}");
        }
        for bad in ["[", "{\"nam\":", "{\"name\":1", "{\"name\":\"a\",\"name\":", "{\"zzz", "{\"age\":4.5", "{\"name\":\"a\",\"age\":1,\"tags\":[\"x", "{ ", "{\"name\":\"a\",\"age\":1,\"tags\":[\"a\",\"a\",\"a\""] {
            assert!(!s.valid_prefix(bad), "{bad}");
        }
        assert!(!s.valid_prefix("{\"name\":\"Jo\"}"), "required age missing");
        assert!(s.complete("{\"name\":\"Jo\",\"age\":42}"));
        assert!(s.complete("{\"age\":1,\"name\":\"\",\"tags\":[\"bc\"],\"kind\":\"y\"}"));
        assert!(s.complete("{\"name\":\"a\\\"b\",\"age\":-3,\"kind\":null}"));
        assert!(!s.valid_prefix("{\"name\":\"a\",\"age\":01"));
    }

    #[test]
    fn enums_numbers_and_any() {
        let e = Schema::new(json!({"enum": ["left", "right", 3]})).unwrap();
        assert!(e.valid_prefix("\"le") && e.valid_prefix("3") && !e.valid_prefix("\"up"));
        assert!(e.complete("\"right\"") && e.complete("3") && !e.complete("\"righ"));
        let n = Schema::new(json!({"type": "number"})).unwrap();
        assert!(n.valid_prefix("-1.") && n.complete("-1.5e3") && !n.complete("-1.") && !n.valid_prefix("1..2"));
        let a = Schema::new(json!({})).unwrap();
        assert!(a.complete("{\"k\":[1,{\"x\":null}],\"b\":true}") && a.valid_prefix("{\"k\":[1,"));
        assert!(Schema::new(json!({"$ref": "#/nope"})).is_err());
    }

    #[test]
    fn picks_best_valid_token() {
        let s = Schema::new(json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})).unwrap();
        let texts: Vec<Option<String>> = ["{", "\"ok\"", ":", "true", "}", " hello", "\""].iter().map(|t| Some(t.to_string())).collect();
        // logits prefer " hello" (invalid) at every step; the constraint walks the valid path
        let logits = vec![1.0, 1.0, 1.0, 1.0, 1.0, 9.0, 0.5];
        let mut text = String::new();
        while let Some(id) = pick(&s, &texts, &logits, &text, 100).unwrap() {
            text.push_str(texts[id as usize].as_ref().unwrap());
            assert!(text.len() < 40, "{text}");
        }
        assert_eq!(text, "{\"ok\":true}");
        assert_eq!(s.validate(&text).unwrap(), json!({"ok": true}));
    }

    #[test]
    fn review_cases_are_closed() {
        // maxLength counts decoded characters and refuses what could never close
        let s = Schema::new(json!({"type": "string", "maxLength": 5})).unwrap();
        assert!(s.valid_prefix("\"abcde") && !s.valid_prefix("\"abcdef"));
        assert!(s.valid_prefix("\"\\n\\n\\u00e9ab") && s.complete("\"\\n\\n\\u00e9ab\""), "escapes count once");
        // integers stay i64
        let i = Schema::new(json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]})).unwrap();
        assert!(!i.valid_prefix("{\"n\":1234567890123456789"));
        assert!(i.complete("{\"n\":-123456789012345678}"));
        // unions with sibling constraints, loops and giant unions are refused up front
        assert!(Schema::new(json!({"type": "object", "required": ["a"], "anyOf": [{"required": ["b"]}]})).is_err());
        assert!(Schema::new(json!({"anyOf": [{"type": "null"}, {"type": "string"}], "description": "ok"})).is_ok());
        assert!(Schema::new(json!({"$ref": "#"})).is_err());
        assert!(Schema::new(json!({"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"})).is_err());
        assert!(Schema::new(json!({"anyOf": vec![json!({"type": "null"}); 65]})).is_err());
        // an adversarial recursive union is bounded: the check fails fast instead of hanging
        let branches: Vec<Value> = (0..8).map(|_| json!({"type": "array", "items": {"$ref": "#/$defs/a"}})).collect();
        let adv = Schema::new(json!({"$defs": {"a": {"anyOf": branches}}, "$ref": "#/$defs/a"})).unwrap();
        let t = std::time::Instant::now();
        let _ = adv.valid_prefix(&"[".repeat(12));
        assert!(t.elapsed() < std::time::Duration::from_secs(2), "{:?}", t.elapsed());
        assert!(adv.exhausted());
        let texts: Vec<Option<String>> = vec![Some("[".into())];
        assert!(pick(&adv, &texts, &[1.0], &"[".repeat(12), 100).is_err());
    }

    #[test]
    fn no_comma_after_the_last_key_and_closing_mode_finishes() {
        let s = Schema::new(json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]})).unwrap();
        assert!(!s.valid_prefix("{\"a\":\"x\","));
        let texts: Vec<Option<String>> = ["{\"a\":\"", "blah", "\"", "}", "\"}"].iter().map(|t| Some(t.to_string())).collect();
        // the model loves "blah"; with budget left it keeps writing, near the end it closes
        let logits = vec![2.0, 9.0, 0.1, 0.1, 0.0];
        let mut text = String::new();
        let mut n = 0;
        let budget = 6;
        while let Some(id) = pick(&s, &texts, &logits, &text, budget - n).unwrap() {
            text.push_str(texts[id as usize].as_ref().unwrap());
            n += 1;
            assert!(n <= budget, "{text}");
        }
        assert!(s.complete(&text), "{text}");
    }
}
