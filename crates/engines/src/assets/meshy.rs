//! Game-ready 3D models from Meshy's REST API v2 (<https://docs.meshy.ai/en/api/v2/image-to-3d>):
//! a picture in, a low-poly GLB model out, its face count capped. One key (`Authorization: Bearer …`),
//! paid per generation; every call reports what it cost. Which models and what they cost come from
//! the asset table (`assets.toml`).

use super::{AssetProvider, AssetRequest, Generated};
use craft_anything_evidence::{ErrorCode, ToolError};
use craft_anything_platform::retry;
use serde_json::{Value, json};
use std::io::Read;
use std::time::{Duration, Instant};

/// The provider id the asset table names.
pub const ID: &str = "meshy";
const BASE: &str = "https://api.meshy.ai";
/// Largest JSON response kept from the Meshy API.
const MAX_JSON: u64 = 8 << 20;
/// Largest download we keep (a textured GLB is a few MB).
const MAX_BYTES: u64 = 200 << 20;
/// How long a 3D model task may take, from creation to the final status.
const DEADLINE: Duration = Duration::from_secs(10 * 60);
/// Default poll interval when Meshy doesn't send `Retry-After`.
const DEFAULT_POLL: Duration = Duration::from_secs(5);
/// Cap `Retry-After` so a surprising header can't sleep past the deadline.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);
/// Product token sent in `User-Agent`.
const USER_AGENT: &str = concat!("craft-anything/", env!("CARGO_PKG_VERSION"));

/// Meshy, as an [`AssetProvider`].
pub struct Meshy {
    base: String,
    poll: Duration,
    deadline: Duration,
}

impl Default for Meshy {
    fn default() -> Meshy {
        Meshy { base: BASE.to_string(), poll: DEFAULT_POLL, deadline: DEADLINE }
    }
}

impl AssetProvider for Meshy {
    fn id(&self) -> &'static str {
        ID
    }

    fn name(&self) -> &'static str {
        "Meshy"
    }

    fn keys_page(&self) -> Option<&'static str> {
        Some("https://app.meshy.ai/api")
    }

    fn key_env(&self) -> Option<&'static str> {
        Some("MESHY_API_KEY")
    }

    fn generate(&self, key: &str, req: &AssetRequest) -> Result<Generated, ToolError> {
        let AssetRequest::Model3d { model, image_url, textured, faces } = *req else {
            return Err(ToolError::new(ErrorCode::NotSupported, "Meshy makes 3D models here, not pictures.")
                .with_remediation("Choose a picture model from another provider, such as fal.ai or ComfyUI."));
        };
        let key = key.trim();
        let range = model.faces();
        let faces = faces.clamp(*range.start(), *range.end());
        let mut body = json!({
            "image_url": image_url,
            "ai_model": "latest",
            "should_remesh": true,
            "target_polycount": faces,
            "should_texture": textured,
            "target_formats": ["glb"],
        });
        if textured {
            body["texture_model"] = json!("meshy-7");
        }
        let started = Instant::now();
        let (task, retry_after) = self.create(key, &model.endpoint, &body)?;
        let done = self.wait_for(key, task, retry_after, started)?;
        let url = model_url(&done).ok_or_else(|| unexpected(&done))?;
        Ok(Generated { bytes: download(&url)?, url, cost_usd: req.listed_cost() })
    }
}

impl Meshy {
    /// Create one Image-to-3D task and return the task object plus any `Retry-After` hint.
    /// Redirects are not followed: a redirected paid POST is ambiguous, so it's reported as
    /// possibly billed rather than sent again.
    fn create(&self, key: &str, endpoint: &str, body: &Value) -> Result<(Value, Option<Duration>), ToolError> {
        let endpoint = endpoint.trim_start_matches('/');
        let url = format!("{}/{endpoint}", self.base);
        let resp = agent(Duration::from_secs(120))
            .post(&url)
            .config()
            .max_redirects(0)
            .build()
            .header("Authorization", &format!("Bearer {key}"))
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .map_err(Meshy::post_error)?;
        let status = resp.status().as_u16();
        let retry_after = parse_retry_after(&resp);
        let text = read_bounded_text(resp.into_body(), MAX_JSON);
        if (200..=299).contains(&status) {
            let text = text.map_err(Meshy::answer_error)?;
            let v: Value = serde_json::from_str(&text).map_err(|e| {
                let mut err = ToolError::new(
                    ErrorCode::GarbledOutput,
                    format!("Meshy accepted the generation but its answer couldn't be read: {e}. The generation may already be running and billed."),
                )
                .with_remediation(
                    "Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again: sending it again may charge you twice.",
                )
                .with_details(json!({super::BILLED: "maybe"}));
                err.retryable = false;
                err
            })?;
            return Ok((v, retry_after));
        }
        let text = text.unwrap_or_default();
        Err(http_error(status, &text))
    }

    /// Poll `GET /openapi/v2/tasks/{id}` until the task reaches a final status or the deadline passes.
    fn wait_for(&self, key: &str, mut task: Value, mut retry_after: Option<Duration>, started: Instant) -> Result<Value, ToolError> {
        loop {
            match task.get("status").and_then(Value::as_str) {
                Some("SUCCEEDED") => return Ok(task),
                Some("FAILED") => {
                    let reason = task
                        .pointer("/task_error/message")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("Meshy couldn't make the 3D model.");
                    return Err(ToolError::new(ErrorCode::ProgramFailed, format!("Meshy failed to make the 3D model: {reason}"))
                        .with_remediation("Adjust the picture or description and try again."));
                }
                Some("CANCELED") => {
                    return Err(ToolError::new(ErrorCode::ProgramFailed, "The Meshy 3D model task was canceled.")
                        .with_remediation("Try generating the 3D model again."));
                }
                Some("PENDING" | "IN_PROGRESS") => {}
                other => {
                    let mut err = ToolError::new(
                        ErrorCode::GarbledOutput,
                        format!("Meshy returned an unexpected task status ({}). The generation may already be running and billed.", other.unwrap_or("missing")),
                    )
                    .with_remediation("Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again.")
                    .with_details(json!({super::BILLED: "maybe"}));
                    err.retryable = false;
                    return Err(err);
                }
            }
            let id = task.get("id").and_then(Value::as_str).map(str::trim).filter(|s| valid_task_id(s)).ok_or_else(|| {
                let mut err = ToolError::new(
                    ErrorCode::GarbledOutput,
                    "Meshy accepted the generation but didn't return a valid task id. The generation may already be running and billed.",
                )
                .with_remediation("Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again.")
                .with_details(json!({super::BILLED: "maybe"}));
                err.retryable = false;
                err
            })?;
            let remaining = self.deadline.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                let mut err = ToolError::new(
                    ErrorCode::TimedOut,
                    format!("Meshy didn't finish the 3D model in time (task {id}). The generation may still be running and billed."),
                )
                .with_remediation(
                    "Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again: sending it again may charge you twice.",
                )
                .with_details(json!({super::BILLED: "maybe", "task_id": id}));
                err.retryable = false;
                return Err(err);
            }
            let delay = retry_after.map(|d| d.min(MAX_RETRY_AFTER)).unwrap_or(self.poll).min(remaining);
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
            let (next, next_retry) = self.poll_task(key, id)?;
            task = next;
            retry_after = next_retry;
        }
    }

    fn poll_task(&self, key: &str, id: &str) -> Result<(Value, Option<Duration>), ToolError> {
        let url = format!("{}/openapi/v2/tasks/{id}", self.base);
        let resp = agent(Duration::from_secs(60)).get(&url).header("Authorization", &format!("Bearer {key}")).call().map_err(|e| {
            let mut err = ToolError::new(
                ErrorCode::EngineMissing,
                format!("Couldn't check the Meshy 3D model task ({id}): {e}. The generation may still be running and billed."),
            )
            .with_remediation("Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again.")
            .with_details(json!({super::BILLED: "maybe", "task_id": id}));
            err.retryable = false;
            err
        })?;
        let status = resp.status().as_u16();
        let retry_after = parse_retry_after(&resp);
        let text = read_bounded_text(resp.into_body(), MAX_JSON);
        if (200..=299).contains(&status) {
            let text = text.map_err(Meshy::answer_error)?;
            let v: Value = serde_json::from_str(&text).map_err(|e| {
                let mut err = ToolError::new(
                    ErrorCode::GarbledOutput,
                    format!("Meshy's task status couldn't be read: {e}. The generation may still be running and billed."),
                )
                .with_remediation("Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again.")
                .with_details(json!({super::BILLED: "maybe", "task_id": id}));
                err.retryable = false;
                err
            })?;
            return Ok((v, retry_after));
        }
        let text = text.unwrap_or_default();
        let detail = error_detail(&text);
        let mut err = ToolError::new(
            ErrorCode::EngineMissing,
            format!("Meshy couldn't report the 3D model task ({status}): {detail}. The generation may still be running and billed."),
        )
        .with_remediation("Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again.")
        .with_details(json!({super::BILLED: "maybe", "task_id": id}));
        err.retryable = false;
        Err(err)
    }

    fn post_error(e: ureq::Error) -> ToolError {
        let before_sent = match &e {
            ureq::Error::ConnectionFailed | ureq::Error::HostNotFound => true,
            ureq::Error::Timeout(ureq::Timeout::Connect | ureq::Timeout::Resolve) => true,
            ureq::Error::Io(io) => matches!(io.kind(), std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound),
            _ => false,
        };
        if before_sent {
            return ToolError::new(ErrorCode::EngineMissing, format!("Couldn't reach Meshy: {e}"))
                .with_remediation("Check your internet connection and try again.");
        }
        let (code, what) = match &e {
            ureq::Error::Timeout(_) => (ErrorCode::TimedOut, "Meshy didn't answer in time"),
            ureq::Error::Io(io) if retry::interrupted(io) => (ErrorCode::ProgramFailed, "The call to Meshy was interrupted before it answered"),
            _ => (ErrorCode::ProgramFailed, "The call to Meshy failed before it answered"),
        };
        let mut err = ToolError::new(code, format!("{what}: {e}. The generation may already be running and billed."))
            .with_remediation("Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again: sending it again may charge you twice.")
            .with_details(json!({super::BILLED: "maybe"}));
        err.retryable = false;
        err
    }

    fn answer_error(e: String) -> ToolError {
        let mut err = ToolError::new(
            ErrorCode::ProgramFailed,
            format!("Meshy accepted the generation but its answer couldn't be read: {e}. The generation may already be running and billed."),
        )
        .with_remediation("Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again: sending it again may charge you twice.")
        .with_details(json!({super::BILLED: "maybe"}));
        err.retryable = false;
        err
    }
}

fn http_error(status: u16, text: &str) -> ToolError {
    let detail = error_detail(text);
    match status {
        401 | 403 => {
            ToolError::new(ErrorCode::BadSettings, "Meshy didn't accept the key.").with_remediation("Check the Meshy key in Settings → AI → Game assets.")
        }
        402 => ToolError::new(ErrorCode::OverLimit, "The Meshy account is out of credits.")
            .with_remediation("Add credits at Meshy (https://app.meshy.ai/api), then try again."),
        404 => ToolError::new(ErrorCode::BadSettings, format!("Meshy didn't find the endpoint ({status}): {detail}"))
            .with_remediation("Check the 3D model setting in Settings → Builds."),
        429 => ToolError::new(ErrorCode::OverLimit, format!("Meshy is rate limiting the generation ({status}): {detail}"))
            .with_remediation("Wait a moment, then try again.")
            .with_details(json!({"status": 429})),
        300..=399 => billed_status_error(ErrorCode::ProgramFailed, format!("Meshy redirected the generation request ({status}): {detail}")),
        408 | 504 => billed_status_error(ErrorCode::TimedOut, format!("Meshy didn't answer in time ({status}): {detail}")),
        500..=599 => billed_status_error(ErrorCode::EngineMissing, format!("Meshy failed while answering ({status}): {detail}")),
        _ => ToolError::new(ErrorCode::BadInput, format!("Meshy rejected the generation ({status}): {detail}"))
            .with_remediation("Check the picture and 3D model settings, then try again."),
    }
}

fn billed_status_error(code: ErrorCode, message: String) -> ToolError {
    let mut err = ToolError::new(code, format!("{message} The generation may already be running and billed."))
        .with_remediation("Check the task in your Meshy dashboard (https://app.meshy.ai/api) before trying again: sending it again may charge you twice.")
        .with_details(json!({super::BILLED: "maybe"}));
    err.retryable = false;
    err
}

fn error_detail(text: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(text)
        && let Some(msg) = v.get("message").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
    {
        return msg.chars().take(300).collect();
    }
    text.chars().take(300).collect()
}

fn parse_retry_after<T>(resp: &ureq::http::Response<T>) -> Option<Duration> {
    resp.headers().get("retry-after").and_then(|v| v.to_str().ok()).and_then(|s| s.trim().parse::<u64>().ok()).map(Duration::from_secs)
}

fn valid_task_id(id: &str) -> bool {
    !id.is_empty() && !id.contains('/') && !id.contains('\\') && !id.contains('?') && !id.contains('#') && !id.contains("..")
}

fn read_bounded_text(body: ureq::Body, max: u64) -> Result<String, String> {
    let mut bytes = Vec::new();
    body.into_reader().take(max + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > max {
        return Err(format!("response exceeded {max} bytes"));
    }
    String::from_utf8(bytes).map_err(|e| e.to_string())
}

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .user_agent(USER_AGENT)
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(timeout))
        .timeout_recv_body(Some(Duration::from_secs(10 * 60)))
        .build()
        .new_agent()
}

fn download(url: &str) -> Result<Vec<u8>, ToolError> {
    let resp = agent(Duration::from_secs(120))
        .get(url)
        .call()
        .map_err(|e| paid_file_error(ErrorCode::EngineMissing, url, format!("The generated file couldn't be downloaded: {e}")))?;
    if !resp.status().is_success() {
        return Err(paid_file_error(ErrorCode::EngineMissing, url, format!("Downloading the generated file failed ({}).", resp.status().as_u16())));
    }
    let mut bytes = Vec::new();
    resp.into_body()
        .into_reader()
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| paid_file_error(ErrorCode::EngineMissing, url, format!("The download of the generated file broke off: {e}")))?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(paid_file_error(ErrorCode::OverLimit, url, "The generated file is larger than 200 MB and wasn't downloaded.".to_string()));
    }
    Ok(bytes)
}

fn paid_file_error(code: ErrorCode, url: &str, message: String) -> ToolError {
    let mut err = ToolError::new(code, format!("{}. The generation was made and paid for.", message.trim_end_matches('.')));
    err.retryable = false;
    err.with_remediation(format!("The generated file is at {url}: open that address to download it, or check your connection."))
        .with_details(json!({"url": url, super::BILLED: "yes"}))
}

fn model_url(v: &Value) -> Option<String> {
    v.pointer("/output/model_urls/glb").and_then(Value::as_str).map(str::trim).filter(|u| !u.is_empty()).map(str::to_string)
}

fn unexpected(v: &Value) -> ToolError {
    let mut err = ToolError::new(ErrorCode::GarbledOutput, "Meshy didn't return a 3D model. The generation was made and paid for.")
        .with_remediation("Check the task in your Meshy dashboard (https://app.meshy.ai/api) before making it again: sending it again may charge you twice.")
        .with_details(json!({"answer": v.to_string().chars().take(500).collect::<String>(), super::BILLED: "yes"}));
    err.retryable = false;
    err
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{Catalogue, Shape};
    use craft_anything_platform::sync::Mutex;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Arc;

    fn serve(answers: Vec<(u16, String, Vec<u8>)>) -> (String, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s2 = seen.clone();
        std::thread::spawn(move || {
            for (status, extra_headers, body) in answers {
                let (mut stream, _) = l.accept().unwrap();
                let mut r = BufReader::new(stream.try_clone().unwrap());
                let mut head = String::new();
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    r.read_line(&mut line).unwrap();
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                    head.push_str(&line);
                    if line == "\r\n" {
                        break;
                    }
                }
                let mut req_body = vec![0; len];
                r.read_exact(&mut req_body).unwrap();
                s2.lock().unwrap().push(format!("{head}{}", String::from_utf8_lossy(&req_body)));
                write!(
                    stream,
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(&body).unwrap();
            }
        });
        (base, seen)
    }

    fn meshy_at(base: String) -> Meshy {
        Meshy { base, poll: Duration::ZERO, deadline: Duration::from_secs(5) }
    }

    #[test]
    fn textured_model_creates_polls_and_downloads_glb() {
        let dl_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dl_url = format!("http://{}/model.glb", dl_listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = dl_listener.accept().unwrap();
            let mut r = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
            }
            let glb = b"glTF meshy";
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: model/gltf-binary\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", glb.len()).unwrap();
            stream.write_all(glb).unwrap();
        });

        let (base, seen) = serve(vec![
            (202, String::new(), json!({"id": "task-123", "status": "PENDING"}).to_string().into_bytes()),
            (200, String::new(), json!({"id": "task-123", "status": "IN_PROGRESS", "progress": 50}).to_string().into_bytes()),
            (200, String::new(), json!({"id": "task-123", "status": "SUCCEEDED", "output": {"model_urls": {"glb": dl_url}}}).to_string().into_bytes()),
        ]);
        let c = Catalogue::built_in();
        let model = c.model_3d(Some("meshy-latest")).unwrap();
        let g = meshy_at(base)
            .generate(" msy-secret ", &AssetRequest::Model3d { model, image_url: "https://example.com/crate.png", textured: true, faces: 3000 })
            .unwrap();
        assert_eq!(g.bytes, b"glTF meshy");
        assert!((g.cost_usd - 0.60).abs() < 1e-9);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(seen[0].starts_with("POST /openapi/v2/image-to-3d "), "{}", seen[0]);
        assert!(seen[0].to_ascii_lowercase().contains("authorization: bearer msy-secret"), "{}", seen[0]);
        assert!(seen[0].to_ascii_lowercase().contains(&format!("user-agent: {}", USER_AGENT.to_ascii_lowercase())), "{}", seen[0]);
        assert!(seen[0].contains("\"ai_model\":\"latest\""), "{}", seen[0]);
        assert!(seen[0].contains("\"should_remesh\":true"), "{}", seen[0]);
        assert!(seen[0].contains("\"target_polycount\":3000"), "{}", seen[0]);
        assert!(seen[0].contains("\"should_texture\":true"), "{}", seen[0]);
        assert!(seen[0].contains("\"texture_model\":\"meshy-7\""), "{}", seen[0]);
        assert!(seen[0].contains("\"target_formats\":[\"glb\"]"), "{}", seen[0]);
        assert!(seen[1].starts_with("GET /openapi/v2/tasks/task-123 "), "{}", seen[1]);
        assert!(seen[2].starts_with("GET /openapi/v2/tasks/task-123 "), "{}", seen[2]);
    }

    #[test]
    fn untextured_model_omits_texture_model_and_clamps_faces() {
        let dl_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dl_url = format!("http://{}/model.glb", dl_listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = dl_listener.accept().unwrap();
            let mut r = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
            }
            let glb = b"glTF grey";
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", glb.len()).unwrap();
            stream.write_all(glb).unwrap();
        });

        let (base, seen) =
            serve(vec![(200, String::new(), json!({"id": "t-2", "status": "SUCCEEDED", "output": {"model_urls": {"glb": dl_url}}}).to_string().into_bytes())]);
        let c = Catalogue::built_in();
        let model = c.model_3d(Some("meshy-latest")).unwrap();
        let g =
            meshy_at(base).generate("msy-k", &AssetRequest::Model3d { model, image_url: "data:image/png;base64,AA==", textured: false, faces: 10 }).unwrap();
        assert_eq!(g.bytes, b"glTF grey");
        assert!((g.cost_usd - 0.40).abs() < 1e-9);
        let seen = seen.lock().unwrap();
        assert!(seen[0].contains("\"should_texture\":false"), "{}", seen[0]);
        assert!(!seen[0].contains("texture_model"), "{}", seen[0]);
        assert!(seen[0].contains("\"target_polycount\":100"), "faces clamped to minimum: {}", seen[0]);
    }

    #[test]
    fn image_request_is_not_supported() {
        let c = Catalogue::built_in();
        let img = c.image_model(None).unwrap();
        let err = Meshy::default().generate("k", &AssetRequest::Image { model: img, prompt: "a crate", shape: Shape::Square }).err().unwrap();
        assert_eq!(err.code, ErrorCode::NotSupported);
    }

    #[test]
    fn failed_task_surfaces_reason_and_is_not_billed() {
        let (base, _) = serve(vec![
            (202, String::new(), json!({"id": "t-fail", "status": "PENDING"}).to_string().into_bytes()),
            (200, String::new(), json!({"id": "t-fail", "status": "FAILED", "task_error": {"message": "image too small"}}).to_string().into_bytes()),
        ]);
        let c = Catalogue::built_in();
        let model = c.model_3d(Some("meshy-latest")).unwrap();
        let err =
            meshy_at(base).generate("k", &AssetRequest::Model3d { model, image_url: "https://example.com/a.png", textured: true, faces: 3000 }).err().unwrap();
        assert_eq!(err.code, ErrorCode::ProgramFailed);
        assert!(err.message.contains("image too small"), "{err:?}");
        assert!(err.details.as_ref().and_then(|d| d.get(super::super::BILLED)).is_none(), "Meshy refunds failed tasks");
    }

    #[test]
    fn http_errors_map_codes_and_billing_boundary() {
        let c = Catalogue::built_in();
        let model = c.model_3d(Some("meshy-latest")).unwrap();
        let req = AssetRequest::Model3d { model, image_url: "https://example.com/a.png", textured: true, faces: 3000 };

        for (status, expected_code, expect_billed) in [
            (401, ErrorCode::BadSettings, None),
            (402, ErrorCode::OverLimit, None),
            (429, ErrorCode::OverLimit, None),
            (500, ErrorCode::EngineMissing, Some("maybe")),
        ] {
            let (base, _) = serve(vec![(status, String::new(), json!({"message": "nope"}).to_string().into_bytes())]);
            let err = meshy_at(base).generate("k", &req).err().unwrap();
            assert_eq!(err.code, expected_code, "status {status}: {err:?}");
            assert_eq!(err.details.as_ref().and_then(|d| d[super::super::BILLED].as_str()), expect_billed, "status {status}: {err:?}");
            if status == 429 {
                assert_eq!(err.details.as_ref().and_then(|d| d["status"].as_u64()), Some(429));
            }
            if expect_billed.is_some() {
                assert!(!err.retryable, "status {status}: {err:?}");
            }
        }
    }

    #[test]
    fn failed_download_is_reported_as_billed() {
        let dl_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dl_url = format!("http://{}/model.glb", dl_listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = dl_listener.accept().unwrap();
            let mut r = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
            }
            write!(stream, "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
        });
        let (base, _) =
            serve(vec![(200, String::new(), json!({"id": "t-dl", "status": "SUCCEEDED", "output": {"model_urls": {"glb": dl_url}}}).to_string().into_bytes())]);
        let c = Catalogue::built_in();
        let model = c.model_3d(Some("meshy-latest")).unwrap();
        let err =
            meshy_at(base).generate("k", &AssetRequest::Model3d { model, image_url: "https://example.com/a.png", textured: true, faces: 3000 }).err().unwrap();
        assert_eq!(err.details.as_ref().and_then(|d| d[super::super::BILLED].as_str()), Some("yes"), "{err:?}");
        assert!(!err.retryable);
    }
}
