use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

const MAX_STDERR_LINES: usize = 30;
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(150);
const HEALTH_STARTUP_TIMEOUT: Duration = Duration::from_secs(25);
const BOOTSTRAP_STARTUP_TIMEOUT: Duration = Duration::from_secs(180);
const SHUTDOWN_WAIT_TIMEOUT: Duration = Duration::from_millis(2500);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnginePhase {
    Starting,
    Ready,
    Error,
    Stopped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareInfoDto {
    pub backend: String,
    pub torch_device: String,
    pub device_name: String,
    pub vram_total_mb: Option<u64>,
    pub vram_free_mb: Option<u64>,
    pub system_ram_total_mb: u64,
    pub system_ram_available_mb: u64,
    pub cpu_threads: u32,
    pub hardware_accel_detected: bool,
    pub note: Option<String>,
    #[serde(default)]
    pub onnx_providers: Vec<String>,
    #[serde(default)]
    pub openvino_available: bool,
    #[serde(default)]
    pub simd_flags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthPayload {
    pub status: String,
    pub service: String,
    pub version: String,
    pub python_version: String,
    pub pid: u32,
    pub uptime_seconds: f64,
    pub session_dir: String,
    #[serde(default)]
    pub hardware: Option<HardwareInfoDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStatus {
    pub phase: EnginePhase,
    pub port: Option<u16>,
    pub pid: Option<u32>,
    pub health_url: Option<String>,
    pub health: Option<HealthPayload>,
    pub error: Option<String>,
}

struct RunningChild {
    child: Child,
    pid: u32,
}

struct SidecarInner {
    generation: u64,
    status: EngineStatus,
    running: Option<RunningChild>,
    recent_stderr: Arc<Mutex<VecDeque<String>>>,
}

impl Drop for SidecarInner {
    fn drop(&mut self) {
        if let Some(proc_info) = self.running.take() {
            terminate_process_group(proc_info);
        }
    }
}

#[derive(Clone)]
pub struct SidecarManager {
    inner: Arc<Mutex<SidecarInner>>,
    http: reqwest::Client,
    http_long: reqwest::Client,
}

impl SidecarManager {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(600))
            .build()
            .expect("failed to construct reqwest client");
        let http_long = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(1800))
            .build()
            .expect("failed to construct long reqwest client");

        Self {
            inner: Arc::new(Mutex::new(SidecarInner {
                generation: 0,
                status: EngineStatus {
                    phase: EnginePhase::Stopped,
                    port: None,
                    pid: None,
                    health_url: None,
                    health: None,
                    error: None,
                },
                running: None,
                recent_stderr: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_STDERR_LINES))),
            })),
            http,
            http_long,
        }
    }

    pub fn base_url(&self) -> Result<String, String> {
        let guard = self.inner.lock().expect("sidecar mutex poisoned");
        if guard.status.phase != EnginePhase::Ready {
            return Err("El motor Python aún no está listo.".to_string());
        }
        let port = guard
            .status
            .port
            .ok_or_else(|| "Puerto del sidecar no disponible.".to_string())?;
        Ok(format!("http://127.0.0.1:{port}"))
    }

    pub async fn post_json<Req: serde::Serialize, Resp: serde::de::DeserializeOwned>(
        &self,
        endpoint: &str,
        body: &Req,
    ) -> Result<Resp, String> {
        let url = format!("{}{endpoint}", self.base_url()?);
        let resp = self
            .http_long
            .post(&url)
            .json(body)
            .send()
            .await
            .map_err(|e| format!("Error conectando con {endpoint}: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if status.as_u16() == 499 {
                return Err("CANCELLED:Procesamiento cancelado por el usuario.".to_string());
            }
            return Err(format!(
                "Sidecar {endpoint} devolvió HTTP {status}: {err_text}"
            ));
        }

        resp.json::<Resp>()
            .await
            .map_err(|e| format!("Respuesta JSON inválida en {endpoint}: {e}"))
    }

    pub async fn cancel_job(&self, job_id: &str) -> Result<(), String> {
        let url = format!("{}/cancel/{job_id}", self.base_url()?);
        let resp = self
            .http
            .post(&url)
            .send()
            .await
            .map_err(|e| format!("No se pudo enviar cancelación de '{job_id}': {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Error cancelando job ({status}): {text}"));
        }
        Ok(())
    }

    pub async fn get_json<Resp: serde::de::DeserializeOwned>(
        &self,
        endpoint: &str,
    ) -> Result<Resp, String> {
        let url = format!("{}{endpoint}", self.base_url()?);
        let resp = self
            .http_long
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("Error conectando con {endpoint}: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if status.as_u16() == 499 {
                return Err("CANCELLED:Procesamiento cancelado por el usuario.".to_string());
            }
            return Err(format!(
                "Sidecar {endpoint} devolvió HTTP {status}: {err_text}"
            ));
        }

        resp.json::<Resp>()
            .await
            .map_err(|e| format!("Respuesta JSON inválida en {endpoint}: {e}"))
    }

    pub fn status_snapshot(&self) -> EngineStatus {
        let guard = self.inner.lock().expect("sidecar mutex poisoned");
        guard.status.clone()
    }

    pub fn start(&self, app_handle: AppHandle) -> Result<(), String> {
        self.shutdown();

        let engine_dir = resolve_audio_engine_dir(&app_handle)?;
        let port = find_free_port()?;
        let health_url = format!("http://127.0.0.1:{port}/health");
        let (running, recent_stderr, is_bootstrap) = spawn_sidecar_process(&engine_dir, port)?;
        let pid = running.pid;

        let (generation, snapshot) = {
            let mut guard = self.inner.lock().expect("sidecar mutex poisoned");
            guard.generation = guard.generation.wrapping_add(1);
            guard.recent_stderr = Arc::clone(&recent_stderr);
            guard.running = Some(running);
            guard.status = EngineStatus {
                phase: EnginePhase::Starting,
                port: Some(port),
                pid: Some(pid),
                health_url: Some(health_url.clone()),
                health: None,
                error: None,
            };
            (guard.generation, guard.status.clone())
        };

        let _ = app_handle.emit("engine-status", &snapshot);
        let timeout = if is_bootstrap {
            BOOTSTRAP_STARTUP_TIMEOUT
        } else {
            HEALTH_STARTUP_TIMEOUT
        };
        self.spawn_health_watcher(app_handle, generation, port, health_url, timeout);
        Ok(())
    }

    pub async fn check_health_now(&self, app_handle: &AppHandle) -> EngineStatus {
        let (generation, health_url) = {
            let guard = self.inner.lock().expect("sidecar mutex poisoned");
            (guard.generation, guard.status.health_url.clone())
        };

        let Some(url) = health_url else {
            return self.status_snapshot();
        };

        let next_snapshot = match self.probe_health(&url).await {
            Ok(payload) => {
                let mut guard = self.inner.lock().expect("sidecar mutex poisoned");
                if guard.generation == generation {
                    guard.status.phase = EnginePhase::Ready;
                    guard.status.health = Some(payload);
                    guard.status.error = None;
                }
                guard.status.clone()
            }
            Err(err_msg) => {
                let mut guard = self.inner.lock().expect("sidecar mutex poisoned");
                if guard.generation == generation && guard.status.phase != EnginePhase::Stopped {
                    guard.status.phase = EnginePhase::Error;
                    guard.status.error = Some(err_msg);
                }
                guard.status.clone()
            }
        };

        let _ = app_handle.emit("engine-status", &next_snapshot);
        next_snapshot
    }

    pub fn shutdown(&self) {
        let running = {
            let mut guard = self.inner.lock().expect("sidecar mutex poisoned");
            guard.generation = guard.generation.wrapping_add(1);
            guard.status.phase = EnginePhase::Stopped;
            guard.status.health = None;
            guard.running.take()
        };

        if let Some(proc_info) = running {
            terminate_process_group(proc_info);
        }
    }

    fn spawn_health_watcher(
        &self,
        app_handle: AppHandle,
        generation: u64,
        _port: u16,
        health_url: String,
        timeout: Duration,
    ) {
        let manager = self.clone();
        tauri::async_runtime::spawn(async move {
            let deadline = Instant::now() + timeout;

            loop {
                if let Some(exit_error) = manager.check_early_exit(generation) {
                    let snapshot = manager.set_error(generation, exit_error);
                    if let Some(s) = snapshot {
                        let _ = app_handle.emit("engine-status", &s);
                    }
                    return;
                }

                if let Ok(payload) = manager.probe_health(&health_url).await {
                    let (port_opt, snapshot) = {
                        let mut guard = manager.inner.lock().expect("sidecar mutex poisoned");
                        if guard.generation != generation {
                            return;
                        }
                        guard.status.phase = EnginePhase::Ready;
                        guard.status.health = Some(payload);
                        guard.status.error = None;
                        (guard.status.port, guard.status.clone())
                    };
                    let _ = app_handle.emit("engine-status", &snapshot);
                    if let Some(port) = port_opt {
                        manager.spawn_progress_ws_relay(app_handle.clone(), generation, port);
                    }
                    return;
                }

                if Instant::now() >= deadline {
                    let tail = manager.stderr_tail(generation);
                    let msg = if tail.is_empty() {
                        format!("Timed out waiting for Python engine health at {health_url}")
                    } else {
                        format!(
                            "Timed out waiting for Python engine health at {health_url}: {tail}"
                        )
                    };
                    if let Some(s) = manager.set_error(generation, msg) {
                        let _ = app_handle.emit("engine-status", &s);
                    }
                    return;
                }

                tokio::time::sleep(HEALTH_POLL_INTERVAL).await;
            }
        });
    }

    async fn probe_health(&self, url: &str) -> Result<HealthPayload, String> {
        let response = self
            .http
            .get(url)
            .send()
            .await
            .map_err(|e| format!("Health request failed: {e}"))?;

        if !response.status().is_success() {
            return Err(format!("Health endpoint returned HTTP {}", response.status()));
        }

        let payload = response
            .json::<HealthPayload>()
            .await
            .map_err(|e| format!("Invalid /health JSON payload: {e}"))?;

        if payload.status != "ok" {
            return Err(format!("Unexpected health status: {}", payload.status));
        }

        Ok(payload)
    }

    fn check_early_exit(&self, generation: u64) -> Option<String> {
        let mut guard = self.inner.lock().expect("sidecar mutex poisoned");
        if guard.generation != generation {
            return None;
        }
        let recent_stderr = Arc::clone(&guard.recent_stderr);
        let running = guard.running.as_mut()?;

        match running.child.try_wait() {
            Ok(Some(status)) => {
                let tail = read_tail(&recent_stderr);
                if tail.is_empty() {
                    Some(format!("Python sidecar exited prematurely ({status})"))
                } else {
                    Some(format!(
                        "Python sidecar exited prematurely ({status}): {tail}"
                    ))
                }
            }
            Ok(None) => None,
            Err(err) => Some(format!("Failed to inspect sidecar process status: {err}")),
        }
    }

    fn stderr_tail(&self, generation: u64) -> String {
        let guard = self.inner.lock().expect("sidecar mutex poisoned");
        if guard.generation != generation {
            return String::new();
        }
        read_tail(&guard.recent_stderr)
    }

    fn set_error(&self, generation: u64, message: String) -> Option<EngineStatus> {
        let mut guard = self.inner.lock().expect("sidecar mutex poisoned");
        if guard.generation != generation {
            return None;
        }
        guard.status.phase = EnginePhase::Error;
        guard.status.error = Some(message);
        Some(guard.status.clone())
    }

    fn spawn_progress_ws_relay(&self, app_handle: AppHandle, generation: u64, port: u16) {
        let manager = self.clone();
        tauri::async_runtime::spawn(async move {
            use futures_util::StreamExt;
            use tokio_tungstenite::tungstenite::Message;

            let ws_url = format!("ws://127.0.0.1:{port}/ws/progress");
            loop {
                let is_active = {
                    let guard = manager.inner.lock().expect("sidecar mutex poisoned");
                    guard.generation == generation && guard.status.phase != EnginePhase::Stopped
                };
                if !is_active {
                    return;
                }

                match tokio_tungstenite::connect_async(&ws_url).await {
                    Ok((mut ws_stream, _)) => {
                        while let Some(msg_res) = ws_stream.next().await {
                            let still_valid = {
                                let guard = manager.inner.lock().expect("sidecar mutex poisoned");
                                guard.generation == generation
                                    && guard.status.phase != EnginePhase::Stopped
                            };
                            if !still_valid {
                                return;
                            }

                            match msg_res {
                                Ok(Message::Text(text)) => {
                                    if let Ok(json_val) =
                                        serde_json::from_str::<serde_json::Value>(text.as_str())
                                    {
                                        if json_val.get("type").and_then(|v| v.as_str())
                                            == Some("progress")
                                        {
                                            let _ = app_handle.emit("dsp-progress", &json_val);
                                        }
                                    }
                                }
                                Ok(Message::Close(_)) | Err(_) => break,
                                _ => {}
                            }
                        }
                    }
                    Err(_) => {}
                }

                tokio::time::sleep(Duration::from_millis(300)).await;
            }
        });
    }
}

fn read_tail(buf: &Arc<Mutex<VecDeque<String>>>) -> String {
    let guard = buf.lock().expect("stderr mutex poisoned");
    guard.iter().cloned().collect::<Vec<_>>().join(" | ")
}

fn spawn_log_drainer<R: std::io::Read + Send + 'static>(
    reader: R,
    tag: &'static str,
    capture: Option<Arc<Mutex<VecDeque<String>>>>,
) {
    std::thread::spawn(move || {
        let buf = BufReader::new(reader);
        for line in buf.lines().map_while(Result::ok) {
            eprintln!("[{tag}] {line}");
            if let Some(ref queue) = capture {
                let mut guard = queue.lock().expect("stderr mutex poisoned");
                if guard.len() >= MAX_STDERR_LINES {
                    guard.pop_front();
                }
                guard.push_back(line);
            }
        }
    });
}

fn terminate_process_group(mut proc_info: RunningChild) {
    #[cfg(unix)]
    {
        let pgid = -(proc_info.pid as libc::pid_t);
        // Send SIGTERM to the entire process group so both `uv` and `python`/`uvicorn` terminate cleanly.
        unsafe {
            libc::kill(pgid, libc::SIGTERM);
        }

        let deadline = Instant::now() + SHUTDOWN_WAIT_TIMEOUT;
        while Instant::now() < deadline {
            match proc_info.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(_) => break,
            }
        }

        unsafe {
            libc::kill(pgid, libc::SIGKILL);
        }
        let _ = proc_info.child.wait();
    }

    #[cfg(not(unix))]
    {
        let _ = proc_info.child.kill();
        let _ = proc_info.child.wait();
    }
}

fn find_free_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed to allocate ephemeral port on 127.0.0.1: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to read bound ephemeral port: {e}"))?
        .port();
    Ok(port)
}

fn resolve_uv_binary() -> Option<PathBuf> {
    if let Some(path_env) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let candidate = dir.join("uv");
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }

    if let Some(home) = std::env::var_os("HOME") {
        let home_path = PathBuf::from(home);
        for rel in [".local/bin/uv", ".cargo/bin/uv"] {
            let candidate = home_path.join(rel);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }

    for sys_path in ["/usr/local/bin/uv", "/usr/bin/uv"] {
        let candidate = PathBuf::from(sys_path);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }

    None
}

fn is_executable_file(path: &Path) -> bool {
    std::fs::metadata(path).map(|m| m.is_file()).unwrap_or(false)
}

fn xdg_user_venv_dir() -> Option<PathBuf> {
    if let Some(data_home) = std::env::var_os("XDG_DATA_HOME") {
        if !data_home.is_empty() {
            return Some(PathBuf::from(data_home).join("voicestudio").join("venv"));
        }
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".local/share/voicestudio/venv"))
}

fn resolve_audio_engine_dir(app_handle: &AppHandle) -> Result<PathBuf, String> {
    use tauri::Manager;

    let mut candidates: Vec<PathBuf> = Vec::new();

    if !cfg!(debug_assertions) {
        if let Ok(resource_dir) = app_handle.path().resource_dir() {
            candidates.push(resource_dir.join("audio-engine"));
        }
        if let Ok(exe_path) = std::env::current_exe() {
            if let Some(exe_dir) = exe_path.parent() {
                candidates.push(exe_dir.join("audio-engine"));
            }
        }
    }

    if let Ok(manifest_parent) = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.join("audio-engine"))
        .ok_or(())
    {
        candidates.push(manifest_parent);
    }

    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("audio-engine"));
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.join("audio-engine"));
        }
    }

    if let Ok(resource_dir) = app_handle.path().resource_dir() {
        candidates.push(resource_dir.join("audio-engine"));
    }

    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(home).join(".local/share/voicestudio/audio-engine"));
    }

    for dir in &candidates {
        if dir.join("server.py").is_file() && dir.join("pyproject.toml").is_file() {
            return Ok(dir.clone());
        }
        if is_executable_file(&dir.join("voicestudio-engine")) {
            return Ok(dir.clone());
        }
    }

    Err(format!(
        "No se encontró audio-engine con server.py. Rutas comprobadas: {:?}",
        candidates
    ))
}

fn spawn_sidecar_process(
    engine_dir: &Path,
    port: u16,
) -> Result<(RunningChild, Arc<Mutex<VecDeque<String>>>, bool), String> {
    let port_str = port.to_string();
    let standalone_bin = engine_dir.join("voicestudio-engine");
    let local_venv_py = engine_dir.join(".venv/bin/python");
    let xdg_venv_dir = xdg_user_venv_dir();
    let xdg_venv_py = xdg_venv_dir.as_ref().map(|v| v.join("bin/python"));

    let mut is_bootstrap = false;
    let (launch_label, mut cmd) = if is_executable_file(&standalone_bin) {
        let mut c = Command::new(&standalone_bin);
        c.args(["--host", "127.0.0.1", "--port", &port_str]);
        (standalone_bin.display().to_string(), c)
    } else if is_executable_file(&local_venv_py) {
        let mut c = Command::new(&local_venv_py);
        c.args(["server.py", "--host", "127.0.0.1", "--port", &port_str]);
        (local_venv_py.display().to_string(), c)
    } else if xdg_venv_py.as_ref().is_some_and(|p| is_executable_file(p)) {
        let py = xdg_venv_py.unwrap();
        let mut c = Command::new(&py);
        c.args(["server.py", "--host", "127.0.0.1", "--port", &port_str]);
        (py.display().to_string(), c)
    } else if let Some(uv_bin) = resolve_uv_binary() {
        let mut c = Command::new(&uv_bin);
        c.arg("run");
        if engine_dir.join(".venv").is_dir() {
            c.arg("--no-sync");
        } else if let Some(ref xdg_venv) = xdg_venv_dir {
            is_bootstrap = true;
            let _ = std::fs::create_dir_all(xdg_venv.parent().unwrap_or(xdg_venv));
            c.env("UV_PROJECT_ENVIRONMENT", xdg_venv);
        }
        c.args([
            "--project",
            engine_dir
                .to_str()
                .ok_or_else(|| "audio-engine path contains invalid UTF-8".to_string())?,
            "python",
            "server.py",
            "--host",
            "127.0.0.1",
            "--port",
            &port_str,
        ]);
        (uv_bin.display().to_string(), c)
    } else if let Some(ref xdg_venv) = xdg_venv_dir {
        is_bootstrap = true;
        let _ = std::fs::create_dir_all(xdg_venv.parent().unwrap_or(xdg_venv));
        let mut c = Command::new("sh");
        let venv_str = xdg_venv.to_string_lossy();
        let eng_str = engine_dir.to_string_lossy();
        let script = format!(
            "if [ ! -x '{venv_str}/bin/python' ]; then python3 -m venv '{venv_str}' && '{venv_str}/bin/pip' install -q --upgrade pip && '{venv_str}/bin/pip' install -q -e '{eng_str}'; fi && exec '{venv_str}/bin/python' '{eng_str}/server.py' --host 127.0.0.1 --port {port_str}"
        );
        c.args(["-c", &script]);
        ("python3-bootstrap".to_string(), c)
    } else {
        let mut c = Command::new("python3");
        c.args(["server.py", "--host", "127.0.0.1", "--port", &port_str]);
        ("python3".to_string(), c)
    };

    cmd.current_dir(engine_dir)
        .env("PYTHONUNBUFFERED", "1")
        .env("UV_NO_PROGRESS", "1")
        .env("VOICESTUDIO_SESSION_DIR", crate::audio::session_dir_path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
        unsafe {
            cmd.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }
    }

    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "Failed to launch Python sidecar via '{launch_label}': {e}"
        )
    })?;
    let pid = child.id();

    let recent_stderr = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_STDERR_LINES)));
    if let Some(stdout) = child.stdout.take() {
        spawn_log_drainer(stdout, "sidecar:stdout", None);
    }
    if let Some(stderr) = child.stderr.take() {
        spawn_log_drainer(stderr, "sidecar:stderr", Some(Arc::clone(&recent_stderr)));
    }

    Ok((RunningChild { child, pid }, recent_stderr, is_bootstrap))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_non_zero_ephemeral_port() {
        let port = find_free_port().expect("should bind ephemeral localhost port");
        assert!(port > 0);
    }

    #[test]
    fn sidecar_starts_serves_health_and_terminates_cleanly() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio current_thread runtime");
        rt.block_on(async {
            let engine_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .expect("src-tauri parent")
                .join("audio-engine");
            assert!(engine_dir.join("server.py").is_file());

            let port = find_free_port().expect("free port");
            let (running, _stderr, _) =
                spawn_sidecar_process(&engine_dir, port).expect("spawn sidecar");
            let uv_pid = running.pid;
            let manager = SidecarManager::new();
            {
                let mut guard = manager.inner.lock().unwrap();
                guard.running = Some(running);
            }

            let url = format!("http://127.0.0.1:{port}/health");
            let deadline = Instant::now() + Duration::from_secs(15);
            let mut payload = None;
            while Instant::now() < deadline {
                if let Ok(resp) = manager.probe_health(&url).await {
                    payload = Some(resp);
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }

            let health = payload.expect("sidecar /health should become ready");
            assert_eq!(health.status, "ok");
            assert_eq!(health.service, "voicestudio-audio-engine");
            assert!(health.python_version.starts_with("3.11"));

            let python_pid = health.pid;
            manager.shutdown();

            // Give OS a brief moment to complete process teardown, then confirm neither uv nor python survives.
            tokio::time::sleep(Duration::from_millis(150)).await;
            #[cfg(unix)]
            unsafe {
                assert_ne!(
                    libc::kill(python_pid as libc::pid_t, 0),
                    0,
                    "python sidecar PID {python_pid} should not remain alive after shutdown"
                );
                assert_ne!(
                    libc::kill(uv_pid as libc::pid_t, 0),
                    0,
                    "uv wrapper PID {uv_pid} should not remain alive after shutdown"
                );
            }
        });
    }
}
