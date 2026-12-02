//! Bounded adapter for legacy byte-stream protocols over opaque transport data frames.
//!
//! Each outgoing byte slice is split into bounded `Frame::Data` records. Incoming data
//! records are reassembled as a byte stream, so existing readers can keep their own
//! length-prefixed protocol while the link moves between stream and message transports.
//! This adapter does not add encryption; wrap the underlying transport in `NoiseTransport`
//! before carrying private worker traffic.

use crate::{Frame, Transport, TransportError};
use std::collections::VecDeque;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Maximum payload carried in one typed data frame by this byte-stream adapter.
pub const MAX_DATA_FRAME_BYTES: usize = 1024 * 1024;

/// Ordered byte-stream view of a typed transport. One reader and one writer may operate
/// concurrently; reads and writes within each direction retain byte ordering.
pub struct ByteStream<T> {
    transport: Arc<T>,
    read: Mutex<ReadState>,
    write: Mutex<()>,
}

#[derive(Default)]
struct ReadState {
    incoming: VecDeque<u8>,
    eof: bool,
}

impl<T: Transport> ByteStream<T> {
    pub fn new(transport: T) -> Self {
        Self::shared(Arc::new(transport))
    }

    pub fn shared(transport: Arc<T>) -> Self {
        Self {
            transport,
            read: Mutex::new(ReadState::default()),
            write: Mutex::new(()),
        }
    }

    pub async fn write_all(&self, mut bytes: &[u8]) -> Result<(), TransportError> {
        let _write = self.write.lock().await;
        while !bytes.is_empty() {
            let n = bytes.len().min(MAX_DATA_FRAME_BYTES);
            self.transport
                .send(Frame::Data(bytes[..n].to_vec()))
                .await?;
            bytes = &bytes[n..];
        }
        Ok(())
    }

    /// Half-close the outgoing byte stream. Empty `Data` is reserved for EOF.
    pub async fn close_write(&self) -> Result<(), TransportError> {
        let _write = self.write.lock().await;
        self.transport.send(Frame::Data(Vec::new())).await
    }

    pub async fn read(&self, output: &mut [u8]) -> Result<usize, TransportError> {
        if output.is_empty() {
            return Ok(0);
        }
        let mut state = self.read.lock().await;
        self.read_locked(&mut state, output).await
    }

    async fn read_locked(
        &self,
        state: &mut ReadState,
        output: &mut [u8],
    ) -> Result<usize, TransportError> {
        while state.incoming.is_empty() && !state.eof {
            match self.transport.recv().await? {
                Frame::Data(bytes) if bytes.is_empty() => state.eof = true,
                Frame::Data(bytes) if bytes.len() <= MAX_DATA_FRAME_BYTES => {
                    state.incoming.extend(bytes);
                }
                Frame::Data(bytes) => {
                    return Err(TransportError::InvalidDataFrame(format!(
                        "{} bytes exceeds {MAX_DATA_FRAME_BYTES}",
                        bytes.len()
                    )));
                }
                Frame::Control(_) => {
                    return Err(TransportError::InvalidDataFrame(
                        "control message appeared in byte stream".into(),
                    ));
                }
            }
        }
        let n = output.len().min(state.incoming.len());
        let (front, back) = state.incoming.as_slices();
        let first = n.min(front.len());
        output[..first].copy_from_slice(&front[..first]);
        if first < n {
            output[first..n].copy_from_slice(&back[..n - first]);
        }
        state.incoming.drain(..n);
        Ok(n)
    }

    pub async fn read_exact(&self, mut output: &mut [u8]) -> Result<(), TransportError> {
        let mut state = self.read.lock().await;
        while !output.is_empty() {
            let n = self.read_locked(&mut state, output).await?;
            if n == 0 {
                return Err(TransportError::Closed);
            }
            output = &mut output[n..];
        }
        Ok(())
    }
}

/// Native blocking facade for existing `std::io` protocol readers and writers.
/// Split the returned halves across the worker's independent reader and writer threads.
/// These blocking halves must be used from native threads outside a Tokio runtime context.
#[cfg(not(target_arch = "wasm32"))]
pub struct BlockingByteStream<T: Transport + 'static> {
    stream: Arc<ByteStream<T>>,
}

#[cfg(not(target_arch = "wasm32"))]
pub struct BlockingReader<T: Transport + 'static> {
    stream: Arc<ByteStream<T>>,
}

#[cfg(not(target_arch = "wasm32"))]
pub struct BlockingWriter<T: Transport + 'static> {
    stream: Arc<ByteStream<T>>,
    closed: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Transport + 'static> BlockingByteStream<T> {
    /// Sends an encrypted control before the stream is split for byte pumps.
    pub fn send_control(&self, control: crate::Control) -> std::io::Result<()> {
        blocking_runtime()
            .block_on(self.stream.transport.send(Frame::Control(control)))
            .map_err(to_io_error)
    }

    /// Receives an encrypted control before the stream is split for byte pumps.
    pub fn recv_control(&self) -> std::io::Result<crate::Control> {
        match blocking_runtime()
            .block_on(self.stream.transport.recv())
            .map_err(to_io_error)?
        {
            Frame::Control(control) => Ok(control),
            Frame::Data(_) => Err(std::io::Error::other(
                "data frame received while waiting for typed control",
            )),
        }
    }

    pub fn new(transport: T) -> Self {
        Self {
            stream: Arc::new(ByteStream::new(transport)),
        }
    }

    pub fn split(self) -> (BlockingReader<T>, BlockingWriter<T>) {
        (
            BlockingReader {
                stream: Arc::clone(&self.stream),
            },
            BlockingWriter {
                stream: self.stream,
                closed: false,
            },
        )
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Transport + 'static> BlockingReader<T> {
    pub fn recv_control(&mut self) -> std::io::Result<crate::Control> {
        match blocking_runtime()
            .block_on(self.stream.transport.recv())
            .map_err(to_io_error)?
        {
            Frame::Control(control) => Ok(control),
            Frame::Data(_) => Err(std::io::Error::other(
                "data frame received while waiting for typed control",
            )),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Transport + 'static> BlockingWriter<T> {
    pub fn send_control(&mut self, control: crate::Control) -> std::io::Result<()> {
        if self.closed {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "transport byte stream is closed",
            ));
        }
        blocking_runtime()
            .block_on(self.stream.transport.send(Frame::Control(control)))
            .map_err(to_io_error)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Transport + 'static> std::io::Read for BlockingReader<T> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        blocking_runtime()
            .block_on(self.stream.read(buf))
            .map_err(to_io_error)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Transport + 'static> std::io::Write for BlockingWriter<T> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.closed {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "transport byte stream is closed",
            ));
        }
        blocking_runtime()
            .block_on(self.stream.write_all(buf))
            .map_err(to_io_error)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Transport + 'static> Drop for BlockingWriter<T> {
    fn drop(&mut self) {
        if !self.closed {
            let _ = blocking_runtime().block_on(self.stream.close_write());
            self.closed = true;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn to_io_error(error: TransportError) -> std::io::Error {
    if matches!(error, TransportError::Closed) {
        std::io::Error::new(std::io::ErrorKind::BrokenPipe, error)
    } else {
        std::io::Error::other(error)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn blocking_runtime() -> &'static tokio::runtime::Runtime {
    use std::sync::OnceLock;
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("create native transport runtime")
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub fn in_memory_websocket_pair_blocking(
    buffer_bytes: usize,
) -> (crate::BoxTransport, crate::BoxTransport) {
    let (client, worker) =
        blocking_runtime().block_on(crate::in_memory_websocket_pair(buffer_bytes));
    (
        crate::boxed_transport(client),
        crate::boxed_transport(worker),
    )
}

#[cfg(not(target_arch = "wasm32"))]
pub fn connect_websocket_blocking(
    endpoint: &str,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    let transport = blocking_runtime().block_on(crate::connect_websocket(endpoint))?;
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn accept_websocket_blocking(
    listener: std::net::TcpListener,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    listener
        .set_nonblocking(true)
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    let transport = blocking_runtime().block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener)
            .map_err(|e| TransportError::WebSocket(e.to_string()))?;
        crate::accept_websocket(&listener).await
    })?;
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn connect_noise_websocket_blocking(
    endpoint: &str,
    pinned_worker_key: &[u8; 32],
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    let transport = blocking_runtime().block_on(crate::connect_websocket(endpoint))?;
    let transport = blocking_runtime().block_on(crate::noise::NoiseTransport::connect(
        transport,
        pinned_worker_key,
    ))?;
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

/// [`connect_noise_websocket_blocking`] with a deadline on the connect + WebSocket upgrade +
/// Noise handshake (a direct link that is not reachable must fail fast so the caller can fall
/// back to the relay; an unreachable address can otherwise hang on SYN retries).
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_noise_websocket_timeout(
    endpoint: &str,
    pinned_worker_key: &[u8; 32],
    timeout: std::time::Duration,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    let transport = blocking_runtime().block_on(async {
        let t = tokio::time::timeout(timeout, async {
            let ws = crate::connect_websocket(endpoint).await?;
            crate::noise::NoiseTransport::connect(ws, pinned_worker_key).await
        })
        .await;
        match t {
            Ok(r) => r,
            Err(_) => Err(TransportError::WebSocket(format!("connect timed out after {} ms", timeout.as_millis()))),
        }
    })?;
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

/// Retry policy for the WebSocket connect phase of a coordinator relay.
#[derive(Clone, Copy, Debug)]
pub struct RetryPolicy {
    /// Total connect attempts (1 = no retry).
    pub max_attempts: u32,
    pub initial_backoff: std::time::Duration,
    pub max_backoff: std::time::Duration,
}

impl RetryPolicy {
    /// One attempt: the caller owns its retry loop.
    pub const NONE: Self = Self {
        max_attempts: 1,
        initial_backoff: std::time::Duration::from_millis(0),
        max_backoff: std::time::Duration::from_millis(0),
    };
    /// Doubling backoff from 100 ms to 2 s, for re-homing during a coordinator handoff.
    pub const RECONNECT: Self = Self {
        max_attempts: 20,
        initial_backoff: std::time::Duration::from_millis(100),
        max_backoff: std::time::Duration::from_secs(2),
    };
}

/// How a relay connect treats coordinator redirects and transient failures.
#[derive(Clone, Debug)]
pub struct RelayConnectOptions {
    /// Coordinator instance URLs the caller trusts with its bearer token besides the
    /// configured host (see `crate::cluster`). Never taken from a server response.
    pub trusted_peers: Vec<String>,
    pub retry: RetryPolicy,
}

impl Default for RelayConnectOptions {
    /// Trusted peers from `LATENT0_COORDINATOR_PEERS`; one attempt.
    fn default() -> Self {
        Self {
            trusted_peers: crate::cluster::trusted_peers_from_env(),
            retry: RetryPolicy::NONE,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
enum RelayConnectError {
    /// Non-101, non-redirect HTTP answer.
    Status(u16, String),
    /// Redirect refused by the trust rule, or a loop / hop limit.
    Redirect { message: String, transient: bool },
    Other(String),
    Io(String),
}

#[cfg(not(target_arch = "wasm32"))]
impl RelayConnectError {
    /// Transient while a coordinator cluster re-homes a worker: no idle relay yet or
    /// handoff fencing (503), misdirected (421), a redirect loop while instances disagree
    /// for a moment about the peer set (508 / loop / hop limit), or the instance is gone
    /// (I/O). An untrusted redirect or an auth/validation error is never retried.
    fn retryable(&self) -> bool {
        match self {
            Self::Status(status, _) => matches!(status, 421 | 429 | 502 | 503 | 504 | 508),
            Self::Redirect { transient, .. } => *transient,
            Self::Io(_) => true,
            Self::Other(_) => false,
        }
    }

    fn into_transport(self) -> TransportError {
        TransportError::WebSocket(match self {
            Self::Status(_, message)
            | Self::Redirect { message, .. }
            | Self::Other(message)
            | Self::Io(message) => message,
        })
    }
}

/// Opens the coordinator WebSocket for `role`, following cluster redirects under the rule
/// in `crate::cluster` (bounded hops, no scheme change, token only to trusted hosts).
#[cfg(not(target_arch = "wasm32"))]
async fn connect_relay_socket(
    endpoint: &str,
    bearer_token: &str,
    role: &'static str,
    trusted_peers: &[String],
) -> Result<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
    RelayConnectError,
> {
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::tungstenite::http::{StatusCode, header};
    let authorization: tokio_tungstenite::tungstenite::http::HeaderValue =
        format!("Bearer {bearer_token}")
            .parse()
            .map_err(|error| RelayConnectError::Other(format!("invalid bearer token: {error}")))?;
    let mut current = endpoint.to_owned();
    let mut visited = std::collections::BTreeSet::from([current.clone()]);
    let mut hops = 0;
    loop {
        let mut request = current
            .as_str()
            .into_client_request()
            .map_err(|error| RelayConnectError::Other(error.to_string()))?;
        request
            .headers_mut()
            .insert(header::AUTHORIZATION, authorization.clone());
        request.headers_mut().insert(
            "x-latent0-session-role",
            role.parse().expect("static header value is valid"),
        );
        if hops > 0 {
            request.headers_mut().insert(
                crate::cluster::REDIRECT_HOPS_HEADER,
                hops.to_string().parse().expect("digits are a valid header"),
            );
        }
        match tokio_tungstenite::connect_async_with_config(request, None, true).await {
            Ok((socket, _)) => return Ok(socket),
            Err(tokio_tungstenite::tungstenite::Error::Http(response))
                if matches!(
                    response.status(),
                    StatusCode::TEMPORARY_REDIRECT | StatusCode::PERMANENT_REDIRECT
                ) =>
            {
                if hops >= crate::cluster::MAX_COORDINATOR_REDIRECTS {
                    return Err(RelayConnectError::Redirect {
                        message: format!(
                            "too many coordinator redirects (> {})",
                            crate::cluster::MAX_COORDINATOR_REDIRECTS
                        ),
                        transient: true,
                    });
                }
                let location = response
                    .headers()
                    .get(header::LOCATION)
                    .and_then(|value| value.to_str().ok())
                    .ok_or_else(|| RelayConnectError::Redirect {
                        message: "coordinator redirect without Location".into(),
                        transient: false,
                    })?;
                let next =
                    crate::cluster::check_redirect(endpoint, &current, location, trusted_peers)
                        .map_err(|message| RelayConnectError::Redirect {
                            message,
                            transient: false,
                        })?;
                if !visited.insert(next.clone()) {
                    return Err(RelayConnectError::Redirect {
                        message: format!("coordinator redirect loop at {next}"),
                        transient: true,
                    });
                }
                current = next;
                hops += 1;
            }
            Err(tokio_tungstenite::tungstenite::Error::Http(response)) => {
                return Err(RelayConnectError::Status(
                    response.status().as_u16(),
                    format!("HTTP error: {}", response.status()),
                ));
            }
            Err(tokio_tungstenite::tungstenite::Error::Io(error)) => {
                return Err(RelayConnectError::Io(error.to_string()));
            }
            Err(error) => return Err(RelayConnectError::Other(error.to_string())),
        }
    }
}

/// `connect_relay_socket` under a retry policy (WebSocket connect phase only: waiting for
/// a client on an idle relay is not a failure and is never retried here).
#[cfg(not(target_arch = "wasm32"))]
fn connect_relay_transport(
    endpoint: &str,
    bearer_token: &str,
    role: &'static str,
    options: &RelayConnectOptions,
) -> Result<
    crate::WebSocketTransport<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
    TransportError,
> {
    let mut backoff = options.retry.initial_backoff;
    let mut attempt = 1;
    loop {
        match blocking_runtime().block_on(connect_relay_socket(
            endpoint,
            bearer_token,
            role,
            &options.trusted_peers,
        )) {
            Ok(socket) => {
                return Ok(crate::WebSocketTransport::new(socket)
                    .with_keepalive_on(blocking_runtime().handle(), std::time::Duration::from_secs(20)));
            }
            Err(error) if error.retryable() && attempt < options.retry.max_attempts => {
                std::thread::sleep(backoff);
                backoff = (backoff * 2).min(options.retry.max_backoff);
                attempt += 1;
            }
            Err(error) => return Err(error.into_transport()),
        }
    }
}

/// Opens an authenticated coordinator relay as a worker and accepts the client's
/// end-to-end Noise_NK handshake. The coordinator only forwards WebSocket frames.
/// Follows coordinator-cluster redirects (trusted peers from `LATENT0_COORDINATOR_PEERS`);
/// one attempt, the caller owns its reconnect loop.
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_relay_worker_blocking(
    endpoint: &str,
    bearer_token: &str,
    identity: &crate::noise::NoiseIdentity,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    connect_relay_worker_with(
        endpoint,
        bearer_token,
        identity,
        &RelayConnectOptions::default(),
    )
}

/// `connect_relay_worker_blocking` with explicit redirect trust and retry policy.
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_relay_worker_with(
    endpoint: &str,
    bearer_token: &str,
    identity: &crate::noise::NoiseIdentity,
    options: &RelayConnectOptions,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    let transport = connect_relay_transport(endpoint, bearer_token, "worker", options)?;
    let transport =
        blocking_runtime().block_on(crate::noise::NoiseTransport::accept(transport, identity))?;
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

/// Cancels a worker relay while connecting, waiting for a client, or exchanging frames.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Default)]
pub struct RelayShutdown(tokio::sync::watch::Sender<bool>);

#[cfg(not(target_arch = "wasm32"))]
impl RelayShutdown {
    pub fn cancel(&self) {
        self.0.send_replace(true);
    }

    async fn until_cancelled<T>(
        &self,
        operation: impl Future<Output = Result<T, TransportError>>,
    ) -> Result<T, TransportError> {
        use futures_util::future::{Either, select};
        let mut signal = self.0.subscribe();
        let cancelled = signal.wait_for(|value| *value);
        match select(std::pin::pin!(cancelled), std::pin::pin!(operation)).await {
            Either::Left(_) => Err(TransportError::Closed),
            Either::Right((result, _)) => result,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct ShutdownTransport<T> {
    inner: T,
    shutdown: RelayShutdown,
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Transport> Transport for ShutdownTransport<T> {
    async fn send(&self, frame: Frame) -> Result<(), TransportError> {
        self.shutdown.until_cancelled(self.inner.send(frame)).await
    }

    async fn recv(&self) -> Result<Frame, TransportError> {
        self.shutdown.until_cancelled(self.inner.recv()).await
    }
}

/// Opens a worker relay with the default redirect trust policy and a shutdown signal.
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_relay_worker_cancellable(
    endpoint: &str,
    bearer_token: &str,
    identity: &crate::noise::NoiseIdentity,
    shutdown: &RelayShutdown,
    on_open: impl FnOnce(),
) -> Result<(BlockingReader<crate::BoxTransport>, BlockingWriter<crate::BoxTransport>), TransportError> {
    let transport = blocking_runtime().block_on(shutdown.until_cancelled(async {
        let socket = connect_relay_socket(
            endpoint,
            bearer_token,
            "worker",
            &RelayConnectOptions::default().trusted_peers,
        )
        .await
        .map_err(RelayConnectError::into_transport)?;
        on_open();
        let transport = crate::WebSocketTransport::new(socket)
            .with_keepalive(std::time::Duration::from_secs(20));
        crate::noise::NoiseTransport::accept(transport, identity).await
    }))?;
    let transport = ShutdownTransport { inner: transport, shutdown: shutdown.clone() };
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

/// Opens a coordinator relay as a client and pins the worker's Noise identity.
/// Follows coordinator-cluster redirects (trusted peers from `LATENT0_COORDINATOR_PEERS`);
/// one attempt, the caller owns its retry loop.
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_relay_client_blocking(
    endpoint: &str,
    bearer_token: &str,
    pinned_worker_key: &[u8; 32],
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    connect_relay_client_with(
        endpoint,
        bearer_token,
        pinned_worker_key,
        &RelayConnectOptions::default(),
    )
}

/// `connect_relay_client_blocking` with explicit redirect trust and retry policy.
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_relay_client_with(
    endpoint: &str,
    bearer_token: &str,
    pinned_worker_key: &[u8; 32],
    options: &RelayConnectOptions,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    let transport = connect_relay_transport(endpoint, bearer_token, "client", options)?;
    let transport = blocking_runtime().block_on(crate::noise::NoiseTransport::connect(
        transport,
        pinned_worker_key,
    ))?;
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn accept_noise_websocket_blocking(
    listener: std::net::TcpListener,
    identity: &crate::noise::NoiseIdentity,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    listener
        .set_nonblocking(true)
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    let transport = blocking_runtime().block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener)
            .map_err(|e| TransportError::WebSocket(e.to_string()))?;
        crate::accept_websocket(&listener).await
    })?;
    let transport =
        blocking_runtime().block_on(crate::noise::NoiseTransport::accept(transport, identity))?;
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn accept_noise_websocket_stream_blocking(
    stream: std::net::TcpStream,
    identity: &crate::noise::NoiseIdentity,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    stream
        .set_nonblocking(true)
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    stream
        .set_nodelay(true)
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    let transport = blocking_runtime().block_on(async move {
        let stream = tokio::net::TcpStream::from_std(stream)
            .map_err(|e| TransportError::WebSocket(e.to_string()))?;
        let socket = tokio_tungstenite::accept_async(stream)
            .await
            .map_err(|e| TransportError::WebSocket(e.to_string()))?;
        Ok::<_, TransportError>(
            crate::WebSocketTransport::new(socket)
                .with_keepalive(std::time::Duration::from_secs(20)),
        )
    })?;
    let transport =
        blocking_runtime().block_on(crate::noise::NoiseTransport::accept(transport, identity))?;
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn accept_websocket_stream_blocking(
    stream: std::net::TcpStream,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
    ),
    TransportError,
> {
    stream
        .set_nonblocking(true)
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    stream
        .set_nodelay(true)
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    let transport = blocking_runtime().block_on(async move {
        let stream = tokio::net::TcpStream::from_std(stream)
            .map_err(|e| TransportError::WebSocket(e.to_string()))?;
        let socket = tokio_tungstenite::accept_async(stream)
            .await
            .map_err(|e| TransportError::WebSocket(e.to_string()))?;
        Ok::<_, TransportError>(
            crate::WebSocketTransport::new(socket)
                .with_keepalive(std::time::Duration::from_secs(20)),
        )
    })?;
    Ok(BlockingByteStream::new(crate::boxed_transport(transport)).split())
}

/// Bind a UDP socket, run STUN discovery to gather `[lan, reflexive]` candidates, and return
/// both the candidate list and the bound socket (keeping its NAT pinhole alive for punching).
#[cfg(not(target_arch = "wasm32"))]
pub fn bind_and_gather_udp_candidates_blocking(
    coordinator_http_url: Option<&str>,
    auth_token: Option<&str>,
    include_public_stun: bool,
    stun_timeout: std::time::Duration,
) -> Result<(std::net::UdpSocket, Vec<std::net::SocketAddr>), TransportError> {
    let std_sock = std::net::UdpSocket::bind("0.0.0.0:0")
        .map_err(|e| TransportError::WebSocket(format!("bind UDP socket: {e}")))?;
    std_sock
        .set_nonblocking(true)
        .map_err(|e| TransportError::WebSocket(format!("set UDP nonblocking: {e}")))?;
    let cloned = std_sock
        .try_clone()
        .map_err(|e| TransportError::WebSocket(format!("clone UDP socket: {e}")))?;
    let coord = coordinator_http_url.map(str::to_owned);
    let tok = auth_token.map(str::to_owned);
    let cands = blocking_runtime().block_on(async move {
        let tokio_sock = tokio::net::UdpSocket::from_std(cloned)
            .map_err(|e| TransportError::WebSocket(format!("tokio UDP socket: {e}")))?;
        let (coord_stuns, pub_stuns) =
            crate::nat::resolve_stun_servers_split(coord.as_deref(), include_public_stun).await;
        Ok::<_, TransportError>(
            crate::nat::gather_udp_candidates(&tokio_sock, &coord_stuns, &pub_stuns, tok.as_deref(), stun_timeout)
                .await,
        )
    })?;
    Ok((std_sock, cands))
}

/// Complete simultaneous UDP hole punching as the **client** and upgrade the punched socket to
/// a pinned Noise_NK [`BlockingByteStream`].
#[cfg(not(target_arch = "wasm32"))]
pub fn connect_noise_udp_blocking(
    socket: std::net::UdpSocket,
    peer_candidates: &[std::net::SocketAddr],
    punch_token: [u8; 16],
    conn_id: u64,
    worker_public_key: &[u8; 32],
    timeout: std::time::Duration,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
        std::net::SocketAddr,
    ),
    TransportError,
> {
    socket
        .set_nonblocking(true)
        .map_err(|e| TransportError::WebSocket(format!("set UDP nonblocking: {e}")))?;
    let cands = peer_candidates.to_vec();
    let pk = *worker_public_key;
    let (transport, peer) = blocking_runtime().block_on(async move {
        let tokio_sock = tokio::net::UdpSocket::from_std(socket)
            .map_err(|e| TransportError::WebSocket(format!("tokio UDP socket: {e}")))?;
        let peer = crate::nat::punch_udp_pair(&tokio_sock, &cands, &punch_token, timeout).await?;
        let udp = crate::nat::UdpFrameTransport::new(tokio_sock, peer, conn_id);
        let noise = tokio::time::timeout(
            std::time::Duration::from_secs(4),
            crate::noise::NoiseTransport::connect(udp, &pk),
        )
        .await
        .map_err(|_| TransportError::Noise("Noise handshake over UDP timed out".into()))??;
        Ok::<_, TransportError>((noise, peer))
    })?;
    let (r, w) = BlockingByteStream::new(crate::boxed_transport(transport)).split();
    Ok((r, w, peer))
}

/// Complete simultaneous UDP hole punching as the **worker** and accept a pinned Noise_NK
/// [`BlockingByteStream`] over the punched UDP socket.
#[cfg(not(target_arch = "wasm32"))]
pub fn accept_noise_udp_blocking(
    socket: std::net::UdpSocket,
    peer_candidates: &[std::net::SocketAddr],
    punch_token: [u8; 16],
    conn_id: u64,
    identity: &crate::noise::NoiseIdentity,
    timeout: std::time::Duration,
) -> Result<
    (
        BlockingReader<crate::BoxTransport>,
        BlockingWriter<crate::BoxTransport>,
        std::net::SocketAddr,
    ),
    TransportError,
> {
    socket
        .set_nonblocking(true)
        .map_err(|e| TransportError::WebSocket(format!("set UDP nonblocking: {e}")))?;
    let cands = peer_candidates.to_vec();
    let (transport, peer) = blocking_runtime().block_on(async move {
        let tokio_sock = tokio::net::UdpSocket::from_std(socket)
            .map_err(|e| TransportError::WebSocket(format!("tokio UDP socket: {e}")))?;
        let peer = crate::nat::punch_udp_pair(&tokio_sock, &cands, &punch_token, timeout).await?;
        let udp = crate::nat::UdpFrameTransport::new(tokio_sock, peer, conn_id);
        let noise = tokio::time::timeout(
            std::time::Duration::from_secs(4),
            crate::noise::NoiseTransport::accept(udp, identity),
        )
        .await
        .map_err(|_| TransportError::Noise("Noise accept over UDP timed out".into()))??;
        Ok::<_, TransportError>((noise, peer))
    })?;
    let (r, w) = BlockingByteStream::new(crate::boxed_transport(transport)).split();
    Ok((r, w, peer))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Control, in_process_pair};

    #[tokio::test]
    async fn byte_stream_reassembles_large_ordered_data() {
        let (client_transport, worker_transport) = in_process_pair(2);
        let client = ByteStream::new(client_transport);
        let worker = ByteStream::new(worker_transport);
        let sent: Vec<u8> = (0..MAX_DATA_FRAME_BYTES * 2 + 31)
            .map(|i| (i.wrapping_mul(37) & 0xff) as u8)
            .collect();
        let mut received = vec![0; sent.len()];
        let (write, read) = tokio::join!(client.write_all(&sent), worker.read_exact(&mut received));
        write.unwrap();
        read.unwrap();
        assert_eq!(received, sent);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn blocking_halves_preserve_bytes_and_half_close() {
        use std::io::{Read, Write};

        let (client_transport, worker_transport) = in_process_pair(2);
        let (mut client_reader, mut client_writer) =
            BlockingByteStream::new(client_transport).split();
        let (mut worker_reader, mut worker_writer) =
            BlockingByteStream::new(worker_transport).split();
        let sent: Vec<u8> = (0..MAX_DATA_FRAME_BYTES + 17)
            .map(|i| (i.wrapping_mul(29) & 0xff) as u8)
            .collect();
        let reply: Vec<u8> = (0..MAX_DATA_FRAME_BYTES + 31)
            .map(|i| (i.wrapping_mul(13) & 0xff) as u8)
            .collect();
        let expected_sent = sent.clone();
        let expected_reply = reply.clone();
        let mut received = vec![0; sent.len()];
        let mut received_reply = vec![0; reply.len()];

        let client_write = std::thread::spawn(move || {
            client_writer.write_all(&sent).unwrap();
        });
        let worker_write = std::thread::spawn(move || {
            worker_writer.write_all(&reply).unwrap();
        });
        let client_read = std::thread::spawn(move || {
            client_reader.read_exact(&mut received_reply).unwrap();
            assert_eq!(client_reader.read(&mut [0; 1]).unwrap(), 0);
            received_reply
        });
        worker_reader.read_exact(&mut received).unwrap();
        assert_eq!(worker_reader.read(&mut [0; 1]).unwrap(), 0);
        client_write.join().unwrap();
        worker_write.join().unwrap();
        assert_eq!(received, expected_sent);
        assert_eq!(client_read.join().unwrap(), expected_reply);
    }

    #[tokio::test]
    async fn byte_stream_rejects_control_frames() {
        let (sender, receiver) = in_process_pair(1);
        sender.send(Frame::Control(Control::Pause)).await.unwrap();
        let stream = ByteStream::new(receiver);
        assert!(matches!(
            stream.read(&mut [0; 1]).await,
            Err(TransportError::InvalidDataFrame(_))
        ));
    }

    /// Request/response rounds over a real loopback socket must not hit Nagle +
    /// delayed-ACK stalls (≈40 ms each on Linux); with TCP_NODELAY a round is sub-ms.
    #[test]
    fn noise_websocket_round_trips_are_not_delayed_by_nagle() {
        use std::io::{Read, Write};
        let identity = crate::noise::NoiseIdentity::generate().unwrap();
        let public = identity.public;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        const ROUNDS: usize = 50;
        const BYTES: usize = 20_000;
        let server = std::thread::spawn(move || {
            let (mut reader, mut writer) = accept_noise_websocket_blocking(listener, &identity).unwrap();
            let mut buf = vec![0; BYTES];
            for _ in 0..ROUNDS {
                reader.read_exact(&mut buf).unwrap();
                writer.write_all(&buf[..BYTES / 2]).unwrap();
                writer.write_all(&buf[BYTES / 2..]).unwrap();
            }
        });
        let (mut reader, mut writer) =
            connect_noise_websocket_blocking(&format!("ws://{address}/"), &public).unwrap();
        let mut buf = vec![7u8; BYTES];
        let started = std::time::Instant::now();
        for _ in 0..ROUNDS {
            writer.write_all(&buf[..100]).unwrap();
            writer.write_all(&buf[100..]).unwrap();
            reader.read_exact(&mut buf).unwrap();
        }
        let elapsed = started.elapsed();
        server.join().unwrap();
        // 50 rounds with stalls take >= 2 s; unstalled loopback takes a few ms.
        assert!(elapsed < std::time::Duration::from_millis(1000), "{ROUNDS} rounds took {elapsed:?}");
    }

    /// Minimal HTTP responder: answers every request on `listener` with `response`,
    /// recording each request head.
    fn http_responder(
        listener: std::net::TcpListener,
        response: String,
    ) -> std::sync::Arc<std::sync::Mutex<Vec<String>>> {
        use std::io::{Read as _, Write as _};
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = std::sync::Arc::clone(&seen);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                    head.push(byte[0]);
                }
                log.lock().unwrap().push(String::from_utf8_lossy(&head).into_owned());
                let _ = stream.write_all(response.as_bytes());
            }
        });
        seen
    }

    fn redirect_to(location: &str) -> String {
        format!("HTTP/1.1 307 Temporary Redirect\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    }

    fn no_retry() -> RelayConnectOptions {
        RelayConnectOptions { trusted_peers: vec![], retry: RetryPolicy::NONE }
    }

    #[test]
    fn shutdown_closes_an_idle_worker_relay() {
        use std::{sync::mpsc, time::Duration};

        let identity = crate::noise::NoiseIdentity::generate().unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut socket = tokio_tungstenite::tungstenite::accept(socket).unwrap();
            let error = socket.read().unwrap_err();
            // An idle relay never receives a client Noise handshake. Cancelling drops the
            // local WebSocket, so the peer sees EOF/reset rather than a read timeout.
            use tokio_tungstenite::tungstenite::Error;
            assert!(matches!(error, Error::Protocol(_) | Error::ConnectionClosed)
                || matches!(error, Error::Io(ref io) if io.kind() == std::io::ErrorKind::ConnectionReset));
        });
        let shutdown = RelayShutdown::default();
        let signal = shutdown.clone();
        let (open, opened) = mpsc::channel();
        let (done, stopped) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = connect_relay_worker_cancellable(
                &format!("ws://{address}/v1/workers/w/session"),
                "test-ticket", &identity, &signal, || open.send(()).unwrap(),
            );
            done.send(matches!(result, Err(TransportError::Closed))).unwrap();
        });
        opened.recv_timeout(Duration::from_secs(5)).unwrap();
        shutdown.cancel();
        assert!(stopped.recv_timeout(Duration::from_secs(3)).unwrap());
        worker.join().unwrap();
        server.join().unwrap();
    }

    #[tokio::test]
    async fn shutdown_interrupts_an_authenticated_transports_pending_read() {
        use std::time::Duration;

        let (_peer, inner) = in_process_pair(1);
        let shutdown = RelayShutdown::default();
        let transport = ShutdownTransport { inner, shutdown: shutdown.clone() };
        let reading = tokio::spawn(async move { transport.recv().await });
        tokio::task::yield_now().await;
        shutdown.cancel();
        let result = tokio::time::timeout(Duration::from_secs(2), reading).await.unwrap().unwrap();
        assert!(matches!(result, Err(TransportError::Closed)));
    }

    #[test]
    fn relay_connect_follows_a_trusted_redirect_with_token_and_hop_count() {
        // Target: a real WebSocket server that records the upgrade request headers.
        let target = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let target_port = target.local_addr().unwrap().port();
        let (headers_tx, headers_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (stream, _) = target.accept().unwrap();
            let callback = |request: &tokio_tungstenite::tungstenite::handshake::server::Request,
                            response| {
                let get = |name: &str| {
                    request.headers().get(name).and_then(|v| v.to_str().ok()).unwrap_or("").to_owned()
                };
                headers_tx
                    .send((get("authorization"), get("x-latent0-session-role"), get(crate::cluster::REDIRECT_HOPS_HEADER)))
                    .unwrap();
                Ok(response)
            };
            let mut socket = tokio_tungstenite::tungstenite::accept_hdr(stream, callback).unwrap();
            let _ = socket.read();
        });
        // Non-owner: redirects to the owner with an http:// Location (instances advertise
        // http(s) URLs); the client keeps the ws scheme.
        let front = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let front_port = front.local_addr().unwrap().port();
        let seen = http_responder(
            front,
            redirect_to(&format!("http://127.0.0.1:{target_port}/v1/workers/w/session")),
        );
        let socket = blocking_runtime()
            .block_on(connect_relay_socket(
                &format!("ws://127.0.0.1:{front_port}/v1/workers/w/session"),
                "secret",
                "client",
                &[],
            ))
            .unwrap();
        let (authorization, role, hops) = headers_rx.recv().unwrap();
        assert_eq!(authorization, "Bearer secret");
        assert_eq!(role, "client");
        assert_eq!(hops, "1");
        assert_eq!(seen.lock().unwrap().len(), 1);
        drop(socket);
    }

    #[test]
    fn relay_connect_refuses_untrusted_or_looping_redirects() {
        // A host other than the configured one, not listed as a peer: refused, and the
        // target never sees a connection (so never sees the token or the worker id).
        let elsewhere = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let elsewhere_port = elsewhere.local_addr().unwrap().port();
        let elsewhere_seen = http_responder(elsewhere, redirect_to("/"));
        let front = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let front_port = front.local_addr().unwrap().port();
        let _ = http_responder(front, redirect_to(&format!("http://localhost:{elsewhere_port}/x")));
        let error = connect_relay_transport(
            &format!("ws://127.0.0.1:{front_port}/x"),
            "secret",
            "worker",
            &RelayConnectOptions { trusted_peers: vec![], retry: RetryPolicy::RECONNECT },
        )
        .err()
        .expect("untrusted redirect must fail")
        .to_string();
        assert!(error.contains("refusing redirect"), "{error}");
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(elsewhere_seen.lock().unwrap().is_empty(), "token sent off-cluster");

        // Two instances that each think the other owns the worker: bounded, reported as a loop.
        let a = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let b = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (a_port, b_port) = (a.local_addr().unwrap().port(), b.local_addr().unwrap().port());
        let a_seen = http_responder(a, redirect_to(&format!("http://127.0.0.1:{b_port}/x")));
        let _ = http_responder(b, redirect_to(&format!("http://127.0.0.1:{a_port}/x")));
        let error = connect_relay_transport(&format!("ws://127.0.0.1:{a_port}/x"), "secret", "worker", &no_retry())
            .err()
            .expect("loop must fail")
            .to_string();
        assert!(error.contains("loop"), "{error}");
        assert_eq!(a_seen.lock().unwrap().len(), 1);

        // A chain of distinct redirects stops after MAX_COORDINATOR_REDIRECTS hops.
        let mut ports = Vec::new();
        let listeners: Vec<_> = (0..6).map(|_| std::net::TcpListener::bind("127.0.0.1:0").unwrap()).collect();
        for listener in &listeners {
            ports.push(listener.local_addr().unwrap().port());
        }
        let mut logs = Vec::new();
        for (index, listener) in listeners.into_iter().enumerate() {
            let next = ports[(index + 1) % ports.len()];
            logs.push(http_responder(listener, redirect_to(&format!("http://127.0.0.1:{next}/x"))));
        }
        let error = connect_relay_transport(&format!("ws://127.0.0.1:{}/x", ports[0]), "secret", "worker", &no_retry())
            .err()
            .expect("hop limit must fail")
            .to_string();
        assert!(error.contains("too many coordinator redirects"), "{error}");
        let contacted = logs.iter().filter(|log| !log.lock().unwrap().is_empty()).count();
        assert_eq!(contacted, crate::cluster::MAX_COORDINATOR_REDIRECTS + 1);
    }

    #[test]
    fn relay_connect_retries_transient_503_then_succeeds() {
        // First two attempts: 503 (owner fencing a handoff); then a WebSocket upgrade.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            use std::io::{Read as _, Write as _};
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buffer = [0u8; 2048];
                let _ = stream.read(&mut buffer);
                let _ = stream.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
            let (stream, _) = listener.accept().unwrap();
            let mut socket = tokio_tungstenite::tungstenite::accept(stream).unwrap();
            let _ = socket.read();
        });
        let options = RelayConnectOptions {
            trusted_peers: vec![],
            retry: RetryPolicy {
                max_attempts: 5,
                initial_backoff: std::time::Duration::from_millis(10),
                max_backoff: std::time::Duration::from_millis(40),
            },
        };
        let transport = connect_relay_transport(&format!("ws://127.0.0.1:{port}/x"), "t", "worker", &options);
        assert!(transport.is_ok());
        // Without retry, the 503 is reported (callers' own loops match on it).
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let _ = http_responder(listener, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".into());
        let error = connect_relay_transport(&format!("ws://127.0.0.1:{port}/x"), "t", "client", &no_retry())
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("503"), "{error}");
    }
}
