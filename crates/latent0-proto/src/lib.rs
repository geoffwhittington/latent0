//! Versioned control messages and an opaque-frame transport boundary.
//!
//! Data frames are intentionally uninterpreted. Callers must apply the existing end-to-end
//! channel before sending private shares or computation payloads.

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use thiserror::Error;
use tokio::sync::{Mutex, mpsc};
use tokio_tungstenite::{WebSocketStream, tungstenite::Message};

pub const PROTOCOL_VERSION: u16 = 1;

pub mod byte_stream;
pub mod cluster;
pub mod execution_path;
#[cfg(not(target_arch = "wasm32"))]
pub mod nat;
pub mod noise;
pub mod ticket;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "body", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Control {
    Hello {
        identity: String,
        capabilities: Vec<String>,
        max_memory_bytes: u64,
    },
    Job {
        job_id: String,
        lease_ms: u64,
    },
    Ready {
        job_id: String,
    },
    Round {
        job_id: String,
        round: u32,
    },
    Receipt {
        job_id: String,
        receipt: Vec<u8>,
    },
    Heartbeat {
        available: bool,
        stats: serde_json::Value,
    },
    Pause,
    Resume,
    Credit {
        event_id: String,
        units: u64,
    },
    Stats {
        values: serde_json::Value,
    },
    /// Direct links only (no relay): the client's API-minted session ticket for this worker,
    /// sent inside the Noise channel after HELLO; the worker serves the session only if its
    /// coordinator confirms the ticket (the relay path is gated by the coordinator itself).
    Ticket {
        ticket: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ControlEnvelope {
    pub version: u16,
    pub message: Control,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    Control(Control),
    Data(Vec<u8>),
}

#[derive(Debug, Error)]
pub enum TransportError {
    #[error("transport is closed")]
    Closed,
    #[error("unsupported protocol version {0}")]
    UnsupportedVersion(u16),
    #[error("invalid control message: {0}")]
    InvalidControl(#[from] serde_json::Error),
    #[error("websocket error: {0}")]
    WebSocket(String),
    #[error("Noise transport error: {0}")]
    Noise(String),
    #[error("invalid byte-stream data frame: {0}")]
    InvalidDataFrame(String),
}

/// Ordered bidirectional stream of control messages and opaque data frames.
pub trait Transport: Send + Sync {
    fn send(&self, frame: Frame) -> impl Future<Output = Result<(), TransportError>> + Send;
    fn recv(&self) -> impl Future<Output = Result<Frame, TransportError>> + Send;

    /// Send a contiguous batch of frames with a single flush when the transport supports it.
    fn send_batch(
        &self,
        frames: Vec<Frame>,
    ) -> impl Future<Output = Result<(), TransportError>> + Send {
        async move {
            for frame in frames {
                self.send(frame).await?;
            }
            Ok(())
        }
    }
}

/// Object-safe transport surface for native adapters that choose an endpoint at runtime.
pub trait DynTransport: Send + Sync {
    fn send_boxed<'a>(
        &'a self,
        frame: Frame,
    ) -> Pin<Box<dyn Future<Output = Result<(), TransportError>> + Send + 'a>>;
    fn send_batch_boxed<'a>(
        &'a self,
        frames: Vec<Frame>,
    ) -> Pin<Box<dyn Future<Output = Result<(), TransportError>> + Send + 'a>>;
    fn recv_boxed<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<Frame, TransportError>> + Send + 'a>>;
}

impl<T: Transport + 'static> DynTransport for T {
    fn send_boxed<'a>(
        &'a self,
        frame: Frame,
    ) -> Pin<Box<dyn Future<Output = Result<(), TransportError>> + Send + 'a>> {
        Box::pin(Transport::send(self, frame))
    }

    fn send_batch_boxed<'a>(
        &'a self,
        frames: Vec<Frame>,
    ) -> Pin<Box<dyn Future<Output = Result<(), TransportError>> + Send + 'a>> {
        Box::pin(Transport::send_batch(self, frames))
    }

    fn recv_boxed<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<Frame, TransportError>> + Send + 'a>> {
        Box::pin(Transport::recv(self))
    }
}

pub type BoxTransport = Box<dyn DynTransport>;

impl Transport for BoxTransport {
    async fn send(&self, frame: Frame) -> Result<(), TransportError> {
        self.as_ref().send_boxed(frame).await
    }

    async fn send_batch(&self, frames: Vec<Frame>) -> Result<(), TransportError> {
        self.as_ref().send_batch_boxed(frames).await
    }

    async fn recv(&self) -> Result<Frame, TransportError> {
        self.as_ref().recv_boxed().await
    }
}

pub fn boxed_transport<T: Transport + 'static>(transport: T) -> BoxTransport {
    Box::new(transport)
}

pub fn encode_control(message: Control) -> Result<Vec<u8>, TransportError> {
    serde_json::to_vec(&ControlEnvelope {
        version: PROTOCOL_VERSION,
        message,
    })
    .map_err(Into::into)
}

pub fn decode_control(bytes: &[u8]) -> Result<Control, TransportError> {
    let envelope: ControlEnvelope = serde_json::from_slice(bytes)?;
    if envelope.version != PROTOCOL_VERSION {
        return Err(TransportError::UnsupportedVersion(envelope.version));
    }
    Ok(envelope.message)
}

/// Creates two connected in-process endpoints. Bounded queues provide backpressure.
pub fn in_process_pair(capacity: usize) -> (InProcessTransport, InProcessTransport) {
    let capacity = capacity.max(1);
    let (a_tx, a_rx) = mpsc::channel(capacity);
    let (b_tx, b_rx) = mpsc::channel(capacity);
    (
        InProcessTransport {
            tx: a_tx,
            rx: Mutex::new(b_rx),
        },
        InProcessTransport {
            tx: b_tx,
            rx: Mutex::new(a_rx),
        },
    )
}

pub struct InProcessTransport {
    tx: mpsc::Sender<Frame>,
    rx: Mutex<mpsc::Receiver<Frame>>,
}

/// WebSocket adapter: text frames carry versioned JSON controls; binary frames stay opaque.
pub struct WebSocketTransport<S> {
    sink: std::sync::Arc<Mutex<futures_util::stream::SplitSink<WebSocketStream<S>, Message>>>,
    stream: Mutex<futures_util::stream::SplitStream<WebSocketStream<S>>>,
}

/// Opens a native `ws://` endpoint. Callers should wrap this transport in
/// `NoiseTransport` with a pinned worker identity before sending private frames.
#[cfg(not(target_arch = "wasm32"))]
pub async fn connect_websocket(
    endpoint: &str,
) -> Result<
    WebSocketTransport<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
    TransportError,
> {
    // Interactive request/response rounds: never let Nagle hold back a small frame.
    let (socket, _) = tokio_tungstenite::connect_async_with_config(endpoint, None, true)
        .await
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    Ok(WebSocketTransport::new(socket).with_keepalive(std::time::Duration::from_secs(20)))
}

/// Accepts one native WebSocket connection from an already-bound TCP listener.
/// The listener lifecycle and endpoint authorization belong to the hosting service.
#[cfg(not(target_arch = "wasm32"))]
pub async fn accept_websocket(
    listener: &tokio::net::TcpListener,
) -> Result<WebSocketTransport<tokio::net::TcpStream>, TransportError> {
    let (stream, _) = listener
        .accept()
        .await
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    stream
        .set_nodelay(true)
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    let socket = tokio_tungstenite::accept_async(stream)
        .await
        .map_err(|e| TransportError::WebSocket(e.to_string()))?;
    Ok(WebSocketTransport::new(socket).with_keepalive(std::time::Duration::from_secs(20)))
}

impl<S> WebSocketTransport<S>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send,
{
    pub fn new(socket: WebSocketStream<S>) -> Self {
        let (sink, stream) = socket.split();
        Self {
            sink: std::sync::Arc::new(Mutex::new(sink)),
            stream: Mutex::new(stream),
        }
    }

    /// Spawns a lightweight background WebSocket Ping keepalive tied to this transport's
    /// lifetime. Keeps reverse proxies (Cloudflare / Caddy) and NAT gateways from dropping
    /// active worker connections during long synchronous shard downloads or Freivalds setup.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_keepalive(self, interval: std::time::Duration) -> Self
    where
        S: 'static,
    {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            return self.with_keepalive_on(&handle, interval);
        }
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_keepalive_on(
        self,
        handle: &tokio::runtime::Handle,
        interval: std::time::Duration,
    ) -> Self
    where
        S: 'static,
    {
        let weak_sink = std::sync::Arc::downgrade(&self.sink);
        handle.spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker.tick().await; // consume immediate first tick
            loop {
                ticker.tick().await;
                let Some(sink) = weak_sink.upgrade() else {
                    break;
                };
                // Avoid stalling behind an active large write; if the sink is busy sending
                // data right now, the connection is already active.
                if let Ok(mut guard) = sink.try_lock() {
                    if guard.send(Message::Ping(Default::default())).await.is_err() {
                        break;
                    }
                }
            }
        });
        self
    }
}

/// Creates two endpoints using actual WebSocket frame encoding over an in-memory duplex
/// stream. Native transport tests and local worker adapters use this without opening a port.
#[cfg(not(target_arch = "wasm32"))]
pub async fn in_memory_websocket_pair(
    buffer_bytes: usize,
) -> (
    WebSocketTransport<tokio::io::DuplexStream>,
    WebSocketTransport<tokio::io::DuplexStream>,
) {
    use tokio_tungstenite::tungstenite::protocol::Role;

    let (client_io, worker_io) = tokio::io::duplex(buffer_bytes.max(1));
    let client = WebSocketStream::from_raw_socket(client_io, Role::Client, None).await;
    let worker = WebSocketStream::from_raw_socket(worker_io, Role::Server, None).await;
    (
        WebSocketTransport::new(client),
        WebSocketTransport::new(worker),
    )
}

impl<S> Transport for WebSocketTransport<S>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send,
{
    async fn send(&self, frame: Frame) -> Result<(), TransportError> {
        let message = match frame {
            Frame::Control(control) => {
                let encoded = encode_control(control)?;
                Message::Text(String::from_utf8(encoded).expect("JSON is UTF-8").into())
            }
            Frame::Data(bytes) => Message::Binary(bytes.into()),
        };
        self.sink
            .lock()
            .await
            .send(message)
            .await
            .map_err(|err| TransportError::WebSocket(err.to_string()))
    }

    async fn send_batch(&self, frames: Vec<Frame>) -> Result<(), TransportError> {
        if frames.is_empty() {
            return Ok(());
        }
        let mut messages = Vec::with_capacity(frames.len());
        for frame in frames {
            messages.push(match frame {
                Frame::Control(control) => {
                    let encoded = encode_control(control)?;
                    Message::Text(String::from_utf8(encoded).expect("JSON is UTF-8").into())
                }
                Frame::Data(bytes) => Message::Binary(bytes.into()),
            });
        }
        let mut sink = self.sink.lock().await;
        for message in messages {
            sink.feed(message)
                .await
                .map_err(|err| TransportError::WebSocket(err.to_string()))?;
        }
        sink.flush()
            .await
            .map_err(|err| TransportError::WebSocket(err.to_string()))
    }

    async fn recv(&self) -> Result<Frame, TransportError> {
        let mut stream = self.stream.lock().await;
        loop {
            match stream.next().await {
                Some(Ok(Message::Text(text))) => {
                    return decode_control(text.as_bytes()).map(Frame::Control);
                }
                Some(Ok(Message::Binary(bytes))) => return Ok(Frame::Data(bytes.to_vec())),
                Some(Ok(Message::Ping(payload))) => {
                    if let Ok(mut sink) = self.sink.try_lock() {
                        let _ = sink.send(Message::Pong(payload)).await;
                    }
                    continue;
                }
                Some(Ok(Message::Pong(_))) => continue,
                Some(Ok(Message::Close(_))) | None => return Err(TransportError::Closed),
                Some(Ok(_)) => continue,
                Some(Err(err)) => return Err(TransportError::WebSocket(err.to_string())),
            }
        }
    }
}

impl Transport for InProcessTransport {
    async fn send(&self, frame: Frame) -> Result<(), TransportError> {
        self.tx
            .send(frame)
            .await
            .map_err(|_| TransportError::Closed)
    }

    async fn recv(&self) -> Result<Frame, TransportError> {
        self.rx
            .lock()
            .await
            .recv()
            .await
            .ok_or(TransportError::Closed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct TamperTransport<T> {
        inner: T,
        armed: Arc<AtomicBool>,
    }

    impl<T: Transport> Transport for TamperTransport<T> {
        async fn send(&self, mut frame: Frame) -> Result<(), TransportError> {
            if self.armed.load(Ordering::SeqCst)
                && let Frame::Data(bytes) = &mut frame
                && let Some(last) = bytes.last_mut()
            {
                *last ^= 0x80;
            }
            self.inner.send(frame).await
        }

        async fn recv(&self) -> Result<Frame, TransportError> {
            self.inner.recv().await
        }
    }

    #[tokio::test]
    async fn in_process_preserves_opaque_frames_and_order() {
        let (client, worker) = in_process_pair(2);
        client.send(Frame::Data(vec![0, 255, 1])).await.unwrap();
        client
            .send(Frame::Control(Control::Ready { job_id: "j".into() }))
            .await
            .unwrap();
        assert_eq!(worker.recv().await.unwrap(), Frame::Data(vec![0, 255, 1]));
        assert_eq!(
            worker.recv().await.unwrap(),
            Frame::Control(Control::Ready { job_id: "j".into() })
        );
    }

    #[test]
    fn control_envelope_is_versioned() {
        let msg = Control::Pause;
        assert_eq!(
            decode_control(&encode_control(msg.clone()).unwrap()).unwrap(),
            msg
        );
        let bad = br#"{"version":99,"message":{"type":"PAUSE"}}"#;
        assert!(matches!(
            decode_control(bad),
            Err(TransportError::UnsupportedVersion(99))
        ));
    }

    #[tokio::test]
    async fn websocket_maps_controls_and_binary_frames_without_conversion() {
        use tokio_tungstenite::tungstenite::protocol::Role;

        let (client_io, server_io) = tokio::io::duplex(4096);
        let client_ws = WebSocketStream::from_raw_socket(client_io, Role::Client, None).await;
        let server_ws = WebSocketStream::from_raw_socket(server_io, Role::Server, None).await;
        let client = WebSocketTransport::new(client_ws);
        let server = WebSocketTransport::new(server_ws);

        client
            .send(Frame::Control(Control::Ready {
                job_id: "job-1".into(),
            }))
            .await
            .unwrap();
        client
            .send(Frame::Data(vec![0, 255, 1, 128]))
            .await
            .unwrap();
        assert_eq!(
            server.recv().await.unwrap(),
            Frame::Control(Control::Ready {
                job_id: "job-1".into()
            })
        );
        assert_eq!(
            server.recv().await.unwrap(),
            Frame::Data(vec![0, 255, 1, 128])
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn tcp_websocket_endpoint_carries_pinned_noise_frames() {
        let identity = noise::NoiseIdentity::generate().unwrap();
        let worker_public = identity.public;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let worker = async move {
            let wire = accept_websocket(&listener).await.unwrap();
            noise::NoiseTransport::accept(wire, &identity)
                .await
                .unwrap()
        };
        let client = async move {
            let wire = connect_websocket(&format!("ws://{address}/worker/test"))
                .await
                .unwrap();
            noise::NoiseTransport::connect(wire, &worker_public)
                .await
                .unwrap()
        };
        let (client, worker) = tokio::join!(client, worker);
        let (sent, received) = tokio::join!(
            client.send(Frame::Data(b"private round data".to_vec())),
            worker.recv()
        );
        sent.unwrap();
        assert_eq!(
            received.unwrap(),
            Frame::Data(b"private round data".to_vec())
        );
    }

    #[tokio::test]
    async fn pinned_noise_link_encrypts_controls_and_reassembles_large_websocket_frames() {
        use tokio_tungstenite::tungstenite::protocol::Role;

        let identity = noise::NoiseIdentity::generate().unwrap();
        let (client_io, server_io) = tokio::io::duplex(1 << 20);
        let client_ws = WebSocketStream::from_raw_socket(client_io, Role::Client, None).await;
        let server_ws = WebSocketStream::from_raw_socket(server_io, Role::Server, None).await;
        let client_wire = WebSocketTransport::new(client_ws);
        let worker_wire = WebSocketTransport::new(server_ws);
        let (client, worker) = tokio::join!(
            noise::NoiseTransport::connect(client_wire, &identity.public),
            noise::NoiseTransport::accept(worker_wire, &identity)
        );
        let client = client.unwrap();
        let worker = worker.unwrap();

        let bytes: Vec<u8> = (0..180_000).map(|i| (i * 37) as u8).collect();
        let (sent, received) = tokio::join!(client.send(Frame::Data(bytes.clone())), worker.recv());
        sent.unwrap();
        assert_eq!(received.unwrap(), Frame::Data(bytes));

        let control = Frame::Control(Control::Ready {
            job_id: "private-job-id".into(),
        });
        let (sent, received) = tokio::join!(client.send(control.clone()), worker.recv());
        sent.unwrap();
        assert_eq!(received.unwrap(), control);
    }

    #[tokio::test]
    async fn pinned_noise_websocket_supports_simultaneous_bidirectional_frames() {
        use tokio_tungstenite::tungstenite::protocol::Role;

        let identity = noise::NoiseIdentity::generate().unwrap();
        let (client_io, server_io) = tokio::io::duplex(1 << 20);
        let client_ws = WebSocketStream::from_raw_socket(client_io, Role::Client, None).await;
        let server_ws = WebSocketStream::from_raw_socket(server_io, Role::Server, None).await;
        let client_wire = WebSocketTransport::new(client_ws);
        let worker_wire = WebSocketTransport::new(server_ws);
        let (client, worker) = tokio::join!(
            noise::NoiseTransport::connect(client_wire, &identity.public),
            noise::NoiseTransport::accept(worker_wire, &identity)
        );
        let client = client.unwrap();
        let worker = worker.unwrap();

        let (client_send, worker_recv, worker_send, client_recv) = tokio::join!(
            client.send(Frame::Data(b"client-share".to_vec())),
            worker.recv(),
            worker.send(Frame::Data(b"worker-result".to_vec())),
            client.recv()
        );
        client_send.unwrap();
        worker_send.unwrap();
        assert_eq!(worker_recv.unwrap(), Frame::Data(b"client-share".to_vec()));
        assert_eq!(client_recv.unwrap(), Frame::Data(b"worker-result".to_vec()));
    }

    #[tokio::test]
    async fn noise_websocket_byte_stream_roundtrips_legacy_worker_bytes() {
        use tokio_tungstenite::tungstenite::protocol::Role;

        let identity = noise::NoiseIdentity::generate().unwrap();
        let (client_io, server_io) = tokio::io::duplex(4 << 20);
        let client_ws = WebSocketStream::from_raw_socket(client_io, Role::Client, None).await;
        let server_ws = WebSocketStream::from_raw_socket(server_io, Role::Server, None).await;
        let client_wire = WebSocketTransport::new(client_ws);
        let worker_wire = WebSocketTransport::new(server_ws);
        let (client, worker) = tokio::join!(
            noise::NoiseTransport::connect(client_wire, &identity.public),
            noise::NoiseTransport::accept(worker_wire, &identity)
        );
        let client = byte_stream::ByteStream::new(client.unwrap());
        let worker = byte_stream::ByteStream::new(worker.unwrap());

        // Exceeds the byte-stream frame bound and the Noise record size, exercising both
        // fragmentation layers while preserving a legacy stream's byte ordering.
        let bytes: Vec<u8> = (0..2 * byte_stream::MAX_DATA_FRAME_BYTES + 31)
            .map(|i| (i.wrapping_mul(37) & 0xff) as u8)
            .collect();
        let mut received = vec![0; bytes.len()];
        let (sent, read) = tokio::join!(client.write_all(&bytes), worker.read_exact(&mut received));
        sent.unwrap();
        read.unwrap();
        assert_eq!(received, bytes);
    }

    #[tokio::test]
    async fn pinned_noise_link_rejects_the_wrong_worker_key() {
        let identity = noise::NoiseIdentity::generate().unwrap();
        let impostor = noise::NoiseIdentity::generate().unwrap();
        let (client_wire, worker_wire) = in_process_pair(2);
        let (client, worker) = tokio::join!(
            noise::NoiseTransport::connect(client_wire, &impostor.public),
            noise::NoiseTransport::accept(worker_wire, &identity)
        );
        assert!(client.is_err());
        assert!(worker.is_err());
    }

    #[tokio::test]
    async fn pinned_noise_link_rejects_tampered_ciphertext() {
        let identity = noise::NoiseIdentity::generate().unwrap();
        let (client_wire, worker_wire) = in_process_pair(2);
        let armed = Arc::new(AtomicBool::new(false));
        let client_wire = TamperTransport {
            inner: client_wire,
            armed: Arc::clone(&armed),
        };
        let (client, worker) = tokio::join!(
            noise::NoiseTransport::connect(client_wire, &identity.public),
            noise::NoiseTransport::accept(worker_wire, &identity)
        );
        let client = client.unwrap();
        let worker = worker.unwrap();
        armed.store(true, Ordering::SeqCst);
        let (sent, received) = tokio::join!(
            client.send(Frame::Data(b"secret activation".to_vec())),
            worker.recv()
        );
        sent.unwrap();
        assert!(received.is_err());
    }

    #[tokio::test]
    async fn websocket_transport_replies_pong_to_ping_while_receiving() {
        use tokio_tungstenite::tungstenite::protocol::Role;

        let (client_io, server_io) = tokio::io::duplex(4096);
        let mut client_ws = WebSocketStream::from_raw_socket(client_io, Role::Client, None).await;
        let server_ws = WebSocketStream::from_raw_socket(server_io, Role::Server, None).await;
        let server = WebSocketTransport::new(server_ws);

        let recv_task = tokio::spawn(async move { server.recv().await });

        client_ws
            .send(Message::Ping(b"keepalive".to_vec().into()))
            .await
            .unwrap();
        let reply = tokio::time::timeout(std::time::Duration::from_secs(2), client_ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(reply, Message::Pong(b"keepalive".to_vec().into()));

        client_ws
            .send(Message::Binary(b"hello".to_vec().into()))
            .await
            .unwrap();
        let frame = recv_task.await.unwrap().unwrap();
        assert_eq!(frame, Frame::Data(b"hello".to_vec()));
    }
}
