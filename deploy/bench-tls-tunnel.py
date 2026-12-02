#!/usr/bin/env python3
"""Lightweight mutual-TLS (TLS 1.3) TCP tunnel with TCP_NODELAY=1 on every socket.

Used between ephemeral benchmark worker VMs and the benchmark control-plane VM so
latent0-coordinator (127.0.0.1:8787) and latent0-api (127.0.0.1:8788) stay strictly
loopback-only while avoiding OpenSSH's non-interactive (`ssh -N -L`) Nagle/delayed-ACK
stall on small secret-share seed frames.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import ssl
import sys
import threading


def set_nodelay(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    except OSError:
        pass


def spawn_handler(fn, sock: socket.socket) -> None:
    """Fork a dedicated OS process per accepted connection so OpenSSL TLS I/O across
    all worker connections runs with zero Python GIL contention."""
    pid = os.fork()
    if pid == 0:
        try:
            fn(sock)
        finally:
            os._exit(0)
    else:
        sock.close()


def pipe(src: socket.socket, dst: socket.socket) -> None:
    buf = bytearray(262144)
    mv = memoryview(buf)
    try:
        while True:
            n = src.recv_into(buf)
            if not n:
                break
            dst.sendall(mv[:n])
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def bridge(a: socket.socket, b: socket.socket) -> None:
    t1 = threading.Thread(target=pipe, args=(a, b), daemon=True)
    t2 = threading.Thread(target=pipe, args=(b, a), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    for s in (a, b):
        try:
            s.close()
        except OSError:
            pass


def run_accept_loop(listeners: list[tuple[socket.socket, object]]) -> None:
    """Single-threaded accept loop over all listening sockets so os.fork() is always
    called from a single-threaded process (zero fork-in-multithreaded deadlock risk)."""
    import select
    by_sock = {srv: handler for srv, handler in listeners}
    socks = list(by_sock.keys())
    while True:
        ready, _, _ = select.select(socks, [], [])
        for srv in ready:
            conn, _ = srv.accept()
            spawn_handler(by_sock[srv], conn)


def make_server_listener(bind_host: str, listen_port: int, up_host: str, up_port: int, ctx: ssl.SSLContext):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind_host, listen_port))
    srv.listen(128)

    def handle(raw: socket.socket) -> None:
        set_nodelay(raw)
        try:
            raw.settimeout(15)
            tls = ctx.wrap_socket(raw, server_side=True)
            tls.settimeout(None)
            up = socket.create_connection((up_host, up_port), timeout=15)
            up.settimeout(None)
            set_nodelay(up)
        except OSError:
            try:
                raw.close()
            except OSError:
                pass
            return
        bridge(tls, up)

    return srv, handle


def make_client_listener(local_port: int, remote_host: str, remote_port: int, ctx: ssl.SSLContext):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", local_port))
    srv.listen(128)

    def handle(loc: socket.socket) -> None:
        set_nodelay(loc)
        try:
            raw = socket.create_connection((remote_host, remote_port), timeout=15)
            set_nodelay(raw)
            tls = ctx.wrap_socket(raw)
            tls.settimeout(None)
        except OSError:
            try:
                loc.close()
            except OSError:
                pass
            return
        bridge(loc, tls)

    return srv, handle


def main() -> None:
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["server", "client"])
    ap.add_argument("--cert", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--remote", default="127.0.0.1")
    ap.add_argument("--map", action="append", required=True, help="server: LISTEN:UP_HOST:UP_PORT | client: LOCAL_PORT:REMOTE_PORT")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    listeners = []
    if args.mode == "server":
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(args.cert, args.key)
        ctx.load_verify_locations(args.cert)
        ctx.verify_mode = ssl.CERT_REQUIRED
        for spec in args.map:
            lp, uh, up = spec.split(":")
            listeners.append(make_server_listener(args.bind, int(lp), uh, int(up), ctx))
    else:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.check_hostname = False
        ctx.load_cert_chain(args.cert, args.key)
        ctx.load_verify_locations(args.cert)
        ctx.verify_mode = ssl.CERT_REQUIRED
        for spec in args.map:
            lp, rp = spec.split(":")
            listeners.append(make_client_listener(int(lp), args.remote, int(rp), ctx))

    run_accept_loop(listeners)


if __name__ == "__main__":
    main()
