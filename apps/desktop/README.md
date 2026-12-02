# Latent0 Desktop

The Rust GPUI app embeds the same contributor as the Latent0 CLI. Its scheduler uses local time and polls independently of the window. Closing the window to an available tray keeps the schedule armed. Pausing takes this device offline and disables automatic contribution until you resume. Quit exits the app.

Sign in through a browser, or paste a token with the `contribute` scope. A saved override takes precedence over the desktop login until you remove it. The desktop saves its own credentials and settings in user-specific storage, with owner-only permissions on Unix. It does not change the CLI profile.

## Build and run

Install stable Rust 1.95 or newer. If you already use rustup, run `rustup update stable` and check the compiler with `rustc +stable --version`. The GPUI dependency uses `std::hint::cold_path`, which became stable in Rust 1.95.

On Windows, use the MSVC toolchain with Visual Studio Build Tools and the Windows SDK. On macOS, install Xcode with the Metal toolchain (`xcrun metal --version` should succeed). On Debian or Ubuntu, install the Linux dependencies.

```bash
sudo apt install build-essential pkg-config libfontconfig1-dev libfreetype-dev \
  libwayland-dev libxkbcommon-dev libxkbcommon-x11-dev libxcb1-dev libx11-xcb-dev \
  libvulkan1 mesa-vulkan-drivers
```

Run these commands from the repository root.

```bash
cargo +stable build --locked --release --manifest-path apps/desktop/Cargo.toml
cargo +stable run --locked --release --manifest-path apps/desktop/Cargo.toml
```

In the app, select **Use token** and paste your contribution token, or select **Sign in with browser**. Choose **Enable contribution** to start. To limit contribution to certain hours, select **Weekly schedule**, choose the days and hours, and save.

Open **Resources** to set CPU threads, resident model RAM, and the on-disk shard cache. Enter RAM and cache budgets in MiB. These budgets cover model shards and their computation. The app and connection buffers use additional memory. Saving different limits while contribution is active reconnects the contributor and may interrupt an active session. Smaller budgets can limit which model pieces this device can serve.

Linux tray support uses StatusNotifierItem. On GNOME, enable an AppIndicator extension to use the tray. Without a tray host, the app keeps its window open while contribution is enabled.

The **Desktop builds** GitHub Actions workflow builds archives for Linux x64, Windows x64, and both Apple Silicon and Intel Macs. The macOS app is ad-hoc signed for local testing. To create the bundle locally on macOS, run `apps/desktop/package-macos.sh` after the release build. The Windows archive contains the standalone `latent0-desktop.exe`.

The schedule can run while the app is in the tray. It follows the system’s local clock and only applies as long as the app is running. Closing a paused app exits. Quit from the window or tray stops the contributor and exits, while retaining your saved schedule for the next launch.
