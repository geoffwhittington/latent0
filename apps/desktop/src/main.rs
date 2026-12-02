#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

mod local_api;
mod runtime;
mod settings;
mod tray;
mod view;

use anyhow::{Context as _, Result};
use gpui::{
    AnyWindowHandle, App, AppContext, Bounds, Context, Entity, KeyBinding, Menu, MenuItem,
    QuitMode, TitlebarOptions, WindowBounds, WindowOptions, actions, px, size,
};
use runtime::{Network, Phase, Runtime, Status};
use settings::{Login, PoolOption, Preferences, Schedule, Store, TokenOverride};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};
use zeroize::Zeroizing;

actions!(latent0, [QuitDesktop]);

#[derive(Clone, Debug)]
pub struct DeviceLoginProgress {
    pub user_code: String,
    pub verification_url: String,
}

enum BgResult {
    DeviceStarted {
        user_code: String,
        verification_url: String,
    },
    SignedIn {
        login: Login,
        is_pool_key: bool,
    },
    AuthFailed(String),
    PoolsLoaded(Vec<PoolOption>),
}

/// Native GPUI Desktop controller:
/// - Opens immediately into a clean, fast 3-step GUI (Login -> Choose Pool -> Start Contributing)
/// - Full interactive Schedule & Resource controls right in the app
/// - Lives in the system tray when closed (click tray / Dock icon to reopen)
pub struct Desktop {
    pub network: Network,
    store: Option<Store>,
    runtime: Option<Runtime>,
    local_api: Option<local_api::LocalApiController>,
    pub preferences: Preferences,
    pub status: Status,
    pub pools: Vec<PoolOption>,
    pub pools_loading: bool,
    pub auth_busy: bool,
    pub device_login: Option<DeviceLoginProgress>,
    device_cancel: Option<Arc<AtomicBool>>,
    bg_tx: mpsc::Sender<BgResult>,
    bg_rx: mpsc::Receiver<BgResult>,
    pub notice: Option<String>,
    pub startup_error: Option<String>,
    window: Option<AnyWindowHandle>,
    tray: Option<tray::Tray>,
    tray_available: bool,
    pub quitting: bool,
    frame: u8,
}

impl Desktop {
    fn new(sender: mpsc::Sender<tray::Action>) -> Self {
        let network = Network::from_environment();
        let (bg_tx, bg_rx) = mpsc::channel();
        let mut preferences = Preferences::default();
        let mut runtime = None;
        let mut local_api = None;
        let mut startup_error = None;
        let store = match Store::open() {
            Ok(store) => match store.load() {
                Ok(saved) => {
                    preferences = saved;
                    runtime = Some(Runtime::start(
                        network.clone(),
                        store.directory.clone(),
                        preferences.clone(),
                    ));
                    if preferences.local_api_enabled {
                        let reg_dir = preferences
                            .registry_dir
                            .clone()
                            .unwrap_or_else(|| latent0_platform::models::resolve_registry_dir(None));
                        local_api = Some(local_api::LocalApiController::start(
                            &preferences.local_bind,
                            reg_dir,
                            store.directory.join("platform-state.json"),
                            preferences.public_contribution_enabled,
                        ));
                    }
                    Some(store)
                }
                Err(error) => {
                    startup_error = Some(format!("{error:#}"));
                    None
                }
            },
            Err(error) => {
                startup_error = Some(format!("{error:#}"));
                None
            }
        };
        let status = Status::new(if !preferences.can_contribute(&network.api_url) {
            Phase::NeedsAccount
        } else if preferences.enabled {
            Phase::Available
        } else {
            Phase::Paused
        });
        let tray = if startup_error.is_none() {
            match tray::Tray::new(
                sender,
                tray::Appearance::new(&status, 0, preferences.enabled),
            ) {
                Ok(tray) => Some(tray),
                Err(error) => {
                    eprintln!("Could not create the system tray icon: {error:#}");
                    None
                }
            }
        } else {
            None
        };
        let tray_available = tray.as_ref().is_some_and(tray::Tray::available);
        let default_pools = vec![PoolOption {
            slug: "public".into(),
            name: "Public Latent0 Network".into(),
            is_public: true,
            allow_public_serving: true,
            allow_public_outbound: true,
        }];
        let mut desktop = Self {
            network,
            store,
            runtime,
            local_api,
            preferences,
            status,
            pools: default_pools,
            pools_loading: false,
            auth_busy: false,
            device_login: None,
            device_cancel: None,
            bg_tx,
            bg_rx,
            notice: None,
            startup_error,
            window: None,
            tray,
            tray_available,
            quitting: false,
            frame: 0,
        };
        if desktop.is_signed_in() {
            desktop.spawn_pool_fetch();
        }
        desktop
    }

    pub fn is_signed_in(&self) -> bool {
        self.preferences.has_account(&self.network.api_url)
    }

    pub fn is_anonymous_public(&self) -> bool {
        !self.is_signed_in() && self.preferences.anonymous_public
    }

    pub fn can_contribute(&self) -> bool {
        self.preferences.can_contribute(&self.network.api_url)
    }

    pub fn start_anonymous_public(&mut self, cx: &mut Context<Self>) {
        self.cancel_browser_login_inner();
        let mut next = self.preferences.clone();
        next.anonymous_public = true;
        next.selected_pool = Some("public".into());
        next.selected_pools = vec!["public".into()];
        next.public_contribution_enabled = true;
        next.enabled = true;
        self.save(next, cx);
    }

    pub fn exit_anonymous_public(&mut self, cx: &mut Context<Self>) {
        let mut next = self.preferences.clone();
        next.anonymous_public = false;
        next.enabled = false;
        self.save(next, cx);
    }

    pub fn account_label(&self) -> String {
        if let Some(ov) = self.preferences.token_override(&self.network.api_url) {
            let s = ov.token.as_str();
            let short = &s[..s.len().min(18)];
            return format!("Key {short}…");
        }
        if let Some(lbl) = self
            .preferences
            .login
            .as_ref()
            .filter(|l| l.api_url == self.network.api_url)
            .map(|l| l.label.clone())
        {
            return lbl;
        }
        if self.preferences.anonymous_public {
            return "Anonymous Public Volunteer (Uncredited)".into();
        }
        "Not signed in".into()
    }

    fn active_token(&self) -> Option<String> {
        if let Some(ov) = self.preferences.token_override(&self.network.api_url) {
            return Some(ov.token.to_string());
        }
        self.preferences
            .login
            .as_ref()
            .filter(|l| l.api_url == self.network.api_url)
            .map(|l| l.token.to_string())
    }

    fn spawn_pool_fetch(&mut self) {
        let Some(token) = self.active_token() else {
            return;
        };
        self.pools_loading = true;
        let api_url = self.network.api_url.clone();
        let tx = self.bg_tx.clone();
        std::thread::spawn(move || {
            let pools = runtime::fetch_pools(&api_url, &token);
            let _ = tx.send(BgResult::PoolsLoaded(pools));
        });
    }

    pub fn refresh_pools(&mut self, cx: &mut Context<Self>) {
        self.spawn_pool_fetch();
        cx.notify();
    }

    fn save(&mut self, preferences: Preferences, cx: &mut Context<Self>) -> bool {
        let result = self
            .store
            .as_ref()
            .context("Desktop preferences are unavailable.")
            .and_then(|store| store.save(&preferences));
        match result {
            Ok(()) => {
                if let Some(runtime) = &self.runtime {
                    runtime.apply(preferences.clone());
                }
                self.preferences = preferences;
                self.notice = None;
                cx.notify();
                true
            }
            Err(error) => {
                self.notice = Some(format!("Could not save settings: {error:#}"));
                cx.notify();
                false
            }
        }
    }

    /// 1-click Browser Device Login (opens verification URL automatically and polls in background).
    pub fn start_browser_login(&mut self, cx: &mut Context<Self>) {
        if self.auth_busy {
            return;
        }
        self.cancel_browser_login_inner();
        self.auth_busy = true;
        self.notice = None;
        let cancel = Arc::new(AtomicBool::new(false));
        self.device_cancel = Some(cancel.clone());
        let api_url = self.network.api_url.clone();
        let tx = self.bg_tx.clone();
        std::thread::spawn(move || {
            let started = match latent0_sdk::Api::start_device_login(&api_url, "Latent0 Desktop") {
                Ok(d) => d,
                Err(e) => {
                    let _ = tx.send(BgResult::AuthFailed(format!(
                        "Could not start browser sign-in: {e:#}"
                    )));
                    return;
                }
            };
            let verify_url = if !started.verification_uri_complete.is_empty() {
                started.verification_uri_complete.clone()
            } else {
                started.verification_uri.clone()
            };
            let _ = tx.send(BgResult::DeviceStarted {
                user_code: started.user_code.clone(),
                verification_url: verify_url,
            });
            match latent0_sdk::Api::wait_device_login_until(&api_url, &started, || {
                cancel.load(Ordering::SeqCst)
            }) {
                Ok(Some(resp)) => {
                    let token = resp["token"]
                        .as_str()
                        .or_else(|| resp["access_token"].as_str())
                        .unwrap_or("")
                        .to_string();
                    if token.is_empty() {
                        let _ = tx.send(BgResult::AuthFailed(
                            "Sign-in completed without a token. Please try again.".into(),
                        ));
                        return;
                    }
                    let (user_id, label) = match runtime::identify_token(&api_url, &token) {
                        Ok((uid, lbl, _)) => (uid, lbl),
                        Err(_) => (
                            resp["user_id"].as_str().unwrap_or("account").to_string(),
                            resp["email"].as_str().unwrap_or("Signed in").to_string(),
                        ),
                    };
                    let _ = tx.send(BgResult::SignedIn {
                        login: Login {
                            api_url,
                            user_id,
                            label,
                            token: Zeroizing::new(token),
                        },
                        is_pool_key: false,
                    });
                }
                Ok(None) => {
                    // Cancelled by user
                }
                Err(e) => {
                    if !cancel.load(Ordering::SeqCst) {
                        let _ = tx.send(BgResult::AuthFailed(format!("Browser sign-in failed: {e:#}")));
                    }
                }
            }
        });
        cx.notify();
    }

    fn cancel_browser_login_inner(&mut self) {
        if let Some(c) = self.device_cancel.take() {
            c.store(true, Ordering::SeqCst);
        }
        self.device_login = None;
        self.auth_busy = false;
    }

    pub fn cancel_browser_login(&mut self, cx: &mut Context<Self>) {
        self.cancel_browser_login_inner();
        cx.notify();
    }

    /// Instant sign-in with an API token (`l0_api_*`) or Pool Contribution Key (`l0_pcontrib_*`).
    pub fn login_with_token(&mut self, raw_token: String, cx: &mut Context<Self>) {
        let tok = raw_token.trim().to_string();
        if tok.is_empty() {
            self.notice = Some("Paste an API token or pool contribution key (`l0_pcontrib_...`).".into());
            cx.notify();
            return;
        }
        self.cancel_browser_login_inner();
        self.auth_busy = true;
        self.notice = None;
        let api_url = self.network.api_url.clone();
        let tx = self.bg_tx.clone();
        std::thread::spawn(move || match runtime::identify_token(&api_url, &tok) {
            Ok((user_id, label, is_pool_key)) => {
                let _ = tx.send(BgResult::SignedIn {
                    login: Login {
                        api_url,
                        user_id,
                        label,
                        token: Zeroizing::new(tok),
                    },
                    is_pool_key,
                });
            }
            Err(e) => {
                let _ = tx.send(BgResult::AuthFailed(format!("Token check failed: {e:#}")));
            }
        });
        cx.notify();
    }

    pub fn sign_out(&mut self, cx: &mut Context<Self>) {
        self.cancel_browser_login_inner();
        let mut next = self.preferences.clone();
        next.enabled = false;
        next.anonymous_public = false;
        next.login = None;
        next.override_token = None;
        self.pools = vec![PoolOption {
            slug: "public".into(),
            name: "Public Latent0 Network".into(),
            is_public: true,
            allow_public_serving: true,
            allow_public_outbound: true,
        }];
        self.save(next, cx);
    }

    /// Toggle a pool on/off in the multi-pool selection (keeps at least one pool active).
    pub fn toggle_pool(&mut self, slug: String, cx: &mut Context<Self>) {
        let mut next = self.preferences.clone();
        let mut list = next.effective_pools();
        if let Some(pos) = list.iter().position(|s| s == &slug) {
            if list.len() <= 1 {
                self.notice = Some("Keep at least one compute pool selected.".into());
                cx.notify();
                return;
            }
            list.remove(pos);
        } else {
            list.push(slug);
        }
        next.selected_pool = list.first().cloned();
        next.public_contribution_enabled = list.iter().any(|s| s == "public");
        next.selected_pools = list;
        self.save(next, cx);
    }

    /// Promote a pool to index 0 (Primary / Own-First Tier 0 priority).
    pub fn make_primary_pool(&mut self, slug: String, cx: &mut Context<Self>) {
        let mut next = self.preferences.clone();
        let mut list = next.effective_pools();
        list.retain(|s| s != &slug);
        list.insert(0, slug);
        next.selected_pool = list.first().cloned();
        next.public_contribution_enabled = list.iter().any(|s| s == "public");
        next.selected_pools = list;
        self.save(next, cx);
    }

    /// One-click Start/Stop Contribution.
    pub fn toggle_contribution(&mut self, cx: &mut Context<Self>) {
        if self.quitting {
            return;
        }
        if !self.can_contribute() {
            self.notice = Some("Sign in, paste a pool key, or start anonymous public contribution first.".into());
            cx.notify();
            return;
        }
        let mut next = self.preferences.clone();
        next.enabled = !next.enabled;
        if let Some(store) = &self.store {
            let state_path = store.directory.join("platform-state.json");
            if let Ok(mut pstore) = latent0_platform::store::PlatformStore::open(state_path, None) {
                for w in pstore.state.workers.values_mut() {
                    w.contribution_policy.enabled = next.enabled;
                }
                let _ = pstore.save();
            }
        }
        self.save(next, cx);
    }

    pub fn set_schedule(&mut self, schedule: Schedule, cx: &mut Context<Self>) {
        if let Err(e) = schedule.validate() {
            self.notice = Some(format!("{e}"));
            cx.notify();
            return;
        }
        let mut next = self.preferences.clone();
        next.schedule = schedule;
        self.save(next, cx);
    }

    pub fn toggle_schedule_limited(&mut self, limited: bool, cx: &mut Context<Self>) {
        let mut sched = self.preferences.schedule.clone();
        sched.limited = limited;
        if limited && !sched.days.contains(&true) {
            sched.days = [true; 7];
        }
        self.set_schedule(sched, cx);
    }

    pub fn toggle_schedule_day(&mut self, day: usize, cx: &mut Context<Self>) {
        if day >= 7 {
            return;
        }
        let mut sched = self.preferences.schedule.clone();
        sched.limited = true;
        sched.days[day] = !sched.days[day];
        if !sched.days.contains(&true) {
            self.notice = Some("Keep at least one day active when using a custom schedule.".into());
            cx.notify();
            return;
        }
        self.set_schedule(sched, cx);
    }

    pub fn nudge_schedule_start(&mut self, delta_mins: i32, cx: &mut Context<Self>) {
        let mut sched = self.preferences.schedule.clone();
        sched.limited = true;
        let next_start = (i32::from(sched.start) + delta_mins).rem_euclid(1440) as u16;
        if next_start == sched.end {
            self.notice = Some("Start and end times must differ.".into());
            cx.notify();
            return;
        }
        sched.start = next_start;
        self.set_schedule(sched, cx);
    }

    pub fn nudge_schedule_end(&mut self, delta_mins: i32, cx: &mut Context<Self>) {
        let mut sched = self.preferences.schedule.clone();
        sched.limited = true;
        let next_end = (i32::from(sched.end) + delta_mins).rem_euclid(1440) as u16;
        if next_end == sched.start {
            self.notice = Some("Start and end times must differ.".into());
            cx.notify();
            return;
        }
        sched.end = next_end;
        self.set_schedule(sched, cx);
    }

    pub fn toggle_only_when_idle(&mut self, cx: &mut Context<Self>) {
        let mut next = self.preferences.clone();
        next.only_when_idle = !next.only_when_idle;
        self.save(next, cx);
    }

    pub fn set_threads(&mut self, threads: usize, cx: &mut Context<Self>) {
        let max_t = settings::available_threads().max(1);
        let mut next = self.preferences.clone();
        next.resources.threads = threads.clamp(1, max_t);
        self.save(next, cx);
    }

    pub fn set_memory_mib(&mut self, mib: u64, cx: &mut Context<Self>) {
        let mut next = self.preferences.clone();
        next.resources.memory_mib = mib.max(512);
        self.save(next, cx);
    }

    pub fn set_cache_mib(&mut self, mib: u64, cx: &mut Context<Self>) {
        let mut next = self.preferences.clone();
        next.resources.cache_mib = mib.max(1024);
        self.save(next, cx);
    }

    pub fn toggle_gpu(&mut self, cx: &mut Context<Self>) {
        let mut next = self.preferences.clone();
        next.gpu_enabled = !next.gpu_enabled;
        self.save(next, cx);
    }

    pub fn toggle_auto_upgrade(&mut self, cx: &mut Context<Self>) {
        let mut next = self.preferences.clone();
        next.auto_upgrade = !next.auto_upgrade;
        self.save(next, cx);
    }

    pub fn toggle_local_api(&mut self, cx: &mut Context<Self>) {
        if self.quitting {
            return;
        }
        let mut next = self.preferences.clone();
        next.local_api_enabled = !next.local_api_enabled;
        if next.local_api_enabled {
            if let Some(store) = &self.store {
                let reg_dir = next
                    .registry_dir
                    .clone()
                    .unwrap_or_else(|| latent0_platform::models::resolve_registry_dir(None));
                self.local_api = Some(local_api::LocalApiController::start(
                    &next.local_bind,
                    reg_dir,
                    store.directory.join("platform-state.json"),
                    next.public_contribution_enabled,
                ));
            }
        } else if let Some(mut srv) = self.local_api.take() {
            srv.stop();
        }
        self.save(next, cx);
    }

    pub fn local_api_url(&self) -> String {
        self.local_api
            .as_ref()
            .map(|s| s.snapshot().api_url)
            .unwrap_or_else(|| format!("http://{}/v1", self.preferences.local_bind))
    }

    pub fn local_api_key(&self) -> Option<String> {
        self.local_api.as_ref().and_then(|s| s.snapshot().api_key)
    }

    pub fn quit(&mut self, cx: &mut Context<Self>) {
        if self.quitting {
            return;
        }
        self.quitting = true;
        self.cancel_browser_login_inner();
        if let Some(mut srv) = self.local_api.take() {
            srv.stop();
        }
        if let Some(runtime) = &self.runtime {
            runtime.quit();
            self.status = Status::new(Phase::Stopping);
            cx.notify();
        } else {
            cx.quit();
        }
    }

    fn tick(&mut self, cx: &mut Context<Self>) {
        // Drain background auth / pool-fetch results cleanly on the UI thread
        while let Ok(msg) = self.bg_rx.try_recv() {
            match msg {
                BgResult::DeviceStarted {
                    user_code,
                    verification_url,
                } => {
                    cx.open_url(&verification_url);
                    self.device_login = Some(DeviceLoginProgress {
                        user_code,
                        verification_url,
                    });
                    cx.notify();
                }
                BgResult::SignedIn { login, is_pool_key } => {
                    self.auth_busy = false;
                    self.device_login = None;
                    self.device_cancel = None;
                    let mut next = self.preferences.clone();
                    next.anonymous_public = false;
                    if is_pool_key {
                        next.override_token = Some(TokenOverride {
                            api_url: login.api_url.clone(),
                            token: login.token.clone(),
                        });
                    } else {
                        next.override_token = None;
                        next.login = Some(login);
                    }
                    if self.save(next, cx) {
                        self.spawn_pool_fetch();
                    }
                }
                BgResult::AuthFailed(err) => {
                    self.auth_busy = false;
                    self.device_login = None;
                    self.device_cancel = None;
                    self.notice = Some(err);
                    cx.notify();
                }
                BgResult::PoolsLoaded(pools) => {
                    self.pools_loading = false;
                    self.pools = pools;
                    // Auto-pick the first pool if user hasn't picked one yet
                    if self.preferences.selected_pools.is_empty() && self.preferences.selected_pool.is_none() {
                        if let Some(first) = self.pools.first() {
                            let mut next = self.preferences.clone();
                            next.selected_pool = Some(first.slug.clone());
                            next.selected_pools = vec![first.slug.clone()];
                            next.public_contribution_enabled = first.is_public;
                            self.save(next, cx);
                        }
                    }
                    cx.notify();
                }
            }
        }

        if self.quitting {
            if let Some(runtime) = self.runtime.as_mut()
                && runtime
                    .thread
                    .as_ref()
                    .is_some_and(std::thread::JoinHandle::is_finished)
            {
                if let Some(thread) = runtime.thread.take() {
                    let _ = thread.join();
                }
                cx.quit();
            }
            return;
        }

        if let Some(runtime) = &self.runtime {
            let new = runtime
                .status
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .clone();
            if self.status != new {
                self.status = new;
                cx.notify();
            }
        }

        if self.status.busy > 0 {
            self.frame = (self.frame + 1) % 12;
        } else if self.frame != 0 {
            self.frame = 0;
        }

        let available = self.tray.as_ref().is_some_and(tray::Tray::available);
        if self.tray_available != available {
            self.tray_available = available;
            cx.notify();
        }
        if let Some(tray) = &mut self.tray {
            tray.update(tray::Appearance::new(
                &self.status,
                self.frame % 3,
                self.preferences.enabled,
            ));
        }
    }
}

/// Open or focus the primary native Latent0 Desktop window.
fn open_main_window(desktop: &Entity<Desktop>, cx: &mut App) -> Result<()> {
    let existing = desktop.read(cx).window;
    if let Some(window) = existing
        && window
            .update(cx, |_, window, _| window.activate_window())
            .is_ok()
    {
        cx.activate(true);
        return Ok(());
    }
    let bounds = Bounds::centered(None, size(px(540.), px(690.)), cx);
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        window_min_size: Some(size(px(460.), px(560.))),
        titlebar: Some(TitlebarOptions {
            title: Some("Latent0 Desktop".into()),
            ..Default::default()
        }),
        app_id: Some("com.latent0.desktop".into()),
        icon: Some(std::sync::Arc::new(
            image::load_from_memory(include_bytes!(
                "../../../brand/icons/favicon/latent0-violet-128.png"
            ))?
            .to_rgba8(),
        )),
        ..Default::default()
    };
    let (handle, _) = gpui_kit::open_window(options, cx, |window, cx| {
        let state = desktop.clone();
        window.on_window_should_close(cx, move |_, cx| {
            state.update(cx, |desktop, cx| {
                if desktop.tray_available && !desktop.quitting {
                    return true;
                }
                desktop.quit(cx);
                false
            })
        });
        cx.new(|cx| view::DesktopView::new(desktop.clone(), window, cx))
    })?;
    desktop.update(cx, |desktop, _| desktop.window = Some(handle));
    cx.activate(true);
    Ok(())
}

fn main() {
    let application = gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .with_quit_mode(QuitMode::Explicit);
    let reopen_state = std::rc::Rc::new(std::cell::OnceCell::<Entity<Desktop>>::new());
    let reopen = reopen_state.clone();
    application.on_reopen(move |cx| {
        if let Some(desktop) = reopen.get() {
            let _ = open_main_window(desktop, cx);
        }
    });
    application.run(move |cx| {
        gpui_kit::init(cx);
        view::theme(cx);
        cx.set_app_identity("com.latent0.desktop", "Latent0");
        cx.bind_keys([KeyBinding::new(
            if cfg!(target_os = "macos") { "cmd-q" } else { "ctrl-q" },
            QuitDesktop,
            None,
        )]);
        cx.set_menus([Menu {
            name: "Latent0".into(),
            disabled: false,
            items: vec![MenuItem::action("Quit Latent0", QuitDesktop)],
        }]);

        let (sender, tray_actions) = mpsc::channel();
        let desktop = cx.new(|_| Desktop::new(sender));
        let _ = reopen_state.set(desktop.clone());
        let close = desktop.clone();
        cx.on_action(move |_: &QuitDesktop, cx| close.update(cx, |desktop, cx| desktop.quit(cx)));
        let closed = desktop.clone();
        cx.on_window_closed(move |cx, id| {
            closed.update(cx, |desktop, _| {
                if desktop.window.is_some_and(|w| w.window_id() == id) {
                    desktop.window = None;
                }
            });
        })
        .detach();

        // Always open the crisp native GUI immediately on launch!
        let _ = open_main_window(&desktop, cx);

        cx.spawn(async move |cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(160))
                    .await;
                cx.update(|cx| {
                    for action in tray_actions.try_iter() {
                        match action {
                            tray::Action::ShowWindow => {
                                let _ = open_main_window(&desktop, cx);
                            }
                            tray::Action::ToggleContribution => {
                                desktop.update(cx, Desktop::toggle_contribution)
                            }
                            tray::Action::Quit => desktop.update(cx, Desktop::quit),
                        }
                    }
                    desktop.update(cx, Desktop::tick);
                    let current = desktop.read(cx);
                    if current.window.is_none() && !current.tray_available && !current.quitting {
                        let _ = open_main_window(&desktop, cx);
                    }
                });
            }
        })
        .detach();
    });
}
