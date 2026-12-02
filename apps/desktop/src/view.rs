//! Native GPUI desktop interface for Latent0.
//!
//! Designed for zero-friction onboarding and daily control:
//! 1. Sign in (1-click Browser Device Login OR paste `l0_pcontrib_*` / `l0_api_*` key)
//! 2. Pick a compute pool (your private pools or the Public Latent0 Network)
//! 3. Start contributing — with interactive Schedule and Resource controls right in the app.

use crate::{
    Desktop,
    runtime::Phase,
    settings::{self, Schedule},
};
use gpui::{
    App, Context, Entity, FontWeight, SharedString, Subscription, Window, div, prelude::*, px, rgb,
};
use gpui_kit::component::{
    Disableable, Sizable,
    button::{Button, ButtonVariants},
    input::{Input, InputState},
    switch::Switch,
    theme::{Theme, ThemeMode},
};

const INK: u32 = 0x0b071f;
const VIOLET: u32 = 0x7628f5;
const VIOLET_HOVER: u32 = 0x6320db;
const INDIGO: u32 = 0x4f00d7;
const VIOLET_SOFT: u32 = 0xf2eaff;
const VIOLET_BORDER: u32 = 0xc4a4ff;
const CANVAS: u32 = 0xf8f5fc;
const CARD: u32 = 0xffffff;
const SUBTLE_BG: u32 = 0xf3eef9;
const MUTED: u32 = 0x645a77;
const BORDER: u32 = 0xe7def1;
const WHITE: u32 = 0xffffff;

const GREEN: u32 = 0x15803d;
const GREEN_BG: u32 = 0xdcfce7;
const AMBER: u32 = 0xb45309;
const AMBER_BG: u32 = 0xfef3c7;
const RED: u32 = 0xb91c1c;
const RED_BG: u32 = 0xfee2e2;
const SLATE: u32 = 0x475569;
const SLATE_BG: u32 = 0xe2e8f0;

pub fn theme(cx: &mut App) {
    Theme::change(ThemeMode::Light, None, cx);
    Theme::update(cx, |theme| {
        theme.colors.primary = rgb(VIOLET).into();
        theme.colors.primary_hover = rgb(VIOLET_HOVER).into();
        theme.colors.primary_active = rgb(INDIGO).into();
        theme.colors.primary_foreground = rgb(WHITE).into();
        theme.colors.button_primary = rgb(VIOLET).into();
        theme.colors.button_primary_hover = rgb(VIOLET_HOVER).into();
        theme.colors.button_primary_active = rgb(INDIGO).into();
        theme.colors.button_primary_foreground = rgb(WHITE).into();
        theme.colors.foreground = rgb(INK).into();
        theme.colors.muted_foreground = rgb(MUTED).into();
        theme.colors.border = rgb(BORDER).into();
        theme.colors.ring = rgb(VIOLET).into();
        theme.radius = px(9.);
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Contribute,
    Schedule,
    Resources,
}

pub struct DesktopView {
    desktop: Entity<Desktop>,
    tab: Tab,
    token_input: Entity<InputState>,
    _obs: Subscription,
}

impl DesktopView {
    pub fn new(desktop: Entity<Desktop>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let obs = cx.observe(&desktop, |_, _, cx| cx.notify());
        let token_input = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Paste key(s): l0_pcontrib_a,l0_pcontrib_b or l0_api_...")
        });
        Self {
            desktop,
            tab: Tab::Contribute,
            token_input,
            _obs: obs,
        }
    }

    fn phase_palette(phase: Phase) -> (u32, u32) {
        match phase {
            Phase::Working => (VIOLET, VIOLET_SOFT),
            Phase::Available => (GREEN, GREEN_BG),
            Phase::Scheduled | Phase::Connecting => (AMBER, AMBER_BG),
            Phase::ConnectionIssue => (RED, RED_BG),
            Phase::Paused | Phase::NeedsAccount | Phase::Stopping => (SLATE, SLATE_BG),
        }
    }

    fn card() -> gpui::Div {
        div()
            .bg(rgb(CARD))
            .border_1()
            .border_color(rgb(BORDER))
            .rounded(px(14.))
            .p_4()
            .flex()
            .flex_col()
            .gap_3()
    }

    fn pill(label: impl Into<SharedString>, fg: u32, bg: u32) -> gpui::Div {
        div()
            .px_2p5()
            .py_1()
            .rounded(px(999.))
            .bg(rgb(bg))
            .text_color(rgb(fg))
            .text_size(px(11.5))
            .font_weight(FontWeight::SEMIBOLD)
            .flex()
            .items_center()
            .gap_1p5()
            .child(div().size(px(7.)).rounded(px(999.)).bg(rgb(fg)))
            .child(label.into())
    }

    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let d = self.desktop.read(cx);
        let (fg, bg) = Self::phase_palette(d.status.phase);
        let can_contribute = d.can_contribute();
        let account = d.account_label();
        let phase_title = d.status.phase.title();

        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2p5()
                    .child(
                        div()
                            .size(px(32.))
                            .rounded(px(9.))
                            .bg(rgb(VIOLET))
                            .text_color(rgb(WHITE))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(14.))
                            .font_weight(FontWeight::BOLD)
                            .child("L0"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_size(px(16.))
                                    .font_weight(FontWeight::BOLD)
                                    .child("Latent0"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(rgb(MUTED))
                                    .child(if can_contribute {
                                        account
                                    } else {
                                        "Private Inference Contributor".to_string()
                                    }),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(Self::pill(phase_title, fg, bg)),
            )
    }

    fn render_onboarding(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let d = self.desktop.read(cx);
        let auth_busy = d.auth_busy;
        let device_login = d.device_login.clone();
        let quitting = d.quitting;

        let step_badge = |num: &'static str, title: &'static str, active: bool| {
            div()
                .flex_1()
                .px_2p5()
                .py_2()
                .rounded(px(10.))
                .bg(rgb(if active { VIOLET_SOFT } else { CARD }))
                .border_1()
                .border_color(rgb(if active { VIOLET_BORDER } else { BORDER }))
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .size(px(20.))
                        .rounded(px(999.))
                        .bg(rgb(if active { VIOLET } else { SUBTLE_BG }))
                        .text_color(rgb(if active { WHITE } else { MUTED }))
                        .text_size(px(11.))
                        .font_weight(FontWeight::BOLD)
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(num),
                )
                .child(
                    div()
                        .text_size(px(12.))
                        .font_weight(if active {
                            FontWeight::SEMIBOLD
                        } else {
                            FontWeight::MEDIUM
                        })
                        .text_color(rgb(if active { INK } else { MUTED }))
                        .child(title),
                )
        };

        div()
            .flex()
            .flex_col()
            .gap_3p5()
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(step_badge("1", "Sign In", true))
                    .child(step_badge("2", "Choose Pool", false))
                    .child(step_badge("3", "Contribute", false)),
            )
            .child(
                Self::card()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_size(px(18.))
                                    .font_weight(FontWeight::BOLD)
                                    .child("Start contributing in 30 seconds"),
                            )
                            .child(
                                div()
                                    .text_size(px(13.))
                                    .text_color(rgb(MUTED))
                                    .child("Sign in to connect this machine to a private compute pool or the public Latent0 network."),
                            ),
                    )
                    .child(if let Some(dev) = device_login {
                        div()
                            .p_3p5()
                            .rounded(px(12.))
                            .bg(rgb(VIOLET_SOFT))
                            .border_1()
                            .border_color(rgb(VIOLET_BORDER))
                            .flex()
                            .flex_col()
                            .gap_2p5()
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(INDIGO))
                                    .child("Approve this device in your browser"),
                            )
                            .child(
                                div()
                                    .py_2()
                                    .px_3()
                                    .rounded(px(8.))
                                    .bg(rgb(WHITE))
                                    .border_1()
                                    .border_color(rgb(VIOLET_BORDER))
                                    .text_size(px(22.))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(INK))
                                    .child(dev.user_code),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap_2()
                                    .child(
                                        Button::new("reopen-browser-login")
                                            .small()
                                            .primary()
                                            .label("Open Browser Again")
                                            .on_click(cx.listener(move |_, _, _, cx| {
                                                cx.open_url(&dev.verification_url);
                                            })),
                                    )
                                    .child(
                                        Button::new("cancel-browser-login")
                                            .small()
                                            .ghost()
                                            .label("Cancel")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.desktop
                                                    .update(cx, Desktop::cancel_browser_login);
                                            })),
                                    ),
                            )
                            .into_any_element()
                    } else {
                        Button::new("browser-login")
                            .primary()
                            .label(if auth_busy {
                                "Connecting…"
                            } else {
                                "Sign in with Browser"
                            })
                            .disabled(auth_busy || quitting)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.desktop.update(cx, Desktop::start_browser_login);
                            }))
                            .into_any_element()
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .my_1()
                            .child(div().flex_1().h(px(1.)).bg(rgb(BORDER)))
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(rgb(MUTED))
                                    .child("or paste a key"),
                            )
                            .child(div().flex_1().h(px(1.)).bg(rgb(BORDER))),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .child(Input::new(&self.token_input))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap_2()
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(rgb(MUTED))
                                            .child("Supports comma-separated l0_pcontrib_* pool keys & l0_api_* tokens"),
                                    )
                                    .child(
                                        Button::new("connect-token")
                                            .label(if auth_busy { "Checking…" } else { "Connect" })
                                            .disabled(auth_busy || quitting)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                let token =
                                                    this.token_input.read(cx).value().to_string();
                                                this.desktop.update(cx, |d, cx| {
                                                    d.login_with_token(token, cx);
                                                });
                                            })),
                                    ),
                            ),
                    ),
            )
            .child(
                Self::card().child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_3()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .child(
                                    div()
                                        .text_size(px(13.))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child("Or volunteer on the Public Network without signing in"),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(rgb(MUTED))
                                        .child("Anyone can use this worker. Without an account or token, verified work cannot earn credits."),
                                ),
                        )
                        .child(
                            div().flex_shrink_0().child(
                                Button::new("start-anon-public")
                                    .small()
                                    .label("Run Public")
                                    .disabled(auth_busy || quitting)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.desktop.update(cx, Desktop::start_anonymous_public);
                                    })),
                            ),
                        ),
                ),
            )
            .child(
                div()
                    .flex()
                    .justify_end()
                    .child(
                        Button::new("onboarding-quit")
                            .small()
                            .ghost()
                            .label("Quit")
                            .disabled(quitting)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.desktop.update(cx, Desktop::quit);
                            })),
                    ),
            )
    }

    fn render_tabs(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let tab_btn = |id: &'static str, label: &'static str, target: Tab| {
            let active = self.tab == target;
            div()
                .id(id)
                .flex_1()
                .py_1p5()
                .rounded(px(8.))
                .cursor_pointer()
                .bg(rgb(if active { WHITE } else { SUBTLE_BG }))
                .border_1()
                .border_color(rgb(if active { BORDER } else { SUBTLE_BG }))
                .text_color(rgb(if active { INK } else { MUTED }))
                .text_size(px(12.5))
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .flex()
                .items_center()
                .justify_center()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.tab = target;
                    cx.notify();
                }))
                .child(label)
        };

        div()
            .p_1()
            .rounded(px(11.))
            .bg(rgb(SUBTLE_BG))
            .flex()
            .gap_1()
            .child(tab_btn("tab-contribute", "Contribute", Tab::Contribute))
            .child(tab_btn("tab-schedule", "Schedule", Tab::Schedule))
            .child(tab_btn("tab-resources", "Resources", Tab::Resources))
    }

    fn render_contribute_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let d = self.desktop.read(cx);
        let enabled = d.preferences.enabled;
        let quitting = d.quitting;
        let anon_public = d.is_anonymous_public();
        let selected_pools = d.preferences.effective_pools();
        let primary_slug = selected_pools
            .first()
            .cloned()
            .unwrap_or_else(|| "public".into());
        let primary_pool_name = d
            .pools
            .iter()
            .find(|p| p.slug == primary_slug)
            .map(|p| p.name.clone())
            .unwrap_or_else(|| primary_slug.clone());
        let pools_summary = if selected_pools.len() > 1 {
            format!("Pools: {primary_pool_name} (1st) + {} more", selected_pools.len() - 1)
        } else {
            format!("Pool: {primary_pool_name}")
        };
        let schedule_summary = d.preferences.schedule.summary();
        let credits_str = if anon_public {
            "Uncredited".into()
        } else {
            d.status
                .credits
                .map(|c| format!("{c}"))
                .unwrap_or_else(|| "—".into())
        };
        let busy_str = d.status.busy.to_string();
        let completed_str = d.status.completed.to_string();
        let detail = d.status.detail.clone();
        let pools = d.pools.clone();
        let pools_loading = d.pools_loading;
        let phase_title = d.status.phase.title();
        let (phase_fg, _) = Self::phase_palette(d.status.phase);

        let stat_tile = |label: &'static str, value: String| {
            div()
                .flex_1()
                .p_2p5()
                .rounded(px(10.))
                .bg(rgb(CANVAS))
                .border_1()
                .border_color(rgb(BORDER))
                .flex()
                .flex_col()
                .gap_0p5()
                .child(
                    div()
                        .text_size(px(11.))
                        .text_color(rgb(MUTED))
                        .child(label),
                )
                .child(
                    div()
                        .text_size(px(17.))
                        .font_weight(FontWeight::BOLD)
                        .text_color(rgb(INK))
                        .child(value),
                )
        };

        div()
            .flex()
            .flex_col()
            .gap_3()
            // Prominent amber banner when volunteering anonymously on Public Network without a token
            .when(anon_public, |this| {
                this.child(
                    div()
                        .p_3()
                        .rounded(px(12.))
                        .bg(rgb(AMBER_BG))
                        .border_1()
                        .border_color(rgb(0xfcd34d))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_3()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(rgb(AMBER))
                                        .child("Uncredited Public Mode"),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(rgb(AMBER))
                                        .child("Anyone can call this worker, but without a sign-in or contribution token we cannot credit your account."),
                                ),
                        )
                        .child(
                            div().flex_shrink_0().child(
                                Button::new("anon-sign-in")
                                    .small()
                                    .primary()
                                    .label("Sign In")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.desktop.update(cx, Desktop::exit_anonymous_public);
                                    })),
                            ),
                        ),
                )
            })
            // Hero status + Start/Stop CTA
            .child(
                Self::card()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .size(px(10.))
                                            .rounded(px(999.))
                                            .bg(rgb(phase_fg)),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(15.5))
                                            .font_weight(FontWeight::BOLD)
                                            .child(phase_title),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(rgb(MUTED))
                                    .child(schedule_summary),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(stat_tile("Credits", credits_str))
                            .child(stat_tile("Active Tasks", busy_str))
                            .child(stat_tile("Completed", completed_str)),
                    )
                    .when_some(detail, |this, msg| {
                        this.child(
                            div()
                                .px_3()
                                .py_2()
                                .rounded(px(8.))
                                .bg(rgb(AMBER_BG))
                                .text_color(rgb(AMBER))
                                .text_size(px(12.))
                                .child(msg),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(rgb(MUTED))
                                    .child(pools_summary),
                            )
                            .child(if enabled {
                                Button::new("toggle-contribute")
                                    .label("Pause Contribution")
                                    .disabled(quitting)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.desktop.update(cx, Desktop::toggle_contribution);
                                    }))
                                    .into_any_element()
                            } else {
                                Button::new("toggle-contribute")
                                    .primary()
                                    .label("Start Contributing")
                                    .disabled(quitting)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.desktop.update(cx, Desktop::toggle_contribution);
                                    }))
                                    .into_any_element()
                            }),
                    ),
            )
            // Pool Picker Card
            .child(
                Self::card()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(14.))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("Choose Your Pools"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(rgb(MUTED))
                                            .child("Select one or more pools · primary runs first, extras use idle capacity"),
                                    ),
                            )
                            .child(
                                Button::new("refresh-pools")
                                    .small()
                                    .ghost()
                                    .label(if pools_loading {
                                        "Refreshing…"
                                    } else {
                                        "Refresh"
                                    })
                                    .disabled(pools_loading || quitting)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.desktop.update(cx, Desktop::refresh_pools);
                                    })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .children(pools.into_iter().enumerate().map(|(idx, pool)| {
                                let selected_pos = selected_pools.iter().position(|s| s == &pool.slug);
                                let is_selected = selected_pos.is_some();
                                let is_primary = selected_pos == Some(0);
                                let slug_for_toggle = pool.slug.clone();
                                let slug_for_primary = pool.slug.clone();
                                div()
                                    .id(("pool-row", idx))
                                    .px_3()
                                    .py_2p5()
                                    .rounded(px(11.))
                                    .cursor_pointer()
                                    .bg(rgb(if is_selected { VIOLET_SOFT } else { CANVAS }))
                                    .border_1()
                                    .border_color(rgb(if is_selected {
                                        VIOLET
                                    } else {
                                        BORDER
                                    }))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap_2()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let slug = slug_for_toggle.clone();
                                        this.desktop.update(cx, |d, cx| d.toggle_pool(slug, cx));
                                    }))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .flex()
                                            .items_center()
                                            .gap_2p5()
                                            .child(
                                                div()
                                                    .size(px(18.))
                                                    .rounded(px(5.))
                                                    .flex_shrink_0()
                                                    .bg(rgb(if is_selected { VIOLET } else { WHITE }))
                                                    .border_1()
                                                    .border_color(rgb(if is_selected { VIOLET } else { BORDER }))
                                                    .text_color(rgb(WHITE))
                                                    .text_size(px(11.))
                                                    .font_weight(FontWeight::BOLD)
                                                    .flex()
                                                    .items_center()
                                                    .justify_center()
                                                    .child(if is_selected { "✓" } else { "" }),
                                            )
                                            .child(
                                                div()
                                                    .flex_1()
                                                    .min_w_0()
                                                    .flex()
                                                    .flex_col()
                                                    .child(
                                                        div()
                                                            .text_size(px(13.))
                                                            .font_weight(FontWeight::SEMIBOLD)
                                                            .text_color(rgb(INK))
                                                            .child(pool.name),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(11.))
                                                            .text_color(rgb(MUTED))
                                                            .child(if pool.is_public {
                                                                if anon_public {
                                                                    "Open network · anonymous volunteer (uncredited)".to_string()
                                                                } else {
                                                                    "Open network · anyone can call · earns credits".to_string()
                                                                }
                                                            } else {
                                                                let serve = if pool.allow_public_serving {
                                                                    "serves public"
                                                                } else {
                                                                    "pool-only"
                                                                };
                                                                let out = if pool.allow_public_outbound {
                                                                    "public overflow on"
                                                                } else {
                                                                    "private routing"
                                                                };
                                                                format!("{} · {serve} · {out}", pool.slug)
                                                            }),
                                                    ),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex_shrink_0()
                                            .flex()
                                            .items_center()
                                            .gap_1p5()
                                            .when(is_selected && !is_primary && !pool.is_public, |this| {
                                                let p_slug = slug_for_primary.clone();
                                                this.child(
                                                    Button::new(("make-primary", idx))
                                                        .small()
                                                        .ghost()
                                                        .label("Set 1st")
                                                        .on_click(cx.listener(move |this, _, _, cx| {
                                                            cx.stop_propagation();
                                                            let slug = p_slug.clone();
                                                            this.desktop.update(cx, |d, cx| {
                                                                d.make_primary_pool(slug, cx)
                                                            });
                                                        })),
                                                )
                                            })
                                            .child(
                                                div()
                                                    .px_2()
                                                    .py_0p5()
                                                    .rounded(px(999.))
                                                    .bg(rgb(if pool.is_public {
                                                        GREEN_BG
                                                    } else {
                                                        SLATE_BG
                                                    }))
                                                    .text_color(rgb(if pool.is_public {
                                                        GREEN
                                                    } else {
                                                        SLATE
                                                    }))
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .child(if pool.is_public {
                                                        "Public"
                                                    } else {
                                                        "Private"
                                                    }),
                                            )
                                            .when(is_primary, |this| {
                                                this.child(
                                                    div()
                                                        .px_2()
                                                        .py_0p5()
                                                        .rounded(px(999.))
                                                        .bg(rgb(VIOLET))
                                                        .text_color(rgb(WHITE))
                                                        .text_size(px(10.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .child("Primary"),
                                                )
                                            })
                                            .when(is_selected && !is_primary, |this| {
                                                this.child(
                                                    div()
                                                        .px_2()
                                                        .py_0p5()
                                                        .rounded(px(999.))
                                                        .bg(rgb(WHITE))
                                                        .border_1()
                                                        .border_color(rgb(VIOLET_BORDER))
                                                        .text_color(rgb(INDIGO))
                                                        .text_size(px(10.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .child("Added"),
                                                )
                                            }),
                                    )
                            })),
                    ),
            )
    }

    fn render_schedule_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let d = self.desktop.read(cx);
        let sched = d.preferences.schedule.clone();
        let is_open = sched.is_open();
        let summary = sched.summary();
        let only_when_idle = d.preferences.only_when_idle;
        let overnight = sched.limited && sched.start > sched.end;

        let preset_btn = |id: &'static str, label: &'static str, target: Schedule| {
            let active = sched == target;
            div()
                .id(id)
                .flex_1()
                .px_2()
                .py_1p5()
                .rounded(px(8.))
                .cursor_pointer()
                .bg(rgb(if active { VIOLET_SOFT } else { CANVAS }))
                .border_1()
                .border_color(rgb(if active { VIOLET } else { BORDER }))
                .text_color(rgb(if active { INDIGO } else { INK }))
                .text_size(px(11.5))
                .font_weight(FontWeight::SEMIBOLD)
                .flex()
                .items_center()
                .justify_center()
                .on_click(cx.listener(move |this, _, _, cx| {
                    let next = target.clone();
                    this.desktop.update(cx, |d, cx| d.set_schedule(next, cx));
                }))
                .child(label)
        };

        const DAY_LABELS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

        let time_stepper = |label: &'static str,
                            value: u16,
                            is_start: bool,
                            cx: &mut Context<Self>| {
            let mk_btn = |suffix: &'static str, text: &'static str, delta: i32| {
                let id: SharedString = format!("sched-{label}-{suffix}").into();
                Button::new(id)
                    .small()
                    .ghost()
                    .label(text)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.desktop.update(cx, |d, cx| {
                            if is_start {
                                d.nudge_schedule_start(delta, cx);
                            } else {
                                d.nudge_schedule_end(delta, cx);
                            }
                        });
                    }))
            };
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .px_3()
                .py_2()
                .rounded(px(10.))
                .bg(rgb(CANVAS))
                .border_1()
                .border_color(rgb(BORDER))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_3()
                        .child(
                            div()
                                .text_size(px(12.5))
                                .text_color(rgb(MUTED))
                                .w(px(42.))
                                .child(label),
                        )
                        .child(
                            div()
                                .text_size(px(16.))
                                .font_weight(FontWeight::BOLD)
                                .text_color(rgb(INK))
                                .child(settings::format_time(value)),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .child(mk_btn("m60", "-1h", -60))
                        .child(mk_btn("m30", "-30m", -30))
                        .child(mk_btn("p30", "+30m", 30))
                        .child(mk_btn("p60", "+1h", 60)),
                )
        };

        div()
            .flex()
            .flex_col()
            .gap_3()
            // Master Schedule Card
            .child(
                Self::card()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(14.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("Contribution Schedule"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .text_color(rgb(MUTED))
                                            .child(summary),
                                    ),
                            )
                            .child(if is_open {
                                Self::pill("Window Open", GREEN, GREEN_BG)
                            } else {
                                Self::pill("Outside Window", AMBER, AMBER_BG)
                            }),
                    )
                    .child(
                        Switch::new("sched-limited")
                            .checked(sched.limited)
                            .label("Limit contribution to custom days & hours")
                            .on_click(cx.listener(|this, checked: &bool, _, cx| {
                                let val = *checked;
                                this.desktop
                                    .update(cx, |d, cx| d.toggle_schedule_limited(val, cx));
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_1p5()
                            .child(preset_btn(
                                "preset-247",
                                "24/7",
                                Schedule {
                                    limited: false,
                                    ..sched.clone()
                                },
                            ))
                            .child(preset_btn(
                                "preset-nights",
                                "Nights",
                                Schedule {
                                    limited: true,
                                    days: [true; 7],
                                    start: 22 * 60,
                                    end: 7 * 60,
                                },
                            ))
                            .child(preset_btn(
                                "preset-evenings",
                                "Evenings",
                                Schedule {
                                    limited: true,
                                    days: [true, true, true, true, true, false, false],
                                    start: 18 * 60,
                                    end: 23 * 60,
                                },
                            ))
                            .child(preset_btn(
                                "preset-weekends",
                                "Weekends",
                                Schedule {
                                    limited: true,
                                    days: [false, false, false, false, false, true, true],
                                    start: 8 * 60,
                                    end: 23 * 60,
                                },
                            )),
                    ),
            )
            // Custom Days & Time Steppers Card
            .child(
                Self::card()
                    .child(
                        div()
                            .text_size(px(12.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(INK))
                            .child("Active Days"),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_1p5()
                            .children((0..7).map(|i| {
                                let on = !sched.limited || sched.days[i];
                                div()
                                    .id(("sched-day", i))
                                    .flex_1()
                                    .py_2()
                                    .rounded(px(9.))
                                    .cursor_pointer()
                                    .bg(rgb(if on { VIOLET } else { CANVAS }))
                                    .border_1()
                                    .border_color(rgb(if on { VIOLET } else { BORDER }))
                                    .text_color(rgb(if on { WHITE } else { MUTED }))
                                    .text_size(px(12.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.desktop
                                            .update(cx, |d, cx| d.toggle_schedule_day(i, cx));
                                    }))
                                    .child(DAY_LABELS[i])
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .child(time_stepper("Start", sched.start, true, cx))
                            .child(time_stepper("End", sched.end, false, cx)),
                    )
                    .when(overnight, |this| {
                        this.child(
                            div()
                                .text_size(px(11.5))
                                .text_color(rgb(INDIGO))
                                .child("Overnight window — stays active past midnight until the end time next morning."),
                        )
                    }),
            )
            // Idle guard card
            .child(
                Self::card().child(
                    Switch::new("only-when-idle")
                        .checked(only_when_idle)
                        .label("Only contribute externally when local demand is idle")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.desktop.update(cx, Desktop::toggle_only_when_idle);
                        })),
                ),
            )
    }

    fn render_resources_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let d = self.desktop.read(cx);
        let res = d.preferences.resources;
        let max_threads = settings::available_threads().max(1);
        let gpu_enabled = d.preferences.gpu_enabled;
        let auto_upgrade = d.preferences.auto_upgrade;
        let local_api_enabled = d.preferences.local_api_enabled;
        let local_api_url = d.local_api_url();
        let local_api_key = d.local_api_key();
        let account = d.account_label();
        let quitting = d.quitting;

        let preset_row = |id_prefix: &'static str,
                          current: u64,
                          presets: &[(u64, &'static str)],
                          is_mem: bool,
                          cx: &mut Context<Self>| {
            div().flex().gap_1p5().children(presets.iter().map(|&(mib, label)| {
                let active = current == mib;
                let id: SharedString = format!("{id_prefix}-{mib}").into();
                div()
                    .id(id)
                    .flex_1()
                    .py_1p5()
                    .rounded(px(8.))
                    .cursor_pointer()
                    .bg(rgb(if active { VIOLET_SOFT } else { CANVAS }))
                    .border_1()
                    .border_color(rgb(if active { VIOLET } else { BORDER }))
                    .text_color(rgb(if active { INDIGO } else { INK }))
                    .text_size(px(11.5))
                    .font_weight(FontWeight::SEMIBOLD)
                    .flex()
                    .items_center()
                    .justify_center()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.desktop.update(cx, |d, cx| {
                            if is_mem {
                                d.set_memory_mib(mib, cx);
                            } else {
                                d.set_cache_mib(mib, cx);
                            }
                        });
                    }))
                    .child(label)
            }))
        };

        div()
            .flex()
            .flex_col()
            .gap_3()
            // Hardware Limits Card
            .child(
                Self::card()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(13.))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("CPU Threads"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(rgb(MUTED))
                                            .child(format!(
                                                "Using {} of {} available threads",
                                                res.threads, max_threads
                                            )),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1p5()
                                    .child(
                                        Button::new("threads-dec")
                                            .small()
                                            .ghost()
                                            .label("−")
                                            .disabled(res.threads <= 1)
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                let next = res.threads.saturating_sub(1).max(1);
                                                this.desktop
                                                    .update(cx, |d, cx| d.set_threads(next, cx));
                                            })),
                                    )
                                    .child(
                                        div()
                                            .w(px(30.))
                                            .text_size(px(14.))
                                            .font_weight(FontWeight::BOLD)
                                            .flex()
                                            .justify_center()
                                            .child(res.threads.to_string()),
                                    )
                                    .child(
                                        Button::new("threads-inc")
                                            .small()
                                            .ghost()
                                            .label("+")
                                            .disabled(res.threads >= max_threads)
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                let next = (res.threads + 1).min(max_threads);
                                                this.desktop
                                                    .update(cx, |d, cx| d.set_threads(next, cx));
                                            })),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1p5()
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(format!(
                                        "Model RAM Budget ({:.1} GiB)",
                                        res.memory_mib as f64 / 1024.0
                                    )),
                            )
                            .child(preset_row(
                                "ram",
                                res.memory_mib,
                                &[
                                    (2048, "2 GiB"),
                                    (4096, "4 GiB"),
                                    (8192, "8 GiB"),
                                    (16384, "16 GiB"),
                                    (32768, "32 GiB"),
                                ],
                                true,
                                cx,
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1p5()
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(format!(
                                        "Disk Shard Cache ({:.1} GiB)",
                                        res.cache_mib as f64 / 1024.0
                                    )),
                            )
                            .child(preset_row(
                                "cache",
                                res.cache_mib,
                                &[
                                    (4096, "4 GiB"),
                                    (8192, "8 GiB"),
                                    (16384, "16 GiB"),
                                    (32768, "32 GiB"),
                                    (65536, "64 GiB"),
                                ],
                                false,
                                cx,
                            )),
                    ),
            )
            // Runtime & Safety Toggles Card
            .child(
                Self::card()
                    .child(
                        Switch::new("toggle-gpu")
                            .checked(gpu_enabled)
                            .label("Use GPU acceleration when available")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.desktop.update(cx, Desktop::toggle_gpu);
                            })),
                    )
                    .child(
                        Switch::new("toggle-auto-upgrade")
                            .checked(auto_upgrade)
                            .label("Automatic signed worker upgrades")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.desktop.update(cx, Desktop::toggle_auto_upgrade);
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap_2()
                                    .child(
                                        Switch::new("toggle-local-api")
                                            .checked(local_api_enabled)
                                            .label(format!("Local OpenAI API ({local_api_url})"))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.desktop.update(cx, Desktop::toggle_local_api);
                                            })),
                                    )
                                    .when_some(local_api_key.filter(|_| local_api_enabled), |this, key| {
                                        this.child(
                                            Button::new("copy-local-api-key")
                                                .small()
                                                .ghost()
                                                .label("Copy Key")
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    cx.write_to_clipboard(gpui::ClipboardItem::new_string(key.clone()));
                                                    this.desktop.update(cx, |d, cx| {
                                                        d.notice = Some("Copied local API key for coding agents.".into());
                                                        cx.notify();
                                                    });
                                                })),
                                        )
                                    }),
                            )
                            .child(
                                div()
                                    .pl(px(42.))
                                    .text_size(px(11.))
                                    .text_color(rgb(MUTED))
                                    .child("For coding agents (OpenCode, Codex, Pi, Aider). Local dashboard is CLI-only."),
                            ),
                    ),
            )
            // Account & App Footer
            .child(
                Self::card().child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(rgb(MUTED))
                                        .child("Signed in as"),
                                )
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child(account),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .gap_1p5()
                                .child(
                                    Button::new("sign-out")
                                        .small()
                                        .ghost()
                                        .label("Sign Out")
                                        .disabled(quitting)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.desktop.update(cx, Desktop::sign_out);
                                        })),
                                )
                                .child(
                                    Button::new("quit-app")
                                        .small()
                                        .ghost()
                                        .label(if quitting { "Quitting…" } else { "Quit" })
                                        .disabled(quitting)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.desktop.update(cx, Desktop::quit);
                                        })),
                                ),
                        ),
                ),
            )
    }
}

impl Render for DesktopView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let d = self.desktop.read(cx);
        let can_contribute = d.can_contribute();
        let notice = d.startup_error.clone().or_else(|| d.notice.clone());

        div()
            .size_full()
            .bg(rgb(CANVAS))
            .text_color(rgb(INK))
            .p_4()
            .flex()
            .flex_col()
            .gap_3()
            .child(self.render_header(cx))
            .when_some(notice, |this, msg| {
                this.child(
                    div()
                        .px_3()
                        .py_2()
                        .rounded(px(10.))
                        .bg(rgb(RED_BG))
                        .border_1()
                        .border_color(rgb(0xfca5a5))
                        .text_color(rgb(RED))
                        .text_size(px(12.))
                        .child(msg),
                )
            })
            .child(
                div()
                    .id("desktop-body")
                    .flex_1()
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .child(if !can_contribute {
                        self.render_onboarding(cx).into_any_element()
                    } else {
                        div()
                            .flex()
                            .flex_col()
                            .gap_3()
                            .child(self.render_tabs(cx))
                            .child(match self.tab {
                                Tab::Contribute => self.render_contribute_tab(cx).into_any_element(),
                                Tab::Schedule => self.render_schedule_tab(cx).into_any_element(),
                                Tab::Resources => self.render_resources_tab(cx).into_any_element(),
                            })
                            .into_any_element()
                    }),
            )
    }
}
