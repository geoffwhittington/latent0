//! Super-simple system tray for Latent0 Desktop:
//! - Open Latent0
//! - Start Contribution / Stop Contribution
//! - Quit Latent0

use crate::runtime::Status;
use crate::settings::SLOTS;
use image::{Rgba, RgbaImage};
use std::sync::{OnceLock, mpsc::Sender};

#[derive(Clone, Copy)]
pub enum Action {
    ShowWindow,
    ToggleContribution,
    Quit,
}

#[derive(Clone, PartialEq, Eq)]
pub struct Appearance {
    title: String,
    busy: u64,
    frame: u8,
    contributing: bool,
}

impl Appearance {
    pub fn new(status: &Status, frame: u8, contributing: bool) -> Self {
        let title = if status.busy > 0 {
            format!("Contributing ({} of {SLOTS} slots working)", status.busy)
        } else if contributing {
            "Contributing (ready)".into()
        } else {
            "Contribution paused".into()
        };
        Self {
            title,
            busy: status.busy,
            frame,
            contributing,
        }
    }

    fn toggle_contribution_label(&self) -> &'static str {
        if self.contributing {
            "Stop Contribution"
        } else {
            "Start Contribution"
        }
    }
}

const SIZE: u32 = 32;

fn icon(state: &Appearance) -> RgbaImage {
    static MARK: OnceLock<RgbaImage> = OnceLock::new();
    let mark = MARK.get_or_init(|| {
        let logo = image::load_from_memory(include_bytes!(
            "../../../brand/icons/favicon/latent0-white-64.png"
        ))
        .expect("embedded Latent0 mark")
        .to_rgba8();
        image::imageops::resize(&logo, 24, 24, image::imageops::FilterType::Lanczos3)
    });
    let mut icon = RgbaImage::new(SIZE, SIZE);
    let template = cfg!(target_os = "macos");
    for (x, y, pixel) in mark.enumerate_pixels() {
        icon.put_pixel(x, y + 4, *pixel);
    }
    if !template {
        for (x, y, pixel) in icon.enumerate_pixels_mut() {
            if ((2..30).contains(&x) && (0..32).contains(&y))
                || ((2..30).contains(&y) && (0..32).contains(&x))
            {
                let background: [u8; 3] = if state.contributing {
                    [118, 40, 245]
                } else {
                    [72, 72, 82]
                };
                let alpha = u16::from(pixel[3]);
                for channel in 0..3 {
                    pixel[channel] = ((255 * alpha
                        + u16::from(background[channel]) * (255 - alpha))
                        / 255) as u8;
                }
                pixel[3] = 255;
            }
        }
    }

    for bar in 0..3 {
        let height = 6 + 4 * bar;
        let lit = state.busy > 0 && (bar + u32::from(state.frame)) % 3 != 2;
        let color = if lit || !template {
            if lit {
                Rgba([255, 255, 255, 255])
            } else {
                Rgba([200, 174, 249, 255])
            }
        } else {
            Rgba([255, 255, 255, if state.contributing { 110 } else { 60 }])
        };
        for x in (21 + 3 * bar)..(23 + 3 * bar) {
            for y in (24 - height)..24 {
                icon.put_pixel(x, y, color);
            }
        }
    }
    icon
}

#[cfg(target_os = "linux")]
pub use linux::Tray;

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use ksni::blocking::TrayMethods;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct Item {
        send: Sender<Action>,
        appearance: Appearance,
        available: Arc<AtomicBool>,
    }

    impl ksni::Tray for Item {
        fn id(&self) -> String {
            "com.latent0.desktop".into()
        }

        fn title(&self) -> String {
            format!("Latent0 · {}", self.appearance.title)
        }

        fn activate(&mut self, _x: i32, _y: i32) {
            let _ = self.send.send(Action::ShowWindow);
        }

        fn watcher_online(&self) {
            self.available.store(true, Ordering::Relaxed);
        }

        fn watcher_offline(&self, _: ksni::OfflineReason) -> bool {
            self.available.store(false, Ordering::Relaxed);
            true
        }

        fn icon_pixmap(&self) -> Vec<ksni::Icon> {
            let mut data = icon(&self.appearance).into_raw();
            for pixel in data.chunks_exact_mut(4) {
                pixel.rotate_right(1);
            }
            vec![ksni::Icon {
                width: SIZE as i32,
                height: SIZE as i32,
                data,
            }]
        }

        fn tool_tip(&self) -> ksni::ToolTip {
            ksni::ToolTip {
                title: self.title(),
                ..Default::default()
            }
        }

        fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
            use ksni::menu::MenuItem;
            vec![
                item("Open Latent0", Action::ShowWindow).into(),
                MenuItem::Separator,
                item(self.appearance.toggle_contribution_label(), Action::ToggleContribution).into(),
                MenuItem::Separator,
                item("Quit Latent0", Action::Quit).into(),
            ]
        }
    }

    fn item(label: &str, action: Action) -> ksni::menu::StandardItem<Item> {
        ksni::menu::StandardItem {
            label: label.into(),
            activate: Box::new(move |tray| {
                let _ = tray.send.send(action);
            }),
            ..Default::default()
        }
    }

    pub struct Tray {
        handle: ksni::blocking::Handle<Item>,
        available: Arc<AtomicBool>,
        appearance: Appearance,
    }

    impl Tray {
        pub fn new(send: Sender<Action>, appearance: Appearance) -> anyhow::Result<Self> {
            let available = Arc::new(AtomicBool::new(true));
            let handle = Item {
                send,
                appearance: appearance.clone(),
                available: available.clone(),
            }
            .assume_sni_available(true)
            .spawn()?;
            Ok(Self {
                handle,
                available,
                appearance,
            })
        }

        pub fn available(&self) -> bool {
            self.available.load(Ordering::Relaxed) && !self.handle.is_closed()
        }

        pub fn update(&mut self, appearance: Appearance) {
            if self.appearance != appearance {
                self.handle
                    .update(|item| item.appearance = appearance.clone());
                self.appearance = appearance;
            }
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "macos"))]
pub use native::Tray;

#[cfg(any(target_os = "windows", target_os = "macos"))]
mod native {
    use super::*;
    use tray_icon::{
        Icon, TrayIcon, TrayIconBuilder,
        menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem},
    };

    pub struct Tray {
        handle: TrayIcon,
        toggle_contrib: MenuItem,
        appearance: Appearance,
    }

    impl Tray {
        pub fn new(send: Sender<Action>, appearance: Appearance) -> anyhow::Result<Self> {
            let menu = Menu::new();
            let show = MenuItem::new("Open Latent0", true, None);
            let toggle_contrib = MenuItem::new(appearance.toggle_contribution_label(), true, None);
            let quit = MenuItem::new("Quit Latent0", true, None);
            menu.append_items(&[
                &show,
                &PredefinedMenuItem::separator(),
                &toggle_contrib,
                &PredefinedMenuItem::separator(),
                &quit,
            ])?;
            let actions = [
                (show.id().clone(), Action::ShowWindow),
                (toggle_contrib.id().clone(), Action::ToggleContribution),
                (quit.id().clone(), Action::Quit),
            ];
            #[cfg(target_os = "windows")]
            {
                use tray_icon::{MouseButton, MouseButtonState, TrayIconEvent};
                let click_send = send.clone();
                TrayIconEvent::set_event_handler(Some(move |event| {
                    if matches!(
                        event,
                        TrayIconEvent::Click {
                            button: MouseButton::Left,
                            button_state: MouseButtonState::Up,
                            ..
                        }
                    ) {
                        let _ = click_send.send(Action::ShowWindow);
                    }
                }));
            }
            MenuEvent::set_event_handler(Some(move |event: MenuEvent| {
                if let Some((_, action)) = actions.iter().find(|(id, _)| *id == event.id) {
                    let _ = send.send(*action);
                }
            }));
            let icon = make_icon(&appearance)?;
            let builder = TrayIconBuilder::new()
                .with_menu(Box::new(menu))
                .with_tooltip(format!("Latent0 · {}", appearance.title))
                .with_menu_on_left_click(cfg!(target_os = "macos"));
            #[cfg(target_os = "macos")]
            let builder = builder.with_icon_templated(icon);
            #[cfg(target_os = "windows")]
            let builder = builder.with_icon(icon);
            let handle = builder.build()?;
            Ok(Self {
                handle,
                toggle_contrib,
                appearance,
            })
        }

        pub fn available(&self) -> bool {
            true
        }

        pub fn update(&mut self, appearance: Appearance) {
            if self.appearance.title != appearance.title {
                let _ = self
                    .handle
                    .set_tooltip(Some(format!("Latent0 · {}", appearance.title)));
            }
            if self.appearance.contributing != appearance.contributing {
                self.toggle_contrib.set_text(appearance.toggle_contribution_label());
            }
            if self.appearance != appearance
                && let Ok(icon) = make_icon(&appearance)
            {
                #[cfg(target_os = "macos")]
                let _ = self.handle.set_icon_templated(Some(icon));
                #[cfg(target_os = "windows")]
                let _ = self.handle.set_icon(Some(icon));
            }
            self.appearance = appearance;
        }
    }

    fn make_icon(state: &Appearance) -> anyhow::Result<Icon> {
        Ok(Icon::from_rgba(icon(state).into_raw(), SIZE, SIZE)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::Phase;

    #[test]
    fn icon_animates_only_with_an_active_session() {
        let mut status = Status::new(Phase::Available);
        let first = Appearance::new(&status, 0, true);
        let next = Appearance::new(&status, 1, true);
        assert_eq!(icon(&first), icon(&next));

        status.phase = Phase::Working;
        status.busy = 1;
        let first = Appearance::new(&status, 0, true);
        let next = Appearance::new(&status, 1, true);
        assert_ne!(icon(&first), icon(&next));
        assert_eq!(first.title, "Contributing (1 of 1 slots working)");
    }
}
