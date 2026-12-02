use anyhow::{Context, Result, anyhow, ensure};
use chrono::{Datelike, Local, Timelike};
use directories::BaseDirs;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};
use zeroize::Zeroizing;

pub const SLOTS: usize = 1;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Resources {
    pub threads: usize,
    pub memory_mib: u64,
    pub cache_mib: u64,
}

impl Default for Resources {
    fn default() -> Self {
        Self {
            threads: (available_threads() / 2).max(1),
            memory_mib: 2048,
            cache_mib: 4096,
        }
    }
}

pub fn available_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |cores| cores.get())
}

impl Resources {
    #[cfg(test)]
    pub fn parse(threads: &str, memory_mib: &str, cache_mib: &str) -> Result<Self> {
        let threads = threads
            .trim()
            .parse::<usize>()
            .context("Enter a whole number for CPU threads.")?;
        let memory_mib = memory_mib
            .trim()
            .parse::<u64>()
            .context("Enter a whole number for model RAM.")?;
        let cache_mib = cache_mib
            .trim()
            .parse::<u64>()
            .context("Enter a whole number for shard cache.")?;
        let budgets = Self {
            threads,
            memory_mib,
            cache_mib,
        };
        budgets.validate()?;
        ensure!(
            threads <= available_threads(),
            "This device has {} available CPU threads.",
            available_threads()
        );
        Ok(budgets)
    }

    fn validate(self) -> Result<()> {
        ensure!(self.threads > 0, "Use at least one CPU thread.");
        let supported = 1..=(u64::MAX >> 20);
        ensure!(
            supported.contains(&self.memory_mib),
            "Choose a positive model RAM budget in MiB within range."
        );
        ensure!(
            supported.contains(&self.cache_mib),
            "Choose a positive shard cache budget in MiB within range."
        );
        Ok(())
    }

    pub fn for_device(self) -> Self {
        Self {
            threads: self.threads.min(available_threads()),
            ..self
        }
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Schedule {
    pub limited: bool,
    pub days: [bool; 7],
    pub start: u16,
    pub end: u16,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            limited: false,
            days: [true, true, true, true, true, false, false],
            start: 18 * 60,
            end: 23 * 60,
        }
    }
}

impl Schedule {
    pub fn is_open(&self) -> bool {
        let now = Local::now();
        self.contains(
            now.weekday().num_days_from_monday() as usize,
            (now.hour() * 60 + now.minute()) as u16,
        )
    }

    pub fn summary(&self) -> String {
        if !self.limited {
            return "Always on (24/7)".into();
        }
        const NAMES: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
        let days: Vec<&str> = self
            .days
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| on.then_some(NAMES[i]))
            .collect();
        let day_str = if days.len() == 7 {
            "Every day".to_string()
        } else if self.days == [true, true, true, true, true, false, false] {
            "Weekdays".to_string()
        } else if self.days == [false, false, false, false, false, true, true] {
            "Weekends".to_string()
        } else if days.is_empty() {
            "No days".to_string()
        } else {
            days.join(", ")
        };
        format!(
            "{day_str} · {} – {}",
            format_time(self.start),
            format_time(self.end)
        )
    }

    fn contains(&self, day: usize, minute: u16) -> bool {
        if !self.limited {
            return true;
        }
        if self.start < self.end {
            self.days[day] && (self.start..self.end).contains(&minute)
        } else {
            (self.days[day] && minute >= self.start)
                || (self.days[(day + 6) % 7] && minute < self.end)
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.limited {
            ensure!(self.days.contains(&true), "Choose at least one day.");
            ensure!(
                self.start != self.end,
                "Choose different start and end times."
            );
            ensure!(
                self.start < 1440 && self.end < 1440,
                "Enter times in HH:MM format."
            );
        }
        Ok(())
    }
}

pub fn format_time(minutes: u16) -> String {
    let m = minutes % 1440;
    format!("{:02}:{:02}", m / 60, m % 60)
}

pub fn parse_time(text: &str) -> Result<u16> {
    let invalid = || anyhow!("Enter a time in 24-hour format, such as 18:30.");
    let (hours, minutes) = text.trim().split_once(':').ok_or_else(invalid)?;
    if !(1..=2).contains(&hours.len())
        || minutes.len() != 2
        || !hours
            .bytes()
            .chain(minutes.bytes())
            .all(|c| c.is_ascii_digit())
    {
        return Err(invalid());
    }
    let (hours, minutes) = (hours.parse::<u16>()?, minutes.parse::<u16>()?);
    if hours >= 24 || minutes >= 60 {
        return Err(invalid());
    }
    Ok(hours * 60 + minutes)
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Login {
    pub api_url: String,
    pub user_id: String,
    pub label: String,
    pub token: Zeroizing<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct TokenOverride {
    pub api_url: String,
    pub token: Zeroizing<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolOption {
    pub slug: String,
    pub name: String,
    #[serde(default)]
    pub is_public: bool,
    /// Pool-dictated policy: whether workers enrolled in this pool also serve Public Network requests.
    #[serde(default)]
    pub allow_public_serving: bool,
    /// Pool-dictated policy: whether this pool's inference requests may overflow to Public Network workers.
    #[serde(default)]
    pub allow_public_outbound: bool,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    pub enabled: bool,
    /// Legacy single-pool field (kept synced with `selected_pools[0]` for backward compatibility).
    pub selected_pool: Option<String>,
    /// Ordered list of selected compute pool slugs. First entry = Primary (own-first tier 0);
    /// additional entries = Connected pools (tier 1) or `"public"` (tier 2, idle only).
    pub selected_pools: Vec<String>,
    /// Anonymous volunteer public mode (no account/token: allowed, but uncredited with warning).
    pub anonymous_public: bool,
    /// Legacy opt-in flag (server-side pool policy is authoritative for pool workers).
    pub public_contribution_enabled: bool,
    /// Only contribute externally when local demand is idle.
    pub only_when_idle: bool,
    /// Enable GPU acceleration when available (default true).
    pub gpu_enabled: bool,
    /// Allow automatic signed binary self-upgrades from coordinator (default true).
    pub auto_upgrade: bool,
    /// Friendly name shown for this worker node.
    pub worker_name: Option<String>,
    /// Expose the local OpenAI-compatible API endpoint (`http://127.0.0.1:8080/v1`) for coding
    /// agents (OpenCode, Codex, Pi, Aider, etc.). Never serves a local web dashboard (CLI-only).
    pub local_api_enabled: bool,
    pub local_bind: String,
    pub registry_dir: Option<PathBuf>,
    pub schedule: Schedule,
    pub resources: Resources,
    pub login: Option<Login>,
    pub override_token: Option<TokenOverride>,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            enabled: false,
            selected_pool: Some("public".into()),
            selected_pools: vec!["public".into()],
            anonymous_public: false,
            public_contribution_enabled: true,
            only_when_idle: true,
            gpu_enabled: true,
            auto_upgrade: true,
            worker_name: None,
            local_api_enabled: true,
            local_bind: "127.0.0.1:8080".into(),
            registry_dir: None,
            schedule: Schedule::default(),
            resources: Resources::default(),
            login: None,
            override_token: None,
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct WorkerAccount {
    pub token: Zeroizing<String>,
    pub identity_dir: PathBuf,
}

impl Preferences {
    /// Ordered list of active pool slugs (`selected_pools`, falling back to legacy `selected_pool` or `"public"`).
    pub fn effective_pools(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .selected_pools
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if out.is_empty() {
            if let Some(single) = self
                .selected_pool
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                out.push(single.to_string());
            } else {
                out.push("public".into());
            }
        }
        out
    }

    pub fn has_account(&self, api_url: &str) -> bool {
        self.token_override(api_url).is_some()
            || self
                .login
                .as_ref()
                .is_some_and(|login| login.api_url == api_url)
    }

    pub fn token_override(&self, api_url: &str) -> Option<&TokenOverride> {
        self.override_token
            .as_ref()
            .filter(|token| token.api_url == api_url)
    }

    pub fn can_contribute(&self, api_url: &str) -> bool {
        self.has_account(api_url) || self.anonymous_public
    }

    pub fn worker_account(&self, api_url: &str, directory: &Path) -> Option<WorkerAccount> {
        let (token, identity, kind) = if let Some(token) = self.token_override(api_url) {
            (token.token.clone(), token.token.as_str(), "token")
        } else if let Some(login) = self
            .login
            .as_ref()
            .filter(|login| login.api_url == api_url)
        {
            (login.token.clone(), login.user_id.as_str(), "account")
        } else if self.anonymous_public {
            (Zeroizing::new(String::new()), "anonymous-public", "anonymous")
        } else {
            return None;
        };
        // The API pins a worker identity to one account. A token from a different account
        // needs its own worker identity, even if it was pasted while signed in.
        let digest = Sha256::new()
            .chain_update(api_url.as_bytes())
            .chain_update([0])
            .chain_update(kind.as_bytes())
            .chain_update([0])
            .chain_update(identity.as_bytes())
            .finalize();
        Some(WorkerAccount {
            token,
            identity_dir: directory.join("workers").join(format!("{kind}-{digest:x}")),
        })
    }
}

pub struct Store {
    pub directory: PathBuf,
    _lock: File,
}

impl Store {
    pub fn open() -> Result<Self> {
        let directory = BaseDirs::new()
            .context("Find this user's application data directory")?
            .data_local_dir()
            .join("Latent0");
        std::fs::create_dir_all(&directory)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700))?;
        }
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(directory.join("desktop.lock"))?;
        fs2::FileExt::try_lock_exclusive(&lock).context("Latent0 Desktop is already open")?;
        Ok(Self {
            directory,
            _lock: lock,
        })
    }

    pub fn load(&self) -> Result<Preferences> {
        match std::fs::read(self.directory.join("desktop.json")) {
            Ok(contents) => {
                let preferences: Preferences = serde_json::from_slice(&Zeroizing::new(contents))
                    .context("Read saved Latent0 preferences")?;
                preferences.schedule.validate()?;
                preferences.resources.validate()?;
                Ok(preferences)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(Preferences::default())
            }
            Err(error) => Err(error).context("Open saved Latent0 preferences"),
        }
    }

    pub fn save(&self, preferences: &Preferences) -> Result<()> {
        let mut file = tempfile::NamedTempFile::new_in(&self.directory)?;
        let contents = Zeroizing::new(serde_json::to_vec_pretty(preferences)?);
        file.write_all(&contents)?;
        file.as_file().sync_all()?;
        file.persist(self.directory.join("desktop.json"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_settings_default_for_old_profiles_and_round_trip() {
        let old: Preferences = serde_json::from_str(r#"{"enabled":true}"#).unwrap();
        assert!(old.enabled);
        assert_eq!(old.resources, Resources::default());
        let resources = Resources::parse("1", "768", "3072").unwrap();
        let saved = Preferences { resources, ..old };
        let loaded: Preferences =
            serde_json::from_str(&serde_json::to_string(&saved).unwrap()).unwrap();
        assert_eq!(loaded.resources, resources);
        assert!(Resources::parse("0", "768", "3072").is_err());
        assert!(Resources::parse("1", "0", "3072").is_err());
        assert!(Resources::parse("1", "768", &u64::MAX.to_string()).is_err());
        assert!(Resources::parse("1.5", "768", "3072").is_err());
    }

    #[test]
    fn schedule_handles_edges_and_previous_day_at_midnight() {
        let schedule = Schedule {
            limited: true,
            days: [false, false, false, false, false, false, true],
            start: 22 * 60,
            end: 6 * 60,
        };
        assert!(!schedule.contains(6, 22 * 60 - 1));
        assert!(schedule.contains(6, 22 * 60));
        assert!(schedule.contains(0, 0));
        assert!(schedule.contains(0, 6 * 60 - 1));
        assert!(!schedule.contains(0, 6 * 60));
        assert!(!schedule.contains(0, 22 * 60));
        let business = Schedule {
            limited: true,
            ..Schedule::default()
        };
        assert!(business.contains(4, 18 * 60));
        assert!(!business.contains(4, 23 * 60));
        assert!(!business.contains(5, 18 * 60));
        assert!(Schedule::default().contains(6, 9 * 60));
    }

    #[test]
    fn schedule_validates_clock_values_and_days() {
        assert_eq!(parse_time(" 8:05 ").unwrap(), 485);
        for invalid in ["24:00", "12:60", "08:5", "+4:00", "noon"] {
            assert!(parse_time(invalid).is_err(), "{invalid}");
        }
        assert!(
            Schedule {
                limited: true,
                days: [false; 7],
                ..Schedule::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            Schedule {
                limited: true,
                start: 360,
                end: 360,
                ..Schedule::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn override_wins_and_its_removal_restores_the_signed_in_identity() {
        let mut preferences = Preferences::default();
        let directory = Path::new("desktop");
        let api = "https://api.latent0.com";
        preferences.login = Some(Login {
            api_url: api.into(),
            user_id: "person".into(),
            label: "person@example.com".into(),
            token: Zeroizing::new("login".into()),
        });
        let login = preferences.worker_account(api, directory).unwrap();
        preferences.override_token = Some(TokenOverride {
            api_url: api.into(),
            token: Zeroizing::new("override".into()),
        });
        assert!(
            preferences
                .worker_account("https://other.example", directory)
                .is_none()
        );
        let overridden = preferences.worker_account(api, directory).unwrap();
        assert_eq!(overridden.token.as_str(), "override");
        assert_ne!(overridden.identity_dir, login.identity_dir);
        preferences.override_token = None;
        assert_eq!(
            preferences
                .worker_account(api, directory)
                .unwrap()
                .identity_dir,
            login.identity_dir
        );
        assert!(
            preferences
                .worker_account("https://other.example", directory)
                .is_none()
        );
    }
}
