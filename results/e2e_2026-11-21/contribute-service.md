# `latent0 contribute --install-service` on this host (2026-11-21, local stack only)

Stack: local coordinator (relay tickets) + account API on loopback, Postgres/Redis in docker; a fresh
account (`latent0 signup`) in its own XDG_CONFIG_HOME. systemd user manager (Ubuntu 26.04, linger on).

1. `latent0 contribute --name "svc test" --memory-mib 1024 --install-service` (with XDG_CONFIG_HOME,
   LATENT0_API_URL, LATENT0_COORDINATOR_URL, LATENT0_COORDINATOR_PUBKEY set) -> unit written to
   `~/.config/systemd/user/latent0-contribute.service`, enabled and started, exit 0. The unit holds no token
   (the profile stays 0600).
2. The API listed the account's worker as online/available after 1 s; `systemctl --user is-active` = active;
   journal: "Connected to network as svc-test-…", "Contribution active (1 session slot)".
3. `latent0 contribute --uninstall-service` -> SIGINT stop ("Contribution stopped: 0 sessions"), the API shows the
   worker `offline`, unit removed, exit 0.

The first live attempt failed: systemd does not unquote `WorkingDirectory=`. The unit test now runs
`systemd-analyze --user verify` on a generated unit, and a failed start disables and removes the unit.
