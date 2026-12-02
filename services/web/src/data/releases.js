/**
 * Canonical Latent0 CDN release links (https://cdn.latent0.com).
 * Kept aligned with https://cdn.latent0.com/releases/latest.json.
 */
export const RELEASE_VERSION = '0.3.0';
export const RELEASE_TAG = `v${RELEASE_VERSION}`;
export const CDN_BASE = 'https://cdn.latent0.com';
export const RELEASE_BASE = `${CDN_BASE}/releases/${RELEASE_TAG}`;

export const RELEASES = {
  version: RELEASE_VERSION,
  tag: RELEASE_TAG,
  latestJson: `${CDN_BASE}/releases/latest.json`,
  checksums: `${RELEASE_BASE}/SHA256SUMS.txt`,
  installCliScript: `${CDN_BASE}/install.sh`,
  installDesktopScript: `${CDN_BASE}/install-desktop.sh`,
  cli: {
    linuxX64: {
      label: 'Linux x86_64',
      sub: 'Ubuntu 24.04+ / GLIBC 2.39',
      filename: `latent0-${RELEASE_TAG}-linux-x86_64.tar.gz`,
      url: `${RELEASE_BASE}/latent0-${RELEASE_TAG}-linux-x86_64.tar.gz`,
    },
    linuxArm64: {
      label: 'Linux ARM64',
      sub: 'aarch64 / Graviton / Pi',
      filename: `latent0-${RELEASE_TAG}-linux-arm64.tar.gz`,
      url: `${RELEASE_BASE}/latent0-${RELEASE_TAG}-linux-arm64.tar.gz`,
    },
    windowsX64: {
      label: 'Windows x86_64',
      sub: 'Portable .zip (latent0.exe)',
      filename: `latent0-${RELEASE_TAG}-windows-x86_64.zip`,
      url: `${RELEASE_BASE}/latent0-${RELEASE_TAG}-windows-x86_64.zip`,
    },
  },
  desktop: {
    linuxX64: {
      label: 'Linux x86_64',
      sub: 'Native GPUI app + .desktop launcher',
      filename: `latent0-desktop-${RELEASE_TAG}-linux-x86_64.tar.gz`,
      url: `${RELEASE_BASE}/latent0-desktop-${RELEASE_TAG}-linux-x86_64.tar.gz`,
    },
  },
  server: {
    linuxX64: {
      label: 'Server Bundle (Linux x86_64)',
      sub: 'latent0 + api + coordinator + web',
      filename: `latent0-server-${RELEASE_TAG}-linux-x86_64.tar.gz`,
      url: `${RELEASE_BASE}/latent0-server-${RELEASE_TAG}-linux-x86_64.tar.gz`,
    },
  },
};
