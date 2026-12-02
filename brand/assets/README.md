# Latent0 — Social & Web Asset Kit

Flat, minimal violet and white designs based on the approved Latent0 direction. Each asset is supplied as exact-dimension PNG and editable SVG. The zero uses a hollow cutout and diagonal stroke.

## Quick start

- Website previews: `web/open-graph-1200x630.png` and `web/twitter-card-1200x630.png`.
- X header: `social/x-header-1500x500.png`.
- LinkedIn company: `social/linkedin-company-cover-1128x191.png`.
- LinkedIn personal: `social/linkedin-personal-cover-1584x396.png`.
- YouTube channel: `social/youtube-channel-2560x1440.png`. IMPORTANT: the text is not constrained to the cross-device 1546x423 safe area; see `social/youtube-channel-safe-2560x1440.png` for the safe-area version.
- Instagram: square, portrait, story.
- Avatars: dark, light, violet in 128–1024px.
- Transparent wordmarks: `logos/`.

## Web integration

```html
<meta property="og:type" content="website" />
<meta property="og:title" content="Latent0 — Distributed AI" />
<meta property="og:description" content="Distributed AI. Compute from everywhere." />
<meta property="og:image" content="https://YOUR_DOMAIN/social/open-graph-1200x630.png" />
<meta property="og:image:width" content="1200" />
<meta property="og:image:height" content="630" />
<meta name="twitter:card" content="summary_large_image" />
<meta name="twitter:image" content="https://YOUR_DOMAIN/social/twitter-card-1200x630.png" />
```

Use an absolute, publicly reachable HTTPS URL for the image and update `YOUR_DOMAIN`.

## Design rules

- Ink `#0B071F`; violet `#7628F5`; lavender `#F3EDFF`; white `#FFFFFF`.
- Flat colors only: no gradients, shadows, neon or 3D.
- Keep text and logo away from platform crop zones.
- SVG is editable; PNG is export-ready.
- Platform crops and display rules change: verify in each platform before publishing.
