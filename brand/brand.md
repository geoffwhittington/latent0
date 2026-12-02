# Latent0 — Brand Guidelines

## Identity

**Brand name:** Latent0 (digit zero, not letter O or Ø).

**Core message:** Distributed AI. Shared compute.

**Supporting line:** Compute from everywhere.

**Positioning:** Community-powered AI inference. Users can pay for inference, contribute compute for credits, or eventually earn money for verified contributions.

## Logo system

The official identity is the word **Latent** with a highlighted geometric **0**. The zero uses a diagonal negative-space slash to make it recognizable and suggest a connection across distributed devices. No separate decorative emblem is required for the wordmark.

- **Primary:** dark ink `Latent` + violet zero on light backgrounds.
- **All white:** single-color white logo with a fully transparent background, for dark surfaces.
- **All black:** single-color ink logo with a fully transparent background, for light surfaces.
- **All violet:** single-color violet logo with a fully transparent background, for neutral surfaces.
- **Symbol:** use the slashed zero as an avatar, app icon or favicon.
- **Stacked:** use for square and vertical placements.

Keep clear space around the logo of at least half the zero's width. Do not stretch, rotate, outline, add shadows, use glossy gradients, or place on visually busy backgrounds without contrast. Use the single-color logo for embroidery and print.

**Transparency:** Every file in `logos/*/*-transparent.svg` and its matching PNG is transparent, including the cut-out center and slash. White variants may appear invisible in image viewers with a white canvas; place them over a dark background to inspect.

## Color

| Token | Hex | Use |
|---|---|---|
| Violet | `#7628F5` | Logo zero, actions, links, highlights |
| Indigo | `#4F00D7` | Stronger accents, hover states |
| Ink | `#0B071F` | Headlines, dark surfaces |
| Lavender | `#F3EDFF` | Selected states, soft panels |
| White | `#FFFFFF` | Primary canvas, reverse text |

Keep backgrounds mostly white, use violet sparingly, and maintain accessible contrast for body text.

## Typography

- **Headlines and wordmark direction:** Sora Bold / SemiBold.
- **Body and UI:** Inter Regular / Medium.
- **Code:** JetBrains Mono or a platform monospace.
- **Fallbacks:** Arial / sans-serif.

The supplied SVG wordmarks use editable live text with a system-font approximation. For production-exact Sora wordmarks, set Sora in your design tool and convert the finalized text to outlines. No font files are distributed in this kit.

## Visual language

Flat, geometric, minimal. Rounded cards, thin lavender borders, high whitespace, and restrained purple accents. Network visuals use small nodes and connecting lines, representing compute from many devices. Avoid globes, orbit rings, glow, glassmorphism and 3D effects as part of the core logo. They can be optional illustrations, not identity marks.

## Voice

Clear, technical and direct. Describe demonstrated features precisely. Prefer **verified computation** to unqualified **trustless inference**. Do not claim private inference is immune to colluding workers. Avoid invented network metrics, earnings projections or model support.

## Usage

- Website header: primary wordmark.
- Dark footer: all-white wordmark.
- Docs and CLI: primary or monochrome wordmark.
- Favicon / app / social avatar: zero-only icon.
- Developer assets: use `tokens/brand.css` and `tokens/colors.json`.
- Social previews: `social/og-card.svg`.

## File formats

SVG files are editable and scale cleanly; PNGs are high-resolution raster exports. All monochrome transparent variants have no background fill.

## Reference

The original approved visual exploration is included under `reference/`. This kit is a vector interpretation of that design, not a pixel-identical tracing of the generated image.


## Logo geometry (corrected 2026-11-19)

- The **0** is positioned immediately after the final **t** with a controlled optical gap (12 vector units).
- The zero is a true counterform: its center and diagonal slash are **transparent cutouts**, not white fills.
- All SVG wordmarks are converted to paths, so rendering does not depend on local font installation.
- White, black and violet transparent variants must preserve transparency in the zero counter.
