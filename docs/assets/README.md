# `docs/assets/`

Images used by the README and the docs.

## Purpose

Holds small images such as the README teaser and diagrams.

## Put here

- Small images such as diagrams, preferably SVG.
- The README teaser and short looping previews of demos and simulation data (animated WebP, up to 2 MiB per file).

## Do not put here

- Videos, datasets or large media → Hugging Face / ModelScope, referenced through `manifests/`.

## Rules

- Keep files small; prefer SVG for diagrams so they stay sharp and diffable.
- Use only labels approved for publication. A method shown in a reported result can have a preview before its implementation is available. Keep internal identifiers out of the media.
- Before publication, check the report figure, diagrams, recordings and simulation renders for sensitive details and permission to share them. Include any visible third-party materials in the review. Keep approvals and source references outside Git with the [release evidence](../../.github/CONTRIBUTING.md#releases).

## Imports

- Not applicable: this directory holds no Python code.

## Status

V1.0: Files here: `teaser.webp` (Figure 1 of the technical report without its dataset strip), `pipeline.svg` (the stage diagram of the README; its colors follow the viewer's light or dark scheme), `policy_*.webp` (the real station seen from above under three policy types) and `demo_*.webp` (more real-robot clips), both with the name and the playback speed as part of the picture, and `sim_*.webp` (simulation renders at the resolution of the dataset videos). The README and [demo gallery](../demos.md) show the clips three in a row without spaces between them: every clip carries a transparent gutter on its left and right.
