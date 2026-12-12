---
name: RootLens Observability System
colors:
  surface: '#0b1326'
  surface-dim: '#0b1326'
  surface-bright: '#31394d'
  surface-container-lowest: '#060e20'
  surface-container-low: '#131b2e'
  surface-container: '#171f33'
  surface-container-high: '#222a3d'
  surface-container-highest: '#2d3449'
  on-surface: '#dae2fd'
  on-surface-variant: '#bec8d2'
  inverse-surface: '#dae2fd'
  inverse-on-surface: '#283044'
  outline: '#88929b'
  outline-variant: '#3e4850'
  surface-tint: '#89ceff'
  primary: '#89ceff'
  on-primary: '#00344d'
  primary-container: '#0ea5e9'
  on-primary-container: '#003751'
  inverse-primary: '#006591'
  secondary: '#d0bcff'
  on-secondary: '#3c0091'
  secondary-container: '#571bc1'
  on-secondary-container: '#c4abff'
  tertiary: '#4edea3'
  on-tertiary: '#003824'
  tertiary-container: '#00b17b'
  on-tertiary-container: '#003b26'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#c9e6ff'
  primary-fixed-dim: '#89ceff'
  on-primary-fixed: '#001e2f'
  on-primary-fixed-variant: '#004c6e'
  secondary-fixed: '#e9ddff'
  secondary-fixed-dim: '#d0bcff'
  on-secondary-fixed: '#23005c'
  on-secondary-fixed-variant: '#5516be'
  tertiary-fixed: '#6ffbbe'
  tertiary-fixed-dim: '#4edea3'
  on-tertiary-fixed: '#002113'
  on-tertiary-fixed-variant: '#005236'
  background: '#0b1326'
  on-background: '#dae2fd'
  surface-variant: '#2d3449'
typography:
  headline-xl:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '600'
    lineHeight: 24px
    letterSpacing: -0.015em
  headline-md:
    fontFamily: Inter
    fontSize: 15px
    fontWeight: '600'
    lineHeight: 20px
    letterSpacing: -0.01em
  headline-sm:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '600'
    lineHeight: 18px
    letterSpacing: -0.005em
  body-md:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
    letterSpacing: 0em
  body-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
    letterSpacing: 0em
  code-lg:
    fontFamily: JetBrains Mono
    fontSize: 13px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: -0.01em
  code-md:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
    letterSpacing: 0em
  code-sm:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '400'
    lineHeight: 14px
    letterSpacing: 0em
  badge-label:
    fontFamily: JetBrains Mono
    fontSize: 10px
    fontWeight: '600'
    lineHeight: 12px
    letterSpacing: 0.04em
  metric-display:
    fontFamily: JetBrains Mono
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 24px
    letterSpacing: -0.02em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 0.75rem
  margin: 1rem
  space-xs: 0.25rem
  space-sm: 0.375rem
  space-md: 0.5rem
  space-lg: 0.75rem
  space-xl: 1rem
---

## Brand & Style

This design system targets Site Reliability Engineers, DevOps architects, and distributed systems incident responders operating under high-cognitive-load triage conditions. The environment requires ruthless operational clarity, absolute information fidelity, and zero visual friction.

The aesthetic fuses **Modern Technical Instrument UI** with **High-Density Utilitarianism**:
- **Information Architecture:** Compact layouts, structured visual telemetry hierarchies, tabular metric discipline, and instant visual distinction between deterministic evidence and synthetic intelligence deductions.
- **Tone:** Unflinching, analytical, precise, and authoritative. It strips decorative ornamentation in favor of structural 1px borders, subtle surface elevations, and context-dependent semantic luminescence.
- **Emotional Response:** Inspires rapid situational comprehension, deep diagnostic control, and high trust during critical P0/P1 system incidents.

## Colors

The palette is engineered exclusively for high-contrast dark environments to avoid retinal fatigue over extended war-room sessions.

### Core Canvas & Surfaces
- **Canvas / App Root:** `#0F172A` (Deep Slate Canvas)
- **Base Surface:** `#1E293B` (Standard Card / Panel Layer)
- **Elevated Surface:** `#334155` (Hover States / Flyouts / Menus)
- **Subtle Surface:** `#0B1120` (Code viewports, raw telemetry backgrounds, deeply inset panels)

### Semantic & Highlighting Accents
- **Primary / Telemetry Focus:** `#0EA5E9` (Electric Sky) — Drives interactive states, primary focus anchors, and synthetic/inferred AI links.
- **Logic & Graph Topology:** `#8B5CF6` (Vivid Purple) — Dedicated to service-dependency DAG edges, cluster nodes, and distributed trace trees.
- **Observed Evidence (Deterministic Truth):** `#10B981` (Emerald) — Signifies verified traces, exact logs, healthy state signals, and factual evidence.
- **Warning & Latency Spikes:** `#F59E0B` (Amber) — Signifies degraded service, thermal throttles, and saturation warnings.
- **Critical Failure / Root Cause:** `#EF4444` (Vivid Red) — Marks verified anomalies, deadlocks, 5xx cascades, and immediate root cause paths.

### Text & Boundary Contrast
- **Text Primary:** `#F8FAFC` (Slate 50)
- **Text Secondary:** `#94A3B8` (Slate 400)
- **Text Muted:** `#64748B` (Slate 500)
- **Border Default:** `#334155` (Slate 700, 1px constant)
- **Border Subtle:** `#1E293B` (Slate 800)
- **Border Focus / Active:** `#0EA5E9` (1px Electric Sky ring)

## Typography

The typographic hierarchy enforces a strict separation between human-readable platform narratives and deterministic machine data.

- **Inter:** Reserved for structural navigation, natural-language incident summaries, modal actions, and organizational contexts. Headings use tight letter-spacing to maintain density.
- **JetBrains Mono:** Enforces monospace alignment for all telemetry data: ISO-8601 timestamps, span IDs, memory addresses, latency figures (`p99`, `p50`), raw log events, and confidence metrics. Monospace tabular sizing prevents layout jitters during real-time data streaming.

## Layout & Spacing

The layout is built for expansive workspace density on ultra-wide and high-resolution multi-monitor desktop environments.

- **Layout Grid:** A fluid 12-column or 16-column responsive split layout. Sidebars collapse to icon-only rails (48px width). The primary stage defaults to a multi-pane split: Service Dependency Topology / Trace Waterfall on the left, Evidence Dossier / Inferred Root Cause on the right.
- **Spacing Principle:** Compact 4px/6px base scale. Dense metrics cards maintain `space-sm` (6px) or `space-md` (8px) internal padding to maximize screen efficiency and minimize vertical scrolling during active outages.
- **Reflow & Responsiveness:** Below 1280px screen widths, the split view collapses into stacked tabs (Topology -> Evidence -> Inference Pipeline). Desktop multi-pane workflows prioritize horizontal real estate for trace flame graphs and correlated metric timelines.

## Elevation & Depth

This design system rejects heavy blurs, diffusion halos, and skeuomorphic drop shadows, maintaining absolute contrast and visual rigor.

- **Tonal Layering:** Depth is communicated through calibrated dark slate layers:
  - Deep Canvas (`#0F172A`)
  - Elevated Container / Grid Cell (`#1E293B`)
  - Inset Telemetry Wells (`#0B1120`)
  - Overlay Panels / Menus (`#1E293B` raised over a subtle 1px `#475569` border)
- **Low-Contrast Outlines:** Every card, container, metric block, and table row utilizes a crisp, non-diffuse 1px border (`#334155`). In interactive or active failure states, borders toggle to functional semantic colors (`#EF4444` for active root failure, `#0EA5E9` for active cursor selection).
- **Shadows:** Restricted solely to floating modal drawers and contextual popovers: `0 4px 12px rgba(0, 0, 0, 0.45)`.

## Shapes

The system relies on an exact, compact shape vocabulary (`roundedness: 1`, with custom component-specific values):

- **Panels, Cards, and Tables:** Fixed `6px` radius (`0.375rem`). This prevents wasted peripheral corner space while softening harsh brutalist corners.
- **Controls & Input Fields:** Uniform `4px` - `6px` radius.
- **Status & Classification Badges:** Full pill-shapes (`9999px`) to immediately visually differentiate categorical meta-tags and confidence indicators from rectangular layout containers.

## Components

### Buttons
- **Primary:** Solid `#0EA5E9` background, `#0F172A` text, semi-bold Inter, 6px border radius, 28px height (compact) or 32px height (standard). Hover: `#38BDF8`.
- **Secondary / Ghost:** Transparent background, 1px border (`#334155`), `#F8FAFC` text. Hover: `#1E293B` background with `#64748B` border.
- **Destructive / Rollback:** Background `#EF4444` with `#FFFFFF` text; subtle state uses `#EF4444` at 10% opacity with a 1px `#EF4444` border.

### Evidence & Reasoning Badges (Pills)
- **Observed Evidence:** Full pill (`9999px`), JetBrains Mono (`badge-label`), `#10B981` text, 1px border `#10B981` at 30% opacity, background `#10B981` at 10% opacity. Accompanied by a leading 4px filled emerald dot indicator.
- **Inferred Reasoning:** Full pill (`9999px`), JetBrains Mono (`badge-label`), `#0EA5E9` text, 1px border `#0EA5E9` at 30% opacity, background `#0EA5E9` at 10% opacity. Accompanied by a leading diamond or spark icon.
- **Confidence Indicator:** Inset pill container (`#0B1120`) housing a numerical percentage (e.g., `94.2% CONFIDENCE`) in JetBrains Mono, adjacent to an inline micro progress bar (3px tall) filled with semantic gradient (`#0EA5E9` to `#8B5CF6`).

### Telemetry Tables & Metrics Grids
- **Header:** Sticky, `#0B1120` background, uppercase Inter (`badge-label`), letter-spacing `0.05em`, `#64748B` text, 28px height.
- **Rows:** 32px fixed height, 1px border-bottom (`#334155`). Alternating row highlights disabled; row hover uses background `#334155` at 40% opacity.
- **Cells:** Numeric values formatted in JetBrains Mono with tabular figures (`tnum`).

### Input Fields & Filter Bars
- **Telemetry Query Input:** `#0B1120` background, 1px border `#334155`, `#F8FAFC` text in JetBrains Mono. 30px height. Focus state introduces a crisp 1px `#0EA5E9` border with no diffuse outer glow.

### Cards & Service Nodes
- **Container:** Background `#1E293B`, 1px border `#334155`, 6px corner radius.
- **Header:** Inset by `space-md`, border-bottom 1px `#334155`, hosting service name, health indicator dot, and latency baseline.
- **Active Incident Card:** Overrides base border with a 1px solid `#EF4444` left-border accent (3px width) to draw diagnostic eye path directly to anomalous microservices.