# Grammarly-like Desktop Lint Engine

A production-quality desktop webapp with a Grammarly-tier **client-side** lint engine. The stack is Vite + React + TypeScript + TipTap on the frontend, with a Rust-to-WASM module running [Harper](https://github.com/automattic/harper) for grammar/spellcheck and an ML policy scorer (logistic regression). All lint and ML work runs inside a **WebWorker** — the main thread never blocks.

---

## Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| **Rust** (via rustup) | stable | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh` |
| **wasm-pack** | >= 0.12 | `cargo install wasm-pack` |
| **wasm32 target** | — | `rustup target add wasm32-unknown-unknown` |
| **Node.js** | >= 18 | [nodejs.org](https://nodejs.org/) |
| **pnpm** | >= 8 | `npm install -g pnpm` |

> **Note:** If you installed Rust via Homebrew instead of rustup, the wasm32 target won't be available. Use rustup for full target support.

---

## Quick Start

```bash
# 1. Clone the repo
git clone <repo-url>
cd Grammarly

# 2. Install JavaScript dependencies
pnpm install

# 3. Build the WASM engine (release, ~2 min first time)
pnpm run build:wasm

# 4. Start the dev server
pnpm run dev
```

Then open **http://localhost:5173** in your browser.

---

## All Available Commands

Run these from the **project root**:

| Command | Description |
|---------|-------------|
| `pnpm install` | Install all JS dependencies across the workspace |
| `pnpm run build:wasm` | Build the Rust engine to WASM (release mode, optimized) |
| `pnpm run build:wasm:dev` | Build the Rust engine to WASM (dev mode, fast, larger binary) |
| `pnpm run dev` | Alias for `pnpm run dev:web` |
| `pnpm run build` | Alias for `pnpm run build:web` |
| `pnpm run preview` | Alias for `pnpm run preview:web` |
| `pnpm run dev:web` | Start the website editor (`apps/editor`) in dev mode |
| `pnpm run build:web` | Build only the website editor (`apps/editor`) and copy output to root `dist/` |
| `pnpm run preview:web` | Preview only the website editor (`apps/editor`) build |
| `pnpm run dev:extension` | Build the Chrome extension workspace (`apps/extension`) in watch mode |
| `pnpm run build:extension` | Build only the extension workspace to `apps/extension/dist/` |
| `pnpm run package:extension` | Zip `apps/extension/dist/` into `apps/extension/extension.zip` |

### Manual WASM Build

If you need more control over the WASM build:

```bash
cd packages/engine-wasm

# Dev build (fast compile, unoptimized, ~20MB .wasm)
wasm-pack build --dev --target web --out-dir pkg

# Release build (slow compile, optimized + wasm-opt, ~9.7MB .wasm)
wasm-pack build --release --target web --out-dir pkg
```

### TypeScript Check

```bash
cd apps/editor
npx tsc --noEmit
```

### Website vs Extension Isolation

- Website source: `apps/editor/`
- Extension source: `apps/extension/`
- Shared engine: `packages/engine-wasm/`
- Vercel build command uses `pnpm run build:web` and ignores `apps/extension/**`

---

## Architecture

```
Browser Main Thread                         WebWorker
┌──────────────────────┐                   ┌──────────────────────────┐
│  React + TipTap      │                   │  lintWorker.ts           │
│                      │   postMessage()   │                          │
│  LintExtension.ts    |──────────────────>│  Loads WASM via init()   │
│   (debounce 200ms,   │                   │                          │
│    paragraph window, │                   │  Engine.lint(text, ...)  │
│    decorations)      │<──────────────────|  Returns LintOutput[]    │
│                      │   postMessage()   │                          │
│  App.tsx (sidebar)   │                   │  ┌────────────────────┐  │
│   lint cards +       │                   │  │ Harper LintGroup   │  │
│   suggestion pills   │                   │  │ (grammar, spell,   │  │
│                      │                   │  │  punctuation, etc) │  │
│  engineClient.ts     │                   │  ├────────────────────┤  │
│   (request/cancel    │                   │  │ ML Scorer          │  │
│    + version gating) │                   │  │ (64-dim features,  │  │
└──────────────────────┘                   │  │  logistic regr.)   │  │
                                           │  └────────────────────┘  │
                                           └──────────────────────────┘
```

### Key Design Decisions

- **Real Harper engine** — not stubs. `harper-core` 1.7 provides grammar, spelling, punctuation, capitalization, and style linting via `LintGroup::new_curated()`.
- **UTF-16 span conversion in Rust** — Harper spans use char indices (Unicode scalar values). These are converted to UTF-16 code unit offsets *before* crossing the WASM boundary, so JS/ProseMirror positions are correct even with emoji and CJK text.
- **Paragraph windowing** — only the paragraph containing the cursor is linted on each keystroke. This keeps latency low even on large documents.
- **Stale result gating** — `docVersion` is checked in both `engineClient.ts` and `LintExtension.ts`. Old results from slow lint runs are discarded.
- **ML scorer** — a 64-dim logistic regression model scores each lint for relevance. Placeholder weights (all 0.1) pass everything through; swap in trained weights later.

---

## Project Structure

```
Grammarly/
├── package.json                        # pnpm workspace root
├── pnpm-workspace.yaml                 # workspace: apps/*, packages/*
├── .npmrc                              # build-allow config
│
├── apps/editor/                        # Deployed website application
│   ├── package.json                    # React 18, TipTap 2.x, Vite 6
│   ├── vite.config.ts                  # React plugin, ES workers
│   ├── tsconfig.json                   # Strict TypeScript
│   ├── index.html                      # HTML shell
│   └── src/
│       ├── main.tsx                    # React root mount
│       ├── App.tsx                     # Editor + sidebar UI
│       ├── App.css                     # Layout, wavy underlines, cards
│       ├── engine/
│       │   ├── engineClient.ts         # Worker client (request/response + cancel)
│       │   └── lintWorker.ts           # Worker entrypoint (WASM init + message handler)
│       └── tiptap/
│           ├── LintExtension.ts        # ProseMirror plugin (debounce, decorations, offset mapping)
│           └── useLints.ts             # React hook: lint list + applySuggestion()
│
├── apps/extension/                     # Chrome extension workspace (isolated from website deploy)
│   ├── package.json                    # Extension build scripts
│   ├── vite.config.ts                  # Multi-entry build (popup/content/background)
│   ├── popup.html                      # Extension popup shell
│   ├── public/manifest.json            # Manifest V3
│   └── src/
│       ├── content.ts                  # Content script entry
│       ├── background.ts               # Service worker entry
│       └── popup.ts                    # Popup script
│
└── packages/engine-wasm/               # Rust → WASM lint engine
    ├── Cargo.toml                      # harper-core, wasm-bindgen, serde
    ├── .cargo/config.toml              # wasm32 getrandom config
    └── src/
        ├── lib.rs                      # Engine struct, #[wasm_bindgen] lint(), UTF-16 conversion
        ├── model.rs                    # LogRegModel (sigmoid, dot product, placeholder weights)
        └── featurize.rs                # 64-dim feature vector (hash-trick, spans, char ratios)
```

---

## How It Works

1. **You type** in the TipTap editor.
2. `LintExtension.ts` debounces (200ms), extracts the current paragraph's text, and sends it to the worker via `engineClient.requestLint()`.
3. The **WebWorker** calls `Engine.lint()` in WASM:
   - Parses text into a Harper `Document`
   - Runs all linters via `LintGroup.lint()`
   - Deduplicates overlapping spans
   - Converts char-index spans to UTF-16 offsets
   - Featurizes each lint (64 dimensions) and scores with the ML model
   - Returns top 30 results as JSON
4. Back on the main thread, the extension **maps UTF-16 offsets to ProseMirror positions** and creates inline decorations (wavy underlines: red/yellow/blue by severity).
5. The **sidebar** renders lint cards with messages and clickable suggestion pills.
6. Clicking a suggestion calls `applySuggestion()` which replaces the text and triggers a re-lint.

---

## Troubleshooting

### `wasm32-unknown-unknown target not found`
You're using Homebrew Rust, which doesn't support extra targets. Install via rustup instead:
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
rustup target add wasm32-unknown-unknown
```

### `getrandom` compile error on wasm32
The `.cargo/config.toml` in `packages/engine-wasm/` sets the required `getrandom_backend="wasm_js"` rustflag. If you see this error, make sure you're building from within the `packages/engine-wasm/` directory or using the workspace `pnpm run build:wasm` command.

### WASM file not found at runtime
Make sure you've run `pnpm run build:wasm` before `pnpm run dev`. The WASM package must exist at `packages/engine-wasm/pkg/` for Vite to resolve it.

### `esbuild` build script warning
pnpm may warn about ignored build scripts for esbuild. This is cosmetic — Vite still works. To silence it, run `pnpm approve-builds` and select esbuild.

---

## Production Build

```bash
# Website build only (deployed path)
pnpm run build:web

# Preview the website build
pnpm run preview:web

# Build Chrome extension separately
pnpm run build:extension
```

Website output goes to root `dist/` (copied from `apps/editor/dist/`).
Extension output goes to `apps/extension/dist/`.
The WASM binary is ~9.7MB (6.4MB gzipped).
