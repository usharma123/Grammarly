/**
 * WebWorker entrypoint for the lint engine.
 * Loads the WASM module and handles lint requests from the main thread.
 */

import type { LintReq, LintRes, LintItem } from "./engineClient";

// The WASM package is built by wasm-pack into packages/engine-wasm/pkg/
// Vite resolves this relative import at build time.
import init, {
  Engine,
} from "../../../../packages/engine-wasm/pkg/engine_wasm.js";

let engine: InstanceType<typeof Engine> | null = null;
let initPromise: Promise<void> | null = null;

async function ensureInit(): Promise<void> {
  if (engine) return;
  if (!initPromise) {
    initPromise = (async () => {
      await init();
      engine = new Engine();
    })();
  }
  await initPromise;
}

self.onmessage = async (e: MessageEvent<LintReq>) => {
  const req = e.data;

  if (req.type === "lint") {
    try {
      await ensureInit();

      let rawLints: unknown;
      if (req.toneMode && req.toneMode !== "neutral") {
        // Use lint_with_options for non-neutral tone modes
        rawLints = engine!.lint_with_options(req.text, {
          tone_mode: req.toneMode,
          max_lints: req.maxLints,
          mode: "full",
        });
      } else {
        rawLints = engine!.lint(req.text, req.maxLints, "full");
      }
      const lints: LintItem[] = (rawLints as LintItem[]) || [];

      const res: LintRes = {
        id: req.id,
        type: "lintResult",
        docVersion: req.docVersion,
        lints,
      };

      (self as unknown as Worker).postMessage(res);
    } catch (err) {
      console.error("[lintWorker] error:", err);
      // Send empty result on error so the client doesn't hang
      const res: LintRes = {
        id: req.id,
        type: "lintResult",
        docVersion: req.docVersion,
        lints: [],
      };
      (self as unknown as Worker).postMessage(res);
    }
  }
};
