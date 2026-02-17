/**
 * Worker client for the lint engine.
 * Handles request/response lifecycle with automatic cancellation of stale requests.
 */

export interface LintItem {
  start: number;
  end: number;
  message: string;
  severity: "error" | "warn" | "info";
  rule_id: string;
  suggestions: string[];
  show_score: number;
  suggestion_id: string;
  family: string;
  source: string;
}

export interface LintReq {
  id: number;
  type: "lint";
  text: string;
  docVersion: number;
  windowStart: number;
  maxLints: number;
  toneMode?: string;
}

export interface LintRes {
  id: number;
  type: "lintResult";
  docVersion: number;
  lints: LintItem[];
}

export class EngineClient {
  private worker: Worker;
  private nextId = 0;
  private latestVersion = -1;
  private pending: Map<
    number,
    { resolve: (res: LintRes) => void; reject: (err: Error) => void }
  > = new Map();

  constructor() {
    this.worker = new Worker(
      new URL("./lintWorker.ts", import.meta.url),
      { type: "module" }
    );

    this.worker.onmessage = (e: MessageEvent<LintRes>) => {
      const res = e.data;
      const entry = this.pending.get(res.id);
      if (entry) {
        this.pending.delete(res.id);
        // Only resolve if the docVersion is still current
        if (res.docVersion >= this.latestVersion) {
          entry.resolve(res);
        }
        // Silently drop stale results
      }
    };

    this.worker.onerror = (err) => {
      console.error("[EngineClient] worker error:", err);
    };
  }

  /**
   * Request linting for the given text.
   * Automatically invalidates any pending requests with older docVersions.
   */
  requestLint(
    text: string,
    docVersion: number,
    windowStart: number,
    maxLints = 30,
    toneMode?: string
  ): Promise<LintRes> {
    this.latestVersion = docVersion;

    // Reject all older pending requests
    for (const [id, entry] of this.pending) {
      entry.reject(new Error("cancelled"));
      this.pending.delete(id);
    }

    const id = this.nextId++;
    const req: LintReq = {
      id,
      type: "lint",
      text,
      docVersion,
      windowStart,
      maxLints,
      toneMode,
    };

    return new Promise<LintRes>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage(req);
    });
  }

  dispose(): void {
    this.worker.terminate();
    for (const [, entry] of this.pending) {
      entry.reject(new Error("disposed"));
    }
    this.pending.clear();
  }
}
