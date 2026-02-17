import { isTelemetryEnabled } from "./optInGate";

export interface FeedbackEvent {
  event_id: string;
  timestamp: number;
  action: "shown" | "accepted" | "dismissed" | "ignored";
  rule_id: string;
  family: string;
  suggestion_id: string;
  severity: string;
  show_score_bin: number;
  doc_len_bucket: string;
  tone_mode: string;
  model_version: string;
}

const QUEUE_KEY = "gramm_feedback_queue";
const MODEL_VERSION = "v1.0";

let queue: FeedbackEvent[] = [];

function generateEventId(): string {
  const ts = Date.now().toString(36);
  const rand = Math.random().toString(36).slice(2, 8);
  return `${ts}-${rand}`;
}

function docLenBucket(charCount: number): string {
  if (charCount < 500) return "short";
  if (charCount < 2000) return "medium";
  return "long";
}

function scoreBin(score: number): number {
  return Math.floor(score * 10) / 10;
}

export function emitFeedbackEvent(
  action: FeedbackEvent["action"],
  opts: {
    rule_id: string;
    family: string;
    suggestion_id: string;
    severity: string;
    show_score: number;
    doc_char_count: number;
    tone_mode?: string;
  }
): void {
  if (!isTelemetryEnabled()) return;

  const event: FeedbackEvent = {
    event_id: generateEventId(),
    timestamp: Date.now(),
    action,
    rule_id: opts.rule_id,
    family: opts.family,
    suggestion_id: opts.suggestion_id,
    severity: opts.severity,
    show_score_bin: scoreBin(opts.show_score),
    doc_len_bucket: docLenBucket(opts.doc_char_count),
    tone_mode: opts.tone_mode ?? "neutral",
    model_version: MODEL_VERSION,
  };

  queue.push(event);
  flushToStorage();
}

function flushToStorage(): void {
  try {
    const existing = localStorage.getItem(QUEUE_KEY);
    const prev: FeedbackEvent[] = existing ? JSON.parse(existing) : [];
    const merged = [...prev, ...queue];
    localStorage.setItem(QUEUE_KEY, JSON.stringify(merged));
    queue = [];
  } catch {
    // localStorage unavailable or full
  }
}

export function getStoredEvents(): FeedbackEvent[] {
  try {
    const raw = localStorage.getItem(QUEUE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

export function clearStoredEvents(): void {
  try {
    localStorage.removeItem(QUEUE_KEY);
  } catch {
    // ignore
  }
}

// Register sendBeacon on page hide (no-op endpoint initially)
if (typeof document !== "undefined") {
  const handleVisibilityChange = () => {
    if (document.visibilityState === "hidden") {
      flushToStorage();
      // No-op beacon: will be wired to a real endpoint later
      // navigator.sendBeacon("/api/feedback", JSON.stringify(getStoredEvents()));
    }
  };
  document.addEventListener("visibilitychange", handleVisibilityChange);
  window.addEventListener("pagehide", () => {
    flushToStorage();
  });
}
