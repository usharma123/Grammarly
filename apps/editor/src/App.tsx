import { useEditor, EditorContent } from "@tiptap/react";
import StarterKit from "@tiptap/starter-kit";
import { LintExtension } from "./tiptap/LintExtension";
import { useLints } from "./tiptap/useLints";
import { useState, useCallback, useEffect, useRef, useMemo } from "react";
import {
  type LintDecoration,
  setToneMode as setLintToneMode,
} from "./tiptap/LintExtension";
import {
  isTelemetryEnabled,
  setTelemetryEnabled,
} from "./telemetry/optInGate";
import { isEnabled } from "./featureFlags";

const SAMPLE_CONTENT = `<p>This is a sample paragrph with some erors in it. Teh quick brown fox jumps over the the lazy dog.</p>
<p>Their going to the store tommorow. Its a beautifull day outside and me and him wants to go for a walk.</p>
<p>The meeting was cancelled, but irregardless we should of went anyways. Each of the students have their own opinion.</p>`;

/* ── Helpers ──────────────────────────────────────────────────────────────── */

const severityConfig: Record<
  string,
  { label: string; color: string; icon: string; bg: string }
> = {
  error: {
    label: "Error",
    color: "#E8453C",
    icon: "\u2715",
    bg: "rgba(232,69,60,0.08)",
  },
  warn: {
    label: "Warning",
    color: "#E8A817",
    icon: "\u26A0",
    bg: "rgba(232,168,23,0.08)",
  },
  info: {
    label: "Suggestion",
    color: "#6C63FF",
    icon: "\u2139",
    bg: "rgba(108,99,255,0.08)",
  },
};

function categorizeLints(lints: LintDecoration[]) {
  const errors = lints.filter((l) => l.severity === "error");
  const warnings = lints.filter((l) => l.severity === "warn");
  const infos = lints.filter((l) => l.severity === "info");
  return { errors, warnings, infos };
}

function computeScore(lints: LintDecoration[]): number {
  if (lints.length === 0) return 99;
  const penalty = lints.reduce((sum, l) => {
    if (l.severity === "error") return sum + 12;
    if (l.severity === "warn") return sum + 6;
    return sum + 2;
  }, 0);
  return Math.max(0, Math.min(99, 99 - penalty));
}

function scoreGrade(score: number): string {
  if (score >= 80) return "great";
  if (score >= 50) return "okay";
  return "needs-work";
}

function getDocStats(text: string) {
  const chars = text.length;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const sentences = (text.match(/[.!?]+/g) || []).length || (words > 0 ? 1 : 0);
  const readingTime = Math.max(1, Math.ceil(words / 238));
  return { chars, words, sentences, readingTime };
}

/* ── Score Ring SVG ───────────────────────────────────────────────────────── */

function ScoreRing({
  score,
  size = 80,
  strokeWidth = 6,
}: {
  score: number;
  size?: number;
  strokeWidth?: number;
}) {
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const progress = (score / 100) * circumference;
  const grade = scoreGrade(score);

  const gradientId = `score-gradient-${size}`;

  return (
    <div className={`score-ring score-ring--${grade}`}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
        <defs>
          <linearGradient id={gradientId} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop
              offset="0%"
              stopColor={
                grade === "great"
                  ? "#15C39A"
                  : grade === "okay"
                    ? "#E8A817"
                    : "#E8453C"
              }
            />
            <stop
              offset="100%"
              stopColor={
                grade === "great"
                  ? "#0EA37E"
                  : grade === "okay"
                    ? "#D4940F"
                    : "#C73030"
              }
            />
          </linearGradient>
        </defs>
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="var(--border-subtle)"
          strokeWidth={strokeWidth}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={`url(#${gradientId})`}
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={circumference - progress}
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
          className="score-ring__progress"
        />
      </svg>
      <span className="score-ring__value">{score}</span>
    </div>
  );
}

/* ── Category Card ────────────────────────────────────────────────────────── */

function CategoryCard({
  label,
  icon,
  count,
  total,
  color,
}: {
  label: string;
  icon: string;
  count: number;
  total: number;
  color: string;
}) {
  const score = total === 0 ? 100 : Math.max(0, Math.round(100 - (count / Math.max(total, 1)) * 100));
  return (
    <div className="category-card">
      <div className="category-card__icon" style={{ color }}>
        {icon}
      </div>
      <div className="category-card__info">
        <span className="category-card__label">{label}</span>
        <span className="category-card__count">
          {count === 0 ? "Looking good" : `${count} issue${count !== 1 ? "s" : ""}`}
        </span>
      </div>
      <div className="category-card__score" style={{ color }}>
        {score}
      </div>
    </div>
  );
}

/* ── Lint Card ────────────────────────────────────────────────────────────── */

function LintCard({
  lint,
  index,
  onApply,
  onDismiss,
  editorText,
}: {
  lint: LintDecoration;
  index: number;
  onApply: (lint: LintDecoration, si: number) => void;
  onDismiss: (lint: LintDecoration) => void;
  editorText: string;
}) {
  const config = severityConfig[lint.severity] ?? severityConfig.info;
  const flaggedText = editorText.slice(lint.from - 1, lint.to - 1) || "";

  return (
    <div
      className="lint-card"
      style={{ animationDelay: `${index * 40}ms`, "--severity-color": config.color } as React.CSSProperties}
    >
      <div className="lint-card__severity-bar" style={{ backgroundColor: config.color }} />
      <div className="lint-card__content">
        <div className="lint-card__header">
          <span className="lint-card__icon" style={{ backgroundColor: config.bg, color: config.color }}>
            {config.icon}
          </span>
          <span className="lint-card__type">{config.label}</span>
          <button className="lint-card__dismiss" onClick={() => onDismiss(lint)} title="Dismiss">
            <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
              <path d="M10.5 3.5L3.5 10.5M3.5 3.5L10.5 10.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
          </button>
        </div>
        <p className="lint-card__message">{lint.message}</p>
        {flaggedText && (
          <div className="lint-card__flagged">
            <span className="lint-card__flagged-text" style={{ borderColor: config.color }}>
              {flaggedText}
            </span>
          </div>
        )}
        {lint.suggestions.length > 0 && (
          <div className="lint-card__suggestions">
            {lint.suggestions.map((suggestion, si) => (
              <button
                key={si}
                className="suggestion-pill"
                onClick={() => onApply(lint, si)}
              >
                <svg width="12" height="12" viewBox="0 0 12 12" fill="none" className="suggestion-pill__icon">
                  <path d="M2 6.5L4.5 9L10 3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                {suggestion || "(remove)"}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

/* ── Tooltip ──────────────────────────────────────────────────────────────── */

interface TooltipState {
  visible: boolean;
  x: number;
  y: number;
  lint: LintDecoration | null;
}

/* ── Main App ─────────────────────────────────────────────────────────────── */

export function App() {
  const editor = useEditor({
    extensions: [StarterKit, LintExtension],
    content: SAMPLE_CONTENT,
  });

  const [toneMode, setToneMode] = useState<"neutral" | "formal">("neutral");
  const { lints, applySuggestion, dismissSuggestion } = useLints(editor, toneMode);
  const [dismissed, setDismissed] = useState<Set<string>>(new Set());
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [docTitle, setDocTitle] = useState("Untitled document");
  const [telemetryOn, setTelemetryOn] = useState(isTelemetryEnabled);
  const [tooltip, setTooltip] = useState<TooltipState>({
    visible: false,
    x: 0,
    y: 0,
    lint: null,
  });
  const editorPaneRef = useRef<HTMLDivElement>(null);
  const tooltipHideTimer = useRef<ReturnType<typeof setTimeout>>();

  // Filter out dismissed lints
  const activeLints = useMemo(
    () => lints.filter((l) => !dismissed.has(`${l.from}-${l.to}-${l.rule_id}`)),
    [lints, dismissed]
  );

  const { errors, warnings, infos } = categorizeLints(activeLints);
  const score = computeScore(activeLints);

  // Get editor text for stats + flagged text extraction
  const editorText = editor?.state.doc.textContent ?? "";
  const stats = getDocStats(editorText);

  const handleDismiss = useCallback((lint: LintDecoration) => {
    dismissSuggestion(lint);
    setDismissed((prev) => {
      const next = new Set(prev);
      next.add(`${lint.from}-${lint.to}-${lint.rule_id}`);
      return next;
    });
  }, [dismissSuggestion]);

  // Tooltip on hover over .lint elements
  const handleEditorMouseOver = useCallback(
    (e: React.MouseEvent) => {
      const target = (e.target as HTMLElement).closest(".lint") as HTMLElement | null;
      if (!target) return;

      const rule = target.getAttribute("data-rule");
      const fromAttr = target.getAttribute("data-from");
      const toAttr = target.getAttribute("data-to");
      const from = fromAttr ? Number(fromAttr) : NaN;
      const to = toAttr ? Number(toAttr) : NaN;

      const match = activeLints.find(
        (l) => l.rule_id === rule && l.from === from && l.to === to
      ) ?? activeLints.find((l) => l.rule_id === rule);
      if (!match) return;

      clearTimeout(tooltipHideTimer.current);
      const rect = target.getBoundingClientRect();
      setTooltip({
        visible: true,
        x: rect.left + rect.width / 2,
        y: rect.top - 8,
        lint: match,
      });
    },
    [activeLints]
  );

  const handleEditorMouseOut = useCallback((e: React.MouseEvent) => {
    const target = (e.target as HTMLElement).closest(".lint");
    if (!target) return;
    tooltipHideTimer.current = setTimeout(() => {
      setTooltip((prev) => ({ ...prev, visible: false }));
    }, 200);
  }, []);

  const handleTooltipEnter = useCallback(() => {
    clearTimeout(tooltipHideTimer.current);
  }, []);

  const handleTooltipLeave = useCallback(() => {
    setTooltip((prev) => ({ ...prev, visible: false }));
  }, []);

  // Clean dismissed set when lints change
  useEffect(() => {
    setDismissed((prev) => {
      const currentKeys = new Set(lints.map((l) => `${l.from}-${l.to}-${l.rule_id}`));
      const next = new Set<string>();
      for (const key of prev) {
        if (currentKeys.has(key)) next.add(key);
      }
      return next.size !== prev.size ? next : prev;
    });
  }, [lints]);

  return (
    <div className="app-shell">
      {/* ── Header ──────────────────────────────────── */}
      <header className="header">
        <div className="header__left">
          <div className="header__logo">
            <svg width="28" height="28" viewBox="0 0 28 28" fill="none">
              <rect width="28" height="28" rx="8" fill="#15C39A" />
              <path d="M8 14.5L12 18.5L20 10" stroke="white" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <input
            className="header__title"
            value={docTitle}
            onChange={(e) => setDocTitle(e.target.value)}
            spellCheck={false}
          />
        </div>
        <div className="header__right">
          <div className="header__stat">
            <span className="header__stat-value">{stats.words}</span>
            <span className="header__stat-label">words</span>
          </div>
          <div className="header__score-mini">
            <ScoreRing score={score} size={36} strokeWidth={3} />
          </div>
          <button
            className={`header__sidebar-toggle ${sidebarOpen ? "active" : ""}`}
            onClick={() => setSidebarOpen(!sidebarOpen)}
            title={sidebarOpen ? "Hide assistant" : "Show assistant"}
          >
            <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
              <rect x="1" y="2" width="16" height="14" rx="2" stroke="currentColor" strokeWidth="1.5" />
              <line x1="11.5" y1="2" x2="11.5" y2="16" stroke="currentColor" strokeWidth="1.5" />
            </svg>
          </button>
        </div>
      </header>

      {/* ── Body ────────────────────────────────────── */}
      <div className="body">
        <div
          className="editor-pane"
          ref={editorPaneRef}
          onMouseOver={handleEditorMouseOver}
          onMouseOut={handleEditorMouseOut}
        >
          <div className="editor-surface">
            <EditorContent editor={editor} />
          </div>
        </div>

        {/* ── Sidebar ──────────────────────────────── */}
        <aside className={`sidebar ${sidebarOpen ? "sidebar--open" : "sidebar--closed"}`}>
          <div className="sidebar__inner">
            {/* Score Section */}
            <div className="sidebar__score-section">
              <ScoreRing score={score} size={96} strokeWidth={7} />
              <div className="sidebar__score-meta">
                <span className="sidebar__score-label">Overall score</span>
                <span className={`sidebar__score-grade sidebar__score-grade--${scoreGrade(score)}`}>
                  {score >= 80 ? "Great" : score >= 50 ? "Needs review" : "Needs work"}
                </span>
              </div>
            </div>

            {/* Tone Selector */}
            {isEnabled("ENABLE_FORMAL_TONE") && <div className="sidebar__tone-selector" style={{ display: "flex", gap: 8, padding: "8px 0" }}>
              <button
                className={`tone-btn ${toneMode === "neutral" ? "tone-btn--active" : ""}`}
                style={{
                  flex: 1,
                  padding: "6px 12px",
                  borderRadius: 6,
                  border: toneMode === "neutral" ? "2px solid #15C39A" : "1px solid var(--border-subtle, #e0e0e0)",
                  background: toneMode === "neutral" ? "rgba(21,195,154,0.08)" : "transparent",
                  cursor: "pointer",
                  fontSize: 13,
                  fontWeight: toneMode === "neutral" ? 600 : 400,
                  color: toneMode === "neutral" ? "#15C39A" : "var(--text-muted, #888)",
                }}
                onClick={() => {
                  setToneMode("neutral");
                  if (editor) {
                    setLintToneMode(editor.view as any, "neutral");
                  }
                }}
              >
                Neutral
              </button>
              <button
                className={`tone-btn ${toneMode === "formal" ? "tone-btn--active" : ""}`}
                style={{
                  flex: 1,
                  padding: "6px 12px",
                  borderRadius: 6,
                  border: toneMode === "formal" ? "2px solid #6C63FF" : "1px solid var(--border-subtle, #e0e0e0)",
                  background: toneMode === "formal" ? "rgba(108,99,255,0.08)" : "transparent",
                  cursor: "pointer",
                  fontSize: 13,
                  fontWeight: toneMode === "formal" ? 600 : 400,
                  color: toneMode === "formal" ? "#6C63FF" : "var(--text-muted, #888)",
                }}
                onClick={() => {
                  setToneMode("formal");
                  if (editor) {
                    setLintToneMode(editor.view as any, "formal");
                  }
                }}
              >
                Formal
              </button>
            </div>}

            {/* Categories */}
            <div className="sidebar__categories">
              <CategoryCard label="Correctness" icon={"\u2713"} count={errors.length} total={activeLints.length} color="#E8453C" />
              <CategoryCard label="Clarity" icon={"\u25CE"} count={warnings.length} total={activeLints.length} color="#E8A817" />
              <CategoryCard label="Engagement" icon={"\u2661"} count={Math.floor(infos.length / 2)} total={activeLints.length} color="#6C63FF" />
              <CategoryCard label="Delivery" icon={"\u2B06"} count={infos.length - Math.floor(infos.length / 2)} total={activeLints.length} color="#15C39A" />
            </div>

            {/* Telemetry opt-in */}
            {isEnabled("ENABLE_FEEDBACK_EVENTS") && (
              <label className="sidebar__telemetry-toggle" style={{ display: "flex", alignItems: "center", gap: 8, padding: "8px 0", fontSize: 12, color: "var(--text-muted, #888)" }}>
                <input
                  type="checkbox"
                  checked={telemetryOn}
                  onChange={(e) => {
                    const v = e.target.checked;
                    setTelemetryOn(v);
                    setTelemetryEnabled(v);
                  }}
                />
                Send anonymous feedback
              </label>
            )}

            {/* Alerts */}
            <div className="sidebar__alerts-header">
              <span className="sidebar__alerts-title">Suggestions</span>
              <span className="sidebar__alerts-count">{activeLints.length}</span>
            </div>

            {/* Lint List */}
            <div className="sidebar__lint-list">
              {activeLints.length === 0 && (
                <div className="sidebar__empty">
                  <div className="sidebar__empty-icon">
                    <svg width="48" height="48" viewBox="0 0 48 48" fill="none">
                      <circle cx="24" cy="24" r="20" stroke="#15C39A" strokeWidth="2" opacity="0.3" />
                      <path d="M16 24L22 30L34 18" stroke="#15C39A" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </div>
                  <p>Your text looks great!</p>
                  <span>Keep writing to get real-time feedback.</span>
                </div>
              )}
              {activeLints.map((lint, i) => (
                <LintCard
                  key={`${lint.from}-${lint.to}-${lint.rule_id}`}
                  lint={lint}
                  index={i}
                  onApply={applySuggestion}
                  onDismiss={handleDismiss}
                  editorText={editorText}
                />
              ))}
            </div>
          </div>
        </aside>
      </div>

      {/* ── Bottom Bar ──────────────────────────────── */}
      <footer className="bottom-bar">
        <div className="bottom-bar__stats">
          <span>{stats.words} words</span>
          <span className="bottom-bar__dot" />
          <span>{stats.chars} characters</span>
          <span className="bottom-bar__dot" />
          <span>{stats.sentences} sentences</span>
          <span className="bottom-bar__dot" />
          <span>{stats.readingTime} min read</span>
        </div>
        <div className="bottom-bar__issues">
          {errors.length > 0 && (
            <span className="bottom-bar__issue bottom-bar__issue--error">
              {errors.length} error{errors.length !== 1 ? "s" : ""}
            </span>
          )}
          {warnings.length > 0 && (
            <span className="bottom-bar__issue bottom-bar__issue--warn">
              {warnings.length} warning{warnings.length !== 1 ? "s" : ""}
            </span>
          )}
          {infos.length > 0 && (
            <span className="bottom-bar__issue bottom-bar__issue--info">
              {infos.length} suggestion{infos.length !== 1 ? "s" : ""}
            </span>
          )}
        </div>
      </footer>

      {/* ── Tooltip ─────────────────────────────────── */}
      {tooltip.visible && tooltip.lint && (
        <div
          className="hover-tooltip"
          style={{
            left: tooltip.x,
            top: tooltip.y,
          }}
          onMouseEnter={handleTooltipEnter}
          onMouseLeave={handleTooltipLeave}
        >
          <div className="hover-tooltip__inner">
            <span
              className="hover-tooltip__severity"
              style={{
                color: severityConfig[tooltip.lint.severity]?.color,
              }}
            >
              {severityConfig[tooltip.lint.severity]?.icon}{" "}
              {severityConfig[tooltip.lint.severity]?.label}
            </span>
            <p className="hover-tooltip__message">{tooltip.lint.message}</p>
            {tooltip.lint.suggestions.length > 0 && (
              <div className="hover-tooltip__suggestions">
                {tooltip.lint.suggestions.map((s, si) => (
                  <button
                    key={si}
                    className="hover-tooltip__fix"
                    onClick={() => {
                      applySuggestion(tooltip.lint!, si);
                      setTooltip((prev) => ({ ...prev, visible: false }));
                    }}
                  >
                    {s || "(remove)"} {"\u2192"}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
