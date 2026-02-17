/**
 * TipTap extension that integrates the lint engine via ProseMirror plugin.
 *
 * - Debounces lint requests (200ms)
 * - Extracts paragraph-window text around the cursor
 * - Maps UTF-16 offsets from WASM back to ProseMirror positions
 * - Renders wavy underline decorations
 * - Provides applySuggestion() for one-click fixes
 */

import { Extension } from "@tiptap/core";
import { Plugin, PluginKey } from "@tiptap/pm/state";
import { Decoration, DecorationSet } from "@tiptap/pm/view";
import type { EditorView } from "@tiptap/pm/view";
import type { Transaction } from "@tiptap/pm/state";
import { EngineClient, type LintItem } from "../engine/engineClient";

export interface LintDecoration extends LintItem {
  from: number;
  to: number;
}

export interface LintPluginState {
  decorations: DecorationSet;
  lints: LintDecoration[];
  docVersion: number;
  toneMode?: string;
}

export const lintPluginKey = new PluginKey<LintPluginState>("lintPlugin");

const DEBOUNCE_MS = 200;
const FULL_DOC_CHAR_THRESHOLD = 2000;

/**
 * Map window-local UTF-16 offsets to absolute ProseMirror positions.
 *
 * Walks text nodes within [windowStart, windowEnd] to build a mapping
 * from cumulative UTF-16 offset → PM position.
 */
function mapWindowOffsetsToDoc(
  view: EditorView,
  windowStart: number,
  windowEnd: number,
  lints: LintItem[]
): LintDecoration[] {
  const { doc } = view.state;

  // Build segments: array of { utf16Offset, pmPos, utf16Len }
  const segments: { utf16Start: number; pmPos: number; text: string }[] = [];
  let utf16Offset = 0;
  let lastBlockAnchor = -1;
  let hasAnyTextSegment = false;

  doc.nodesBetween(windowStart, windowEnd, (node, pos) => {
    if (node.isText && node.text) {
      // Mirror textBetween(..., "\\n", "\\n"): add one separator between block nodes.
      const resolved = doc.resolve(pos);
      let blockAnchor = 0;
      for (let d = resolved.depth; d >= 0; d--) {
        const ancestor = resolved.node(d);
        if (ancestor.isBlock) {
          blockAnchor = resolved.start(d);
          break;
        }
      }
      if (hasAnyTextSegment && blockAnchor !== lastBlockAnchor) {
        utf16Offset += 1;
      }

      const textStart = Math.max(pos, windowStart);
      const textEnd = Math.min(pos + node.nodeSize, windowEnd);
      const relStart = textStart - pos;
      const relEnd = textEnd - pos;
      const slice = node.text.slice(relStart, relEnd);

      segments.push({
        utf16Start: utf16Offset,
        pmPos: textStart,
        text: slice,
      });

      // Count UTF-16 code units in this slice
      for (const ch of slice) {
        utf16Offset += ch.length; // JS string .length gives UTF-16 code units
      }
      lastBlockAnchor = blockAnchor;
      hasAnyTextSegment = true;
    } else if (!node.isText && !node.isBlock && pos >= windowStart) {
      // Non-text inline nodes (e.g. hard break) contribute to offset
      utf16Offset += 1; // Typically replaced by \n in textBetween
    }
  });

  // For block boundaries that become \n in textBetween, we account for them
  // by adding separators. The textBetween call uses "\n" as block separator.

  return lints
    .map((lint) => {
      const from = utf16TopmPos(segments, lint.start);
      const to = utf16TopmPos(segments, lint.end);
      if (from === -1 || to === -1 || from >= to) return null;
      return { ...lint, from, to };
    })
    .filter((l): l is LintDecoration => l !== null);
}

/**
 * Binary-search-like conversion from UTF-16 offset to PM position.
 */
function utf16TopmPos(
  segments: { utf16Start: number; pmPos: number; text: string }[],
  utf16Target: number
): number {
  if (segments.length === 0) return -1;
  if (utf16Target <= segments[0].utf16Start) return segments[0].pmPos;

  let prevSegEnd = segments[0].utf16Start;
  for (const seg of segments) {
    const segUtf16Len = [...seg.text].reduce(
      (acc, ch) => acc + ch.length,
      0
    );
    const segEnd = seg.utf16Start + segUtf16Len;

    // Target fell into a synthetic separator between segments.
    if (utf16Target > prevSegEnd && utf16Target < seg.utf16Start) {
      return seg.pmPos;
    }

    if (utf16Target >= seg.utf16Start && utf16Target <= segEnd) {
      // Walk char by char within the segment
      let utf16Pos = seg.utf16Start;
      let charIdx = 0;
      for (const ch of seg.text) {
        if (utf16Pos >= utf16Target) break;
        utf16Pos += ch.length;
        charIdx += ch.length; // Use JS string length for slice offset
      }
      return seg.pmPos + charIdx;
    }
    prevSegEnd = segEnd;
  }
  const lastSeg = segments[segments.length - 1];
  const lastLen = [...lastSeg.text].reduce((acc, ch) => acc + ch.length, 0);
  return lastSeg.pmPos + lastLen;
}

export const LintExtension = Extension.create({
  name: "lintExtension",

  addProseMirrorPlugins() {
    const engineClient = new EngineClient();
    let debounceTimer: ReturnType<typeof setTimeout> | null = null;

    const plugin: Plugin<LintPluginState> = new Plugin<LintPluginState>({
      key: lintPluginKey,

      state: {
        init(): LintPluginState {
          return {
            decorations: DecorationSet.empty,
            lints: [],
            docVersion: 0,
          };
        },

        apply(
          tr: Transaction,
          prev: LintPluginState
        ): LintPluginState {
          // Check for our own meta
          const lintMeta = tr.getMeta(lintPluginKey);
          if (lintMeta) {
            return lintMeta as LintPluginState;
          }

          // If the doc changed, map decorations forward and bump version
          if (tr.docChanged) {
            return {
              decorations: prev.decorations.map(tr.mapping, tr.doc),
              lints: prev.lints,
              docVersion: prev.docVersion + 1,
            };
          }

          return prev;
        },
      },

      props: {
        decorations(state): DecorationSet {
          return plugin.getState(state)?.decorations ?? DecorationSet.empty;
        },
      },

      view(view) {
        // Initial lint on load
        scheduleLint(view);

        return {
          update(view, prevState) {
            if (view.state.doc !== prevState.doc) {
              scheduleLint(view);
            }
          },
          destroy() {
            if (debounceTimer) clearTimeout(debounceTimer);
            engineClient.dispose();
          },
        };
      },
    });

    function scheduleLint(view: EditorView) {
      if (debounceTimer) clearTimeout(debounceTimer);

      debounceTimer = setTimeout(() => {
        runLint(view);
      }, DEBOUNCE_MS);
    }

    async function runLint(view: EditorView) {
      const state = view.state;
      const pluginState = lintPluginKey.getState(state);
      if (!pluginState) return;

      const docVersion = pluginState.docVersion;

      // Determine lint window:
      // - Full doc for short texts (better coverage for multi-paragraph drafts)
      // - Paragraph around cursor for larger docs (keeps latency low)
      let windowStart = 0;
      let windowEnd = state.doc.content.size;
      const fullDocText = state.doc.textBetween(0, state.doc.content.size, "\n", "\n");
      const useFullDoc = fullDocText.length <= FULL_DOC_CHAR_THRESHOLD;

      if (!useFullDoc) {
        const { $from } = state.selection;
        // Try to get the nearest block node boundaries
        const depth = $from.depth;
        if (depth > 0) {
          windowStart = $from.before(depth);
          windowEnd = $from.after(depth);
        }
      }

      // Extract text with \n as block separator
      const text = state.doc.textBetween(windowStart, windowEnd, "\n", "\n");

      if (!text.trim()) return;

      try {
        const toneMode = pluginState.toneMode;
        const res = await engineClient.requestLint(
          text,
          docVersion,
          windowStart,
          30,
          toneMode
        );

        // Guard: check if docVersion is still current
        const currentState = view.state;
        const currentPluginState = lintPluginKey.getState(currentState);
        if (!currentPluginState || currentPluginState.docVersion !== docVersion) {
          return; // stale
        }

        // Map offsets to PM positions
        const mappedLints = mapWindowOffsetsToDoc(
          view,
          windowStart,
          windowEnd,
          res.lints
        );

        // Build decorations
        const decorations = DecorationSet.create(
          currentState.doc,
          mappedLints.map((lint) =>
            Decoration.inline(lint.from, lint.to, {
              class: `lint lint-${lint.severity}`,
              "data-rule": lint.rule_id,
              "data-from": String(lint.from),
              "data-to": String(lint.to),
            })
          )
        );

        // Dispatch update
        const tr = view.state.tr.setMeta(lintPluginKey, {
          decorations,
          lints: mappedLints,
          docVersion,
        } satisfies LintPluginState);

        view.dispatch(tr);
      } catch {
        // Request was cancelled or failed — ignore
      }
    }

    return [plugin];
  },
});

/**
 * Update the tone mode and trigger a re-lint.
 */
export function setToneMode(
  view: EditorView,
  toneMode: string
): void {
  const state = view.state;
  const pluginState = lintPluginKey.getState(state);
  if (!pluginState) return;

  const tr = state.tr.setMeta(lintPluginKey, {
    ...pluginState,
    toneMode,
    docVersion: pluginState.docVersion + 1,
  } satisfies LintPluginState);

  view.dispatch(tr);
}

/**
 * Apply a suggestion to the editor.
 */
export function applySuggestion(
  view: EditorView,
  lint: LintDecoration,
  suggestionIndex: number
): void {
  const suggestion = lint.suggestions[suggestionIndex];
  if (suggestion === undefined) return;

  const { state } = view;
  const { tr } = state;

  if (suggestion === "") {
    // Remove suggestion
    tr.delete(lint.from, lint.to);
  } else {
    tr.replaceWith(
      lint.from,
      lint.to,
      state.schema.text(suggestion)
    );
  }

  view.dispatch(tr);
}
