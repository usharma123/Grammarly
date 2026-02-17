/**
 * React hook that exposes the current lint list from the TipTap LintExtension.
 */

import { useState, useEffect, useCallback, useRef } from "react";
import type { Editor } from "@tiptap/react";
import type { EditorView } from "@tiptap/pm/view";
import {
  lintPluginKey,
  applySuggestion as applyLintSuggestion,
  type LintDecoration,
} from "./LintExtension";
import { emitFeedbackEvent } from "../telemetry/feedbackEvents";

export interface UseLintResult {
  lints: LintDecoration[];
  applySuggestion: (lint: LintDecoration, suggestionIndex: number) => void;
  dismissSuggestion: (lint: LintDecoration) => void;
}

export function useLints(
  editor: Editor | null,
  toneMode: string = "neutral"
): UseLintResult {
  const [lints, setLints] = useState<LintDecoration[]>([]);
  const prevSuggestionIds = useRef<Set<string>>(new Set());

  useEffect(() => {
    if (!editor) return;

    const handler = () => {
      const state = editor.state;
      const pluginState = lintPluginKey.getState(state);
      if (pluginState) {
        setLints(pluginState.lints);
      }
    };

    editor.on("transaction", handler);

    // Initial read
    handler();

    return () => {
      editor.off("transaction", handler);
    };
  }, [editor]);

  // Emit "shown" events for newly-visible suggestion IDs
  useEffect(() => {
    const currentIds = new Set(
      lints.map((l) => l.suggestion_id).filter(Boolean)
    );
    const docCharCount = editor?.state.doc.textContent.length ?? 0;

    for (const lint of lints) {
      if (
        lint.suggestion_id &&
        !prevSuggestionIds.current.has(lint.suggestion_id)
      ) {
        emitFeedbackEvent("shown", {
          rule_id: lint.rule_id,
          family: lint.family ?? "",
          suggestion_id: lint.suggestion_id,
          severity: lint.severity,
          show_score: lint.show_score,
          doc_char_count: docCharCount,
          tone_mode: toneMode,
        });
      }
    }

    prevSuggestionIds.current = currentIds;
  }, [lints, editor, toneMode]);

  const applySuggestion = useCallback(
    (lint: LintDecoration, suggestionIndex: number) => {
      if (!editor) return;

      // Emit "accepted" event
      if (lint.suggestion_id) {
        const docCharCount = editor.state.doc.textContent.length;
        emitFeedbackEvent("accepted", {
          rule_id: lint.rule_id,
          family: lint.family ?? "",
          suggestion_id: lint.suggestion_id,
          severity: lint.severity,
          show_score: lint.show_score,
          doc_char_count: docCharCount,
          tone_mode: toneMode,
        });
      }

      applyLintSuggestion(
        editor.view as unknown as EditorView,
        lint,
        suggestionIndex
      );
    },
    [editor, toneMode]
  );

  const dismissSuggestion = useCallback(
    (lint: LintDecoration) => {
      if (!lint.suggestion_id) return;

      const docCharCount = editor?.state.doc.textContent.length ?? 0;
      emitFeedbackEvent("dismissed", {
        rule_id: lint.rule_id,
        family: lint.family ?? "",
        suggestion_id: lint.suggestion_id,
        severity: lint.severity,
        show_score: lint.show_score,
        doc_char_count: docCharCount,
        tone_mode: toneMode,
      });
    },
    [editor, toneMode]
  );

  return { lints, applySuggestion, dismissSuggestion };
}
