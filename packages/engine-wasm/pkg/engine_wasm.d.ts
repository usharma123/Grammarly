/* tslint:disable */
/* eslint-disable */

export class Engine {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Run the lint engine on the provided text.
     *
     * Returns a JSON array of lint objects with UTF-16 spans.
     * `max_lints`: cap on number of results (0 = no cap, default 30)
     * `mode`: "full" or "paragraph" (currently unused, reserved for future)
     */
    lint(text: string, max_lints: number, _mode: string): any;
    /**
     * Run the lint engine with extended options.
     *
     * `options_js` is a JS object with optional fields:
     *   - `tone_mode`: "neutral" | "formal" (default "neutral")
     *   - `max_lints`: u32 (default 30)
     *   - `mode`: string (reserved)
     */
    lint_with_options(text: string, options_js: any): any;
    /**
     * Create a new lint engine with Harper's curated dictionary, default rules,
     * and custom Weir style rules.
     */
    constructor();
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_engine_free: (a: number, b: number) => void;
    readonly engine_lint: (a: number, b: number, c: number, d: number, e: number, f: number) => number;
    readonly engine_lint_with_options: (a: number, b: number, c: number, d: number) => number;
    readonly engine_new: () => number;
    readonly __wbindgen_export: (a: number, b: number) => number;
    readonly __wbindgen_export2: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_export3: (a: number) => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
