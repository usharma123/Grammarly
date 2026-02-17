import { EXTENSION_ENABLED_KEY, getDefaultSettings } from "./shared";

type ChromeAPI = {
  runtime?: {
    onInstalled?: {
      addListener: (fn: () => void) => void;
    };
  };
  storage?: {
    local?: {
      get: (
        keys: string | string[] | Record<string, unknown> | null,
        callback: (items: Record<string, unknown>) => void
      ) => void;
      set: (items: Record<string, unknown>) => void;
    };
  };
};

const chromeApi = (globalThis as typeof globalThis & { chrome?: ChromeAPI }).chrome;

chromeApi?.runtime?.onInstalled?.addListener(() => {
  const defaults = getDefaultSettings();
  chromeApi?.storage?.local?.get([EXTENSION_ENABLED_KEY], (items) => {
    if (typeof items[EXTENSION_ENABLED_KEY] !== "boolean") {
      chromeApi?.storage?.local?.set({ [EXTENSION_ENABLED_KEY]: defaults.enabled });
    }
  });
});
