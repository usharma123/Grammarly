import { EXTENSION_ENABLED_KEY, getDefaultSettings } from "./shared";

type ChromeAPI = {
  storage?: {
    local?: {
      get: (
        keys: string | string[] | Record<string, unknown> | null,
        callback: (items: Record<string, unknown>) => void
      ) => void;
    };
  };
};

const chromeApi = (globalThis as typeof globalThis & { chrome?: ChromeAPI }).chrome;

function markPage(enabled: boolean): void {
  document.documentElement.dataset.grammarlyExtension = enabled ? "enabled" : "disabled";
}

function boot(): void {
  const defaults = getDefaultSettings();
  if (!chromeApi?.storage?.local) {
    markPage(defaults.enabled);
    return;
  }

  chromeApi.storage.local.get([EXTENSION_ENABLED_KEY], (items) => {
    const enabled =
      typeof items[EXTENSION_ENABLED_KEY] === "boolean"
        ? (items[EXTENSION_ENABLED_KEY] as boolean)
        : defaults.enabled;
    markPage(enabled);
  });
}

boot();
