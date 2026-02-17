import { EXTENSION_ENABLED_KEY, getDefaultSettings } from "./shared";

type ChromeAPI = {
  storage?: {
    local?: {
      get: (
        keys: string | string[] | Record<string, unknown> | null,
        callback: (items: Record<string, unknown>) => void
      ) => void;
      set: (
        items: Record<string, unknown>,
        callback?: () => void
      ) => void;
    };
  };
};

const chromeApi = (globalThis as typeof globalThis & { chrome?: ChromeAPI }).chrome;
const checkbox = document.getElementById("global-enabled") as HTMLInputElement | null;

if (checkbox) {
  const defaults = getDefaultSettings();

  const applyState = (enabled: boolean) => {
    checkbox.checked = enabled;
  };

  if (!chromeApi?.storage?.local) {
    applyState(defaults.enabled);
  } else {
    chromeApi.storage.local.get([EXTENSION_ENABLED_KEY], (items) => {
      const enabled =
        typeof items[EXTENSION_ENABLED_KEY] === "boolean"
          ? (items[EXTENSION_ENABLED_KEY] as boolean)
          : defaults.enabled;
      applyState(enabled);
    });

    checkbox.addEventListener("change", () => {
      chromeApi.storage?.local?.set({ [EXTENSION_ENABLED_KEY]: checkbox.checked });
    });
  }
}
