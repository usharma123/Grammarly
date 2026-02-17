export const EXTENSION_ENABLED_KEY = "grammarly_extension_enabled";

export interface ExtensionSettings {
  enabled: boolean;
}

export function getDefaultSettings(): ExtensionSettings {
  return { enabled: true };
}
