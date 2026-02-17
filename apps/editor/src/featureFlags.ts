export interface FeatureFlags {
  ENABLE_REWRITE_TEMPLATES_V2: boolean;
  ENABLE_MLP_RANKERS: boolean;
  ENABLE_FORMAL_TONE: boolean;
  ENABLE_FEEDBACK_EVENTS: boolean;
}

const STORAGE_KEY = "gramm_feature_flags";

const DEFAULT_FLAGS: FeatureFlags = {
  ENABLE_REWRITE_TEMPLATES_V2: true,
  ENABLE_MLP_RANKERS: true,
  ENABLE_FORMAL_TONE: false,
  ENABLE_FEEDBACK_EVENTS: false,
};

let cachedFlags: FeatureFlags | null = null;

export function getFeatureFlags(): FeatureFlags {
  if (cachedFlags) return cachedFlags;

  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) {
      const parsed = JSON.parse(stored);
      const mergedFlags: FeatureFlags = {
        ...DEFAULT_FLAGS,
        ...(parsed as Partial<FeatureFlags>),
      };
      cachedFlags = mergedFlags;
      return mergedFlags;
    }
  } catch {
    // ignore
  }

  cachedFlags = { ...DEFAULT_FLAGS };
  return cachedFlags;
}

export function setFeatureFlag<K extends keyof FeatureFlags>(
  key: K,
  value: FeatureFlags[K]
): void {
  const flags = getFeatureFlags();
  flags[key] = value;
  cachedFlags = flags;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(flags));
  } catch {
    // ignore
  }
}

export function isEnabled(key: keyof FeatureFlags): boolean {
  return getFeatureFlags()[key];
}
