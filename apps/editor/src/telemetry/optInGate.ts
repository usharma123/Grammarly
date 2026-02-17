const TELEMETRY_KEY = "gramm_telemetry_enabled";

export function isTelemetryEnabled(): boolean {
  try {
    return localStorage.getItem(TELEMETRY_KEY) === "true";
  } catch {
    return false;
  }
}

export function setTelemetryEnabled(enabled: boolean): void {
  try {
    localStorage.setItem(TELEMETRY_KEY, enabled ? "true" : "false");
  } catch {
    // localStorage unavailable
  }
}
