/** The SDK's version, sent in every ingest envelope and User-Agent. */
export const VERSION = "0.1.1";

/** The SDK's name in the ingest envelope (`sdk.name`). */
export const SDK_NAME = "caudals-typescript";

export const DEFAULT_BASE_URL = "https://api.caudals.com";

export function userAgent(): string {
  return `${SDK_NAME}/${VERSION} node/${process.versions.node} (${process.platform})`;
}
