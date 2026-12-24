/** Base class of every error the SDK raises from `evaluate`, the REST client and the CLI. */
export class CaudalsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CaudalsError";
  }
}

/** The API answered with an error status. */
export class CaudalsAPIError extends CaudalsError {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string,
    readonly details: unknown[] = [],
    readonly requestId?: string,
  ) {
    super(message);
    this.name = "CaudalsAPIError";
  }
}

/** The pass rate is under the bar given to `evaluate` or `assertThreshold`. */
export class ThresholdError extends CaudalsError {
  constructor(
    message: string,
    readonly passRate: number | null,
    readonly minPassRate: number,
  ) {
    super(message);
    this.name = "ThresholdError";
  }
}
