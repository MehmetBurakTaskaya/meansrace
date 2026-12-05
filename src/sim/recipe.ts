/**
 * The constants of the e-means reference implementation in Faiss 1.16.0
 * (faiss.contrib.e_means), which differ slightly from the rounded values in the paper's
 * table. Both laws are power-law fits made by the authors on embedding data sets of
 * 100,000 points and more.
 */

/** Batch law B = C · k^a · n^b · T^c, "quality" variant, which the reference picks for d ≤ 16. */
export const BATCH_LAW = { c: 0.00439175, k: 0.134749, n: 0.876473, t: 0.813344 } as const;

/** Step law α₀ = C · k^a · B^b · n^c · T^d, clamped to [1e-4, 1]. */
export const STEP_LAW = { c: 0.8244, k: -0.4617, b: 0.9003, n: -0.4498, t: -0.1057 } as const;

/** The cosine schedule ends at this fraction of α₀. */
export const STEP_FLOOR = 0.1;
/** Dead clusters are looked for after every this many updates. */
export const REVIVE_EVERY = 5;
/** A cluster is dead when its running count is below this fraction of the mean count. */
export const REVIVE_THRESHOLD = 0.1;
/** The reference switches revival off at or below this dimension, so in 2D it is off. */
export const NO_REVIVAL_MAX_D = 2;
/** Relative nudge that separates the two halves of a split cluster. */
export const SPLIT_NUDGE = 1e-4;
/** Running count every cluster starts with. */
export const INITIAL_COUNT = 2 ** -16;

export interface Recipe {
  batchSize: number;
  alpha0: number;
  /** What the two laws gave before rounding and clamping. */
  rawBatch: number;
  rawAlpha: number;
  /** Rows used in each pass; a fractional budget puts its partial pass second to last. */
  epochRows: number[];
  epochSteps: number[];
  totalSteps: number;
}

export function roundPowerOfTwo(value: number): number {
  if (value <= 1) return 1;
  const low = 2 ** Math.floor(Math.log2(value));
  const high = 2 * low;
  return value / low < high / value ? low : high;
}

/** Rounds halves to the even neighbour, as the reference's row count does. */
function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  const rest = value - floor;
  if (rest > 0.5) return floor + 1;
  if (rest < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

export function epochRows(n: number, epochs: number): number[] {
  const whole = Math.floor(epochs);
  const remainder = roundHalfEven((epochs - whole) * n);
  if (whole === 0) return [remainder];
  const rows = new Array<number>(whole - 1).fill(n);
  if (remainder > 0) rows.push(remainder);
  rows.push(n);
  return rows;
}

export function stepLaw(n: number, k: number, epochs: number, batchSize: number): number {
  return (
    STEP_LAW.c * k ** STEP_LAW.k * batchSize ** STEP_LAW.b * n ** STEP_LAW.n * epochs ** STEP_LAW.t
  );
}

/**
 * Batch size and starting step for n points, k clusters and a budget of `epochs` passes.
 * A batch size or step given by the caller replaces the law, as in the reference.
 */
export function resolveRecipe(
  n: number,
  k: number,
  epochs: number,
  given: { batchSize?: number; alpha0?: number } = {},
): Recipe {
  const rawBatch = BATCH_LAW.c * k ** BATCH_LAW.k * n ** BATCH_LAW.n * epochs ** BATCH_LAW.t;
  let batchSize: number;
  if (given.batchSize === undefined) {
    batchSize = Math.min(roundPowerOfTwo(rawBatch), Math.floor(n / 2));
    batchSize = Math.max(1, Math.min(batchSize, n));
  } else {
    batchSize = Math.min(Math.floor(given.batchSize), n);
  }
  const rawAlpha = stepLaw(n, k, epochs, batchSize);
  const alpha0 = given.alpha0 ?? Math.min(Math.max(rawAlpha, 1e-4), 1);
  const rows = epochRows(n, epochs);
  const epochSteps = rows.map((count) => Math.ceil(count / batchSize));
  return {
    batchSize,
    alpha0,
    rawBatch,
    rawAlpha,
    epochRows: rows,
    epochSteps,
    totalSteps: epochSteps.reduce((sum, steps) => sum + steps, 0),
  };
}

/** Step size at update number `step` (counted from 0): a half cosine from α₀ down to α₀/10. */
export function scheduledAlpha(alpha0: number, step: number, totalSteps: number): number {
  const fraction = Math.min(step, totalSteps) / Math.max(1, totalSteps);
  const cosine = 0.5 * (1 + Math.cos(Math.PI * fraction));
  return alpha0 * (STEP_FLOOR + (1 - STEP_FLOOR) * cosine);
}
