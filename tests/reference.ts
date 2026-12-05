import {
  createEmeans,
  finish,
  loss,
  makeDataset,
  passOrders,
  createRace,
  type DatasetId,
} from '../src/sim';

/** The problems on which this implementation is compared with the one in Faiss. */
export interface Case {
  name: string;
  dataset: DatasetId;
  n: number;
  k: number;
  epochs: number;
  /** Revival threshold handed to the reference; null lets it pick, which in 2D means off. */
  threshold: number | null;
  /** Whether one replay of this case is kept in the fixture; all are checked by validate. */
  stored: boolean;
}

export const CASES: readonly Case[] = [
  {
    name: 'two blobs',
    dataset: 'twoblobs',
    n: 2000,
    k: 8,
    epochs: 5,
    threshold: null,
    stored: true,
  },
  {
    name: 'unequal blobs',
    dataset: 'unequal',
    n: 2000,
    k: 6,
    epochs: 5,
    threshold: null,
    stored: false,
  },
  {
    name: 'elongated, 2.5 passes',
    dataset: 'elongated',
    n: 1500,
    k: 6,
    epochs: 2.5,
    threshold: null,
    stored: true,
  },
  {
    name: 'uniform, 3 passes',
    dataset: 'uniform',
    n: 1000,
    k: 12,
    epochs: 3,
    threshold: null,
    stored: true,
  },
  {
    name: 'two blobs, revival',
    dataset: 'twoblobs',
    n: 2000,
    k: 8,
    epochs: 5,
    threshold: 0.1,
    stored: false,
  },
  {
    name: 'unequal, revival',
    dataset: 'unequal',
    n: 1000,
    k: 16,
    epochs: 3,
    threshold: 0.1,
    stored: true,
  },
];

export const SEEDS = 400;

/**
 * Two samples of 400 from one distribution have a Kolmogorov-Smirnov distance above
 * 1.95 · √(2/400) = 0.138 about once in a thousand tries, so a larger distance means the
 * two implementations do not produce the same distribution of final losses.
 */
export const KS_LIMIT = 1.95 * Math.sqrt(2 / SEEDS);

/**
 * Largest allowed difference between replayed and reference centroids. The data live in the
 * unit square and the reference rounds every sum to 32-bit floats (seven digits), so a
 * faithful replay agrees to roughly 1e-6; 1e-4 leaves room for the rounding to pile up over
 * a few hundred updates and is still far below anything a different rule would produce.
 */
export const REPLAY_TOLERANCE = 1e-4;

export interface ReplayRecord {
  seed: number;
  start: number[];
  orders: number[][];
  uniforms: number[];
  batchSize: number;
  alpha0: number;
  totalSteps: number;
  epochRows: number[];
  threshold: number;
  splits: number;
  centroids: number[];
  loss: number;
}

export interface ReferenceFile {
  faiss: string;
  cases: Array<{ name: string; losses: number[]; replays: ReplayRecord[] }>;
}

/** The points of a case as the reference sees them: rounded to 32-bit floats. */
export function casePoints(item: Case): Float64Array {
  return makeDataset(item.dataset, item.n).points.map(Math.fround);
}

/** Runs this implementation on the random numbers the reference used. */
export function replay(item: Case, record: ReplayRecord) {
  const points = casePoints(item);
  const start = new Float64Array(2 * item.k);
  record.start.forEach((index, j) => {
    start[2 * j] = points[2 * index];
    start[2 * j + 1] = points[2 * index + 1];
  });
  let drawn = 0;
  const runner = createEmeans(
    {
      points,
      n: item.n,
      k: item.k,
      start,
      epochs: item.epochs,
      order: (epoch) => Int32Array.from(record.orders[epoch]),
    },
    { threshold: record.threshold, uniform: () => record.uniforms[drawn++] },
  );
  finish(runner);
  let difference = 0;
  runner.centroids.forEach((value, i) => {
    difference = Math.max(difference, Math.abs(value - record.centroids[i]));
  });
  return {
    difference,
    loss: loss(points, item.n, runner.centroids, item.k),
    batchSize: runner.recipe.batchSize,
    alpha0: runner.recipe.alpha0,
    totalSteps: runner.recipe.totalSteps,
    epochRows: runner.recipe.epochRows,
    splits: runner.revivals,
  };
}

/** Final losses of this implementation with its own starting points and shuffles. */
export function ownLosses(item: Case, seeds: number[]): number[] {
  const points = casePoints(item);
  return seeds.map((seed) => {
    const race = createRace(
      {
        points,
        n: item.n,
        k: item.k,
        epochs: item.epochs,
        init: 'random',
        seed,
        revival: (item.threshold ?? 0) > 0,
      },
      passOrders(seed, item.n),
    );
    finish(race.emeans);
    return loss(points, item.n, race.emeans.centroids, item.k);
  });
}

/** Two-sample Kolmogorov-Smirnov distance between two sorted samples. */
export function ksStatistic(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let i = 0;
  let j = 0;
  let worst = 0;
  while (i < a.length && j < b.length) {
    const value = Math.min(a[i], b[j]);
    while (i < a.length && a[i] <= value) i += 1;
    while (j < b.length && b[j] <= value) j += 1;
    worst = Math.max(worst, Math.abs(i / a.length - j / b.length));
  }
  return worst;
}
