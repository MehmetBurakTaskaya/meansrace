import {
  LLOYD_EPOCHS,
  createEmeans,
  createLloyd,
  createMiniBatch,
  initPlusPlus,
  initRandom,
  loss,
  type EmeansRunner,
  type Runner,
  type RunSetup,
} from './kmeans';
import { NO_REVIVAL_MAX_D, REVIVE_THRESHOLD, resolveRecipe } from './recipe';
import { createRng, permutation } from './rng';

export type InitKind = 'random' | 'plusplus';

export interface RaceConfig {
  points: Float64Array;
  n: number;
  k: number;
  /** Budget of the two mini-batch methods, in passes over the data. */
  epochs: number;
  init: InitKind;
  seed: number;
  /** Revive dead clusters in e-means. The reference leaves this off for 2D data. */
  revival: boolean;
}

const STREAM_INIT = 1;
const STREAM_REVIVAL = 2;
const STREAM_ORDER = 100;

/** The revival threshold the reference would use for data of this dimension. */
export function referenceThreshold(dimension: number): number {
  return dimension <= NO_REVIVAL_MAX_D ? 0 : REVIVE_THRESHOLD;
}

export function startCentroids(config: RaceConfig): Float64Array {
  const rng = createRng(config.seed, STREAM_INIT);
  return config.init === 'plusplus'
    ? initPlusPlus(config.points, config.n, config.k, rng)
    : initRandom(config.points, config.n, config.k, rng);
}

/**
 * The shuffle of every pass, drawn once per seed and handed to both mini-batch methods, so
 * that they are fed exactly the same batches in the same order.
 */
export function passOrders(seed: number, n: number): (epoch: number) => Int32Array {
  const cache: Int32Array[] = [];
  return (epoch) => (cache[epoch] ??= permutation(n, createRng(seed, STREAM_ORDER + epoch)));
}

export interface Race {
  setup: RunSetup;
  lloyd: Runner;
  minibatch: Runner;
  emeans: EmeansRunner;
}

/** Three runners on the same points, from the same starting centroids. */
export function createRace(config: RaceConfig, order = passOrders(config.seed, config.n)): Race {
  const setup: RunSetup = {
    points: config.points,
    n: config.n,
    k: config.k,
    start: startCentroids(config),
    epochs: config.epochs,
    order,
  };
  const revivalRng = createRng(config.seed, STREAM_REVIVAL);
  const emeans = createEmeans(setup, {
    threshold: config.revival ? REVIVE_THRESHOLD : 0,
    uniform: revivalRng.next,
  });
  return {
    setup,
    lloyd: createLloyd(setup, LLOYD_EPOCHS),
    // Sculley's method has no rule for its batch size; it is given the one e-means uses.
    minibatch: createMiniBatch(setup, emeans.recipe.batchSize),
    emeans,
  };
}

export function finish(runner: Runner): void {
  while (!runner.done) runner.step();
}

/** Centroids that no point is nearest to. */
export function deadClusters(
  points: Float64Array,
  n: number,
  centroids: Float64Array,
  k: number,
): number {
  const labels = new Uint8Array(n);
  loss(points, n, centroids, k, labels);
  const used = new Uint8Array(k);
  for (let i = 0; i < n; i++) used[labels[i]] = 1;
  let dead = 0;
  for (let j = 0; j < k; j++) if (!used[j]) dead += 1;
  return dead;
}

/** Budgets tried when asking how many passes a mini-batch method needs. */
export const BUDGETS: readonly number[] = [1, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 15, 25];

/**
 * "Got there" means: a loss no more than this fraction above the loss of Lloyd's algorithm
 * after 25 passes from the same start. Without some slack the question has no stable answer
 * on small data, where the methods often end in the very same arrangement and differ in the
 * twelfth digit.
 */
export const REACH_SLACK = 0.001;

/** A run ended in a clearly worse arrangement if its loss is this far above the best seen. */
export const WORSE_BY = 0.1;

export interface SeedStudy {
  seed: number;
  /** Final loss of each method: Lloyd after 25 passes, the others after `epochs`. */
  lloyd: number;
  minibatch: number;
  emeans: number;
  /**
   * Passes needed to get within REACH_SLACK of Lloyd's 25-pass loss: for Lloyd the first
   * pass that does; for the others the smallest budget in BUDGETS whose finished run does.
   * Infinity if none does.
   */
  lloydReach: number;
  minibatchReach: number;
  emeansReach: number;
  dead: { lloyd: number; minibatch: number; emeans: number };
  revivals: number;
}

/** Everything the analysis panel needs from one seed. */
export function studySeed(config: RaceConfig, slack = REACH_SLACK): SeedStudy {
  const { points, n, k } = config;
  const order = passOrders(config.seed, n);
  const first = createRace(config, order);

  const curve: number[] = [];
  while (!first.lloyd.done) {
    first.lloyd.step();
    curve.push(loss(points, n, first.lloyd.centroids, k));
  }
  const lloyd = curve[curve.length - 1];
  const goal = lloyd * (1 + slack);
  const lloydReach = curve.findIndex((value) => value <= goal) + 1;

  let minibatch = NaN;
  let emeans = NaN;
  let minibatchReach = Infinity;
  let emeansReach = Infinity;
  let revivals = 0;
  const dead = {
    lloyd: deadClusters(points, n, first.lloyd.centroids, k),
    minibatch: 0,
    emeans: 0,
  };
  const budgets = BUDGETS.includes(config.epochs) ? BUDGETS : [...BUDGETS, config.epochs];
  for (const epochs of [...budgets].sort((a, b) => a - b)) {
    const own = epochs === config.epochs;
    // A method that has already got there is only run again at the page's own budget.
    const needE = own || emeansReach === Infinity;
    const needM = own || minibatchReach === Infinity;
    if (!needE && !needM) continue;
    const race = createRace({ ...config, epochs }, order);
    if (needE) {
      finish(race.emeans);
      const value = loss(points, n, race.emeans.centroids, k);
      if (value <= goal && epochs < emeansReach) emeansReach = epochs;
      if (own) {
        emeans = value;
        revivals = race.emeans.revivals;
        dead.emeans = deadClusters(points, n, race.emeans.centroids, k);
      }
    }
    if (needM) {
      finish(race.minibatch);
      const value = loss(points, n, race.minibatch.centroids, k);
      if (value <= goal && epochs < minibatchReach) minibatchReach = epochs;
      if (own) {
        minibatch = value;
        dead.minibatch = deadClusters(points, n, race.minibatch.centroids, k);
      }
    }
  }
  return {
    seed: config.seed,
    lloyd,
    minibatch,
    emeans,
    lloydReach,
    minibatchReach,
    emeansReach,
    dead,
    revivals,
  };
}

export interface MethodSummary {
  median: number;
  best: number;
  worst: number;
  /** Share of runs whose loss is more than WORSE_BY above the best loss of any run. */
  worseShare: number;
  /** Median passes to get there; Infinity if fewer than half the runs ever do. */
  medianReach: number;
  /** Share of runs that got there within 25 passes. */
  reachedShare: number;
  meanDead: number;
  /**
   * Final loss against Lloyd's from the same start: shares of runs that ended lower, within
   * REACH_SLACK either way, and higher.
   */
  versusLloyd: { lower: number; level: number; higher: number };
}

export function quantile(sorted: ArrayLike<number>, q: number): number {
  if (sorted.length === 0) return NaN;
  const at = (sorted.length - 1) * q;
  const low = Math.floor(at);
  const high = Math.ceil(at);
  const a = sorted[low];
  const b = sorted[high];
  // Infinity minus infinity has no value, and both ends being equal needs no blend.
  return a === b ? a : a + (b - a) * (at - low);
}

export function summarise(studies: SeedStudy[]): {
  best: number;
  methods: Record<'lloyd' | 'minibatch' | 'emeans', MethodSummary>;
} {
  const names = ['lloyd', 'minibatch', 'emeans'] as const;
  let best = Infinity;
  for (const study of studies) best = Math.min(best, study.lloyd, study.minibatch, study.emeans);
  const methods = {} as Record<(typeof names)[number], MethodSummary>;
  for (const name of names) {
    const losses = studies.map((study) => study[name]).sort((a, b) => a - b);
    const reach = studies
      .map((study) => study[`${name}Reach` as 'lloydReach' | 'minibatchReach' | 'emeansReach'])
      .sort((a, b) => a - b);
    const count = Math.max(1, studies.length);
    methods[name] = {
      median: quantile(losses, 0.5),
      best: losses[0] ?? NaN,
      worst: losses[losses.length - 1] ?? NaN,
      worseShare: losses.filter((value) => value > best * (1 + WORSE_BY)).length / count,
      medianReach: quantile(reach, 0.5),
      reachedShare: reach.filter((value) => Number.isFinite(value)).length / count,
      meanDead: studies.reduce((sum, study) => sum + study.dead[name], 0) / count,
      versusLloyd: {
        lower: studies.filter((s) => s[name] < s.lloyd * (1 - REACH_SLACK)).length / count,
        level:
          studies.filter(
            (s) => s[name] >= s.lloyd * (1 - REACH_SLACK) && s[name] <= s.lloyd * (1 + REACH_SLACK),
          ).length / count,
        higher: studies.filter((s) => s[name] > s.lloyd * (1 + REACH_SLACK)).length / count,
      },
    };
  }
  return { best, methods };
}

/** Batch size and step the laws give for this problem, for the page to quote. */
export function recipeFor(n: number, k: number, epochs: number) {
  return resolveRecipe(n, k, epochs);
}
