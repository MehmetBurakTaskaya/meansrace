import {
  INITIAL_COUNT,
  REVIVE_EVERY,
  SPLIT_NUDGE,
  resolveRecipe,
  scheduledAlpha,
  type Recipe,
} from './recipe';
import { permutation, type Rng } from './rng';

export type Method = 'lloyd' | 'minibatch' | 'emeans';
export const METHODS: readonly Method[] = ['lloyd', 'minibatch', 'emeans'];

/** Lloyd's algorithm is given this many passes, the yardstick the e-means paper uses. */
export const LLOYD_EPOCHS = 25;

/**
 * Index of the centroid nearest to (x, y); ties go to the lower index. The squared distance
 * is left in `nearestDistance`.
 */
let nearestDistance = 0;
function nearest(x: number, y: number, centroids: Float64Array, k: number): number {
  let best = 0;
  let bestD = Infinity;
  for (let j = 0; j < k; j++) {
    const dx = x - centroids[2 * j];
    const dy = y - centroids[2 * j + 1];
    const d = dx * dx + dy * dy;
    if (d < bestD) {
      bestD = d;
      best = j;
    }
  }
  nearestDistance = bestD;
  return best;
}

/**
 * The loss every lane is judged by: the mean squared distance from each of the n points to
 * its nearest centroid. Fills `labels` with the nearest centroid of each point if given.
 */
export function loss(
  points: Float64Array,
  n: number,
  centroids: Float64Array,
  k: number,
  labels?: Uint8Array,
): number {
  let total = 0;
  for (let i = 0; i < n; i++) {
    const j = nearest(points[2 * i], points[2 * i + 1], centroids, k);
    total += nearestDistance;
    if (labels) labels[i] = j;
  }
  return total / n;
}

/** k distinct points picked at random, as the reference does when given no centroids. */
export function initRandom(points: Float64Array, n: number, k: number, rng: Rng): Float64Array {
  const order = permutation(n, rng);
  const centroids = new Float64Array(2 * k);
  for (let j = 0; j < k; j++) {
    centroids[2 * j] = points[2 * order[j]];
    centroids[2 * j + 1] = points[2 * order[j] + 1];
  }
  return centroids;
}

/**
 * k-means++ seeding: the first centroid is a random point, each further one a point drawn
 * with probability proportional to its squared distance from the centroids chosen so far.
 */
export function initPlusPlus(points: Float64Array, n: number, k: number, rng: Rng): Float64Array {
  const centroids = new Float64Array(2 * k);
  const d2 = new Float64Array(n).fill(Infinity);
  let pick = rng.int(n);
  for (let j = 0; j < k; j++) {
    const cx = points[2 * pick];
    const cy = points[2 * pick + 1];
    centroids[2 * j] = cx;
    centroids[2 * j + 1] = cy;
    let total = 0;
    for (let i = 0; i < n; i++) {
      const dx = points[2 * i] - cx;
      const dy = points[2 * i + 1] - cy;
      const d = dx * dx + dy * dy;
      if (d < d2[i]) d2[i] = d;
      total += d2[i];
    }
    let target = rng.next() * total;
    pick = n - 1;
    for (let i = 0; i < n; i++) {
      target -= d2[i];
      if (target < 0) {
        pick = i;
        break;
      }
    }
  }
  return centroids;
}

export interface Revival {
  /** The dead cluster that was moved, and the cluster it was split off from. */
  cluster: number;
  donor: number;
}

export interface Runner {
  readonly method: Method;
  readonly k: number;
  /** Current centroids, x0, y0, x1, y1, … Updated in place by step(). */
  readonly centroids: Float64Array;
  /** Points looked at so far; divided by n this is the work done, in epochs. */
  pointsSeen: number;
  /** Points looked at when the run is over. */
  readonly totalPoints: number;
  updates: number;
  done: boolean;
  /** Points the next step will look at: a whole pass, a batch, or none for the closing step. */
  readonly nextCost: number;
  /** Revivals made by the latest step, and the total so far. */
  lastRevivals: Revival[];
  revivals: number;
  /** One update: a whole pass for Lloyd, one batch for the other two. */
  step(): void;
}

export interface RunSetup {
  points: Float64Array;
  n: number;
  k: number;
  /** Starting centroids; copied, never changed. */
  start: Float64Array;
  /** Budget in passes over the data for the two mini-batch methods. */
  epochs: number;
  /** The order the points are visited in during pass number `epoch`. */
  order: (epoch: number) => Int32Array;
}

/**
 * Lloyd's algorithm: give every point to its nearest centroid, move every centroid to the
 * mean of its points, repeat. A centroid that is left with no points stays where it is.
 */
export function createLloyd(setup: RunSetup, passes = LLOYD_EPOCHS): Runner {
  const { points, n, k } = setup;
  const centroids = Float64Array.from(setup.start);
  const sums = new Float64Array(2 * k);
  const counts = new Float64Array(k);
  const runner: Runner = {
    method: 'lloyd',
    k,
    centroids,
    pointsSeen: 0,
    totalPoints: passes * n,
    updates: 0,
    done: passes === 0,
    get nextCost() {
      return runner.done ? 0 : n;
    },
    lastRevivals: [],
    revivals: 0,
    step() {
      if (runner.done) return;
      sums.fill(0);
      counts.fill(0);
      for (let i = 0; i < n; i++) {
        const x = points[2 * i];
        const y = points[2 * i + 1];
        const j = nearest(x, y, centroids, k);
        sums[2 * j] += x;
        sums[2 * j + 1] += y;
        counts[j] += 1;
      }
      for (let j = 0; j < k; j++) {
        if (counts[j] > 0) {
          centroids[2 * j] = sums[2 * j] / counts[j];
          centroids[2 * j + 1] = sums[2 * j + 1] / counts[j];
        }
      }
      runner.updates += 1;
      runner.pointsSeen += n;
      runner.done = runner.updates >= passes;
    },
  };
  return runner;
}

/** Walks the passes of a recipe batch by batch; shared by the two mini-batch methods. */
function batchWalker(recipe: Recipe, order: (epoch: number) => Int32Array) {
  let epoch = 0;
  let offset = 0;
  let current: Int32Array | null = null;
  return {
    get epoch() {
      return epoch;
    },
    /** The next batch as a view into the pass order, or null when the budget is used up. */
    next(): Int32Array | null {
      while (epoch < recipe.epochRows.length && offset >= recipe.epochRows[epoch]) {
        epoch += 1;
        offset = 0;
        current = null;
      }
      if (epoch >= recipe.epochRows.length) return null;
      current ??= order(epoch);
      const end = Math.min(offset + recipe.batchSize, recipe.epochRows[epoch]);
      const batch = current.subarray(offset, end);
      offset = end;
      return batch;
    },
    /** Size of the batch next() would return, without taking it. */
    peek(): number {
      let e = epoch;
      let o = offset;
      while (e < recipe.epochRows.length && o >= recipe.epochRows[e]) {
        e += 1;
        o = 0;
      }
      return e >= recipe.epochRows.length ? 0 : Math.min(recipe.batchSize, recipe.epochRows[e] - o);
    },
  };
}

/**
 * Classic mini-batch k-means (Sculley 2010). Each centroid keeps a count of every point it
 * has ever been given and moves towards a new point by one over that count, so it is at all
 * times the plain average of everything it has seen. The steps therefore shrink for good.
 */
export function createMiniBatch(setup: RunSetup, batchSize: number): Runner {
  const { points, n, k } = setup;
  const recipe = resolveRecipe(n, k, setup.epochs, { batchSize });
  const centroids = Float64Array.from(setup.start);
  const seen = new Float64Array(k);
  const walker = batchWalker(recipe, setup.order);
  const cached = new Int32Array(recipe.batchSize);
  const runner: Runner = {
    method: 'minibatch',
    k,
    centroids,
    pointsSeen: 0,
    totalPoints: recipe.epochRows.reduce((sum, rows) => sum + rows, 0),
    updates: 0,
    done: false,
    get nextCost() {
      return runner.done ? 0 : walker.peek();
    },
    lastRevivals: [],
    revivals: 0,
    step() {
      if (runner.done) return;
      const batch = walker.next();
      if (!batch) {
        runner.done = true;
        return;
      }
      // All of the batch is assigned before any centroid moves, as in the paper.
      for (let b = 0; b < batch.length; b++) {
        const i = batch[b];
        cached[b] = nearest(points[2 * i], points[2 * i + 1], centroids, k);
      }
      for (let b = 0; b < batch.length; b++) {
        const i = batch[b];
        const j = cached[b];
        seen[j] += 1;
        const rate = 1 / seen[j];
        centroids[2 * j] += rate * (points[2 * i] - centroids[2 * j]);
        centroids[2 * j + 1] += rate * (points[2 * i + 1] - centroids[2 * j + 1]);
      }
      runner.updates += 1;
      runner.pointsSeen += batch.length;
      runner.done = runner.pointsSeen >= runner.totalPoints;
    },
  };
  return runner;
}

export interface EmeansRunner extends Runner {
  readonly recipe: Recipe;
  /** Running count N of every cluster. */
  readonly usage: Float64Array;
  /** Step size used by the latest update. */
  alpha: number;
  /** True once the last pass is over and only the closing means are left to take. */
  closing: boolean;
}

export interface EmeansOptions {
  /** Revival threshold τ; 0 switches revival off, which is the reference's choice in 2D. */
  threshold: number;
  /** Uniform numbers for choosing which clusters to split. */
  uniform: () => number;
  batchSize?: number;
  alpha0?: number;
}

/**
 * e-means, after Algorithm 1 of the paper and the NumPy reference in Faiss 1.16.0.
 *
 * Every cluster keeps a running count N and a running sum S of the points it was given, both
 * exponential moving averages over batches:
 *
 *   N ← (1 − α) N + α · (points of this batch given to the cluster)
 *   S ← (1 − α) S + α · (sum of those points)
 *
 * and its centroid is S / N. Like the reference this stores N and the centroid, which is
 * the same thing written differently. The run ends with one more step that costs no pass:
 * every centroid is replaced by the plain mean of the points it was given during the last
 * pass.
 */
export function createEmeans(setup: RunSetup, options: EmeansOptions): EmeansRunner {
  const { points, n, k } = setup;
  const recipe = resolveRecipe(n, k, setup.epochs, options);
  const centroids = Float64Array.from(setup.start);
  const usage = new Float64Array(k).fill(INITIAL_COUNT);
  const sums = new Float64Array(2 * k);
  const counts = new Float64Array(k);
  const passSums = new Float64Array(2 * k);
  const passCounts = new Float64Array(k);
  const walker = batchWalker(recipe, setup.order);
  let passOfTotals = -1;

  function revive(): Revival[] {
    let total = 0;
    for (let j = 0; j < k; j++) total += usage[j];
    const limit = (total * options.threshold) / k;
    const dead: number[] = [];
    const donors: number[] = [];
    for (let j = 0; j < k; j++) {
      if (usage[j] < limit) dead.push(j);
      else if (usage[j] > 0) donors.push(j);
    }
    const splits = Math.min(dead.length, donors.length);
    if (splits === 0) return [];
    // Donors are drawn without replacement with probability proportional to their count,
    // by giving each a Gumbel-perturbed key and taking the largest. One uniform number is
    // drawn per cluster whether or not it can donate, to stay in step with the reference.
    const keys = new Float64Array(k).fill(-Infinity);
    for (let j = 0; j < k; j++) {
      const u = Math.max(options.uniform(), Number.MIN_VALUE);
      if (usage[j] >= limit && usage[j] > 0) keys[j] = Math.log(usage[j]) - Math.log(-Math.log(u));
    }
    donors.sort((a, b) => keys[b] - keys[a]);
    const made: Revival[] = [];
    for (let s = 0; s < splits; s++) {
      const donor = donors[s];
      const cluster = dead[s];
      for (let axis = 0; axis < 2; axis++) {
        // Alternating signs per coordinate push the two halves apart along a diagonal.
        const nudge = axis % 2 === 0 ? SPLIT_NUDGE : -SPLIT_NUDGE;
        const value = centroids[2 * donor + axis];
        centroids[2 * donor + axis] = value * (1 - nudge);
        centroids[2 * cluster + axis] = value * (1 + nudge);
      }
      if (
        centroids[2 * donor] === centroids[2 * cluster] &&
        centroids[2 * donor + 1] === centroids[2 * cluster + 1]
      ) {
        // A donor sitting exactly on the origin cannot be split by scaling.
        centroids[2 * cluster] += Number.MIN_VALUE;
      }
      usage[donor] /= 2;
      usage[cluster] = usage[donor];
      made.push({ cluster, donor });
    }
    return made;
  }

  const runner: EmeansRunner = {
    method: 'emeans',
    k,
    centroids,
    recipe,
    usage,
    alpha: recipe.alpha0,
    closing: false,
    pointsSeen: 0,
    totalPoints: recipe.epochRows.reduce((sum, rows) => sum + rows, 0),
    updates: 0,
    done: false,
    get nextCost() {
      return runner.done || runner.closing ? 0 : walker.peek();
    },
    lastRevivals: [],
    revivals: 0,
    step() {
      if (runner.done) return;
      runner.lastRevivals = [];
      if (runner.closing) {
        for (let j = 0; j < k; j++) {
          if (passCounts[j] > 0) {
            centroids[2 * j] = passSums[2 * j] / passCounts[j];
            centroids[2 * j + 1] = passSums[2 * j + 1] / passCounts[j];
          }
        }
        runner.closing = false;
        runner.done = true;
        return;
      }
      const batch = walker.next();
      if (!batch) {
        runner.done = true;
        return;
      }
      if (walker.epoch !== passOfTotals) {
        passOfTotals = walker.epoch;
        passSums.fill(0);
        passCounts.fill(0);
      }
      sums.fill(0);
      counts.fill(0);
      for (let b = 0; b < batch.length; b++) {
        const i = batch[b];
        const x = points[2 * i];
        const y = points[2 * i + 1];
        const j = nearest(x, y, centroids, k);
        sums[2 * j] += x;
        sums[2 * j + 1] += y;
        counts[j] += 1;
      }
      for (let j = 0; j < 2 * k; j++) passSums[j] += sums[j];
      for (let j = 0; j < k; j++) passCounts[j] += counts[j];

      const alpha = scheduledAlpha(recipe.alpha0, runner.updates, recipe.totalSteps);
      runner.alpha = alpha;
      // With a step of exactly one the old counts are thrown away, not decayed.
      const replace = alpha === 1;
      if (!replace) for (let j = 0; j < k; j++) usage[j] *= 1 - alpha;
      for (let j = 0; j < k; j++) {
        if (counts[j] === 0) continue;
        const mass = (replace ? 0 : usage[j]) + alpha * counts[j];
        const weight = (alpha * counts[j]) / mass;
        const meanX = sums[2 * j] / counts[j];
        const meanY = sums[2 * j + 1] / counts[j];
        centroids[2 * j] += weight * (meanX - centroids[2 * j]);
        centroids[2 * j + 1] += weight * (meanY - centroids[2 * j + 1]);
        usage[j] = mass;
      }
      if (options.threshold > 0 && (runner.updates + 1) % REVIVE_EVERY === 0) {
        runner.lastRevivals = revive();
        runner.revivals += runner.lastRevivals.length;
      }
      runner.updates += 1;
      runner.pointsSeen += batch.length;
      if (runner.pointsSeen >= runner.totalPoints) runner.closing = true;
    },
  };
  return runner;
}
