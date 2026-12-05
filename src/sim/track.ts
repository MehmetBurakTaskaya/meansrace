import { loss, type Revival, type Runner } from './kmeans';

/**
 * A runner together with what the page shows of it: the loss on all points after each
 * update, where every centroid has been, and when the run first got to the goal.
 */
export interface Track {
  runner: Runner;
  points: Float64Array;
  n: number;
  /** Nearest centroid of every point, and the number of points per centroid, at the last look. */
  labels: Uint8Array;
  sizes: Int32Array;
  /** Work done (in passes over the data) and loss at every look, starting at zero work. */
  work: number[];
  loss: number[];
  /** Path of every centroid as x0, y0, x1, y1, … */
  trails: number[][];
  /** How often each cluster has been revived, and every revival with the work it happened at. */
  revived: Uint8Array;
  revivals: Array<Revival & { work: number }>;
  /** Loss to get down to, and the work at which the run first did. */
  goal: number;
  reachedAt: number;
  /** Position of that moment in `work` and `loss`, or -1. */
  reachedIndex: number;
  /** Updates made since the last look. */
  pending: number;
}

/** A centroid's path gets a new corner once it has moved this far (the data span about 1). */
const TRAIL_STEP = 0.003;

export function createTrack(runner: Runner, points: Float64Array, n: number, goal: number): Track {
  const track: Track = {
    runner,
    points,
    n,
    labels: new Uint8Array(n),
    sizes: new Int32Array(runner.k),
    work: [],
    loss: [],
    trails: Array.from({ length: runner.k }, () => []),
    revived: new Uint8Array(runner.k),
    revivals: [],
    goal,
    reachedAt: Infinity,
    reachedIndex: -1,
    pending: 0,
  };
  look(track);
  return track;
}

export const workOf = (track: Track) => track.runner.pointsSeen / track.n;

export function deadIn(track: Track): number {
  let dead = 0;
  for (let j = 0; j < track.sizes.length; j++) if (track.sizes[j] === 0) dead += 1;
  return dead;
}

/** Measures the loss on all points and records it. This is bookkeeping, not work. */
export function look(track: Track): void {
  const { runner, points, n, labels, sizes } = track;
  const value = loss(points, n, runner.centroids, runner.k, labels);
  sizes.fill(0);
  for (let i = 0; i < n; i++) sizes[labels[i]] += 1;
  const work = workOf(track);
  track.work.push(work);
  track.loss.push(value);
  if (value <= track.goal && track.reachedIndex < 0) {
    track.reachedAt = work;
    track.reachedIndex = track.work.length - 1;
  }
  for (let j = 0; j < runner.k; j++) {
    const trail = track.trails[j];
    const x = runner.centroids[2 * j];
    const y = runner.centroids[2 * j + 1];
    const last = trail.length - 2;
    if (last < 0 || Math.hypot(x - trail[last], y - trail[last + 1]) > TRAIL_STEP || runner.done) {
      trail.push(x, y);
    }
  }
  track.pending = 0;
}

/**
 * Makes every update that fits into `toWork` passes. The loss is measured after every
 * `lookEvery`-th update, and always after a revival and at the end of the run.
 */
export function advance(track: Track, toWork: number, lookEvery = 1): boolean {
  const { runner, n } = track;
  let moved = false;
  while (!runner.done && runner.pointsSeen + runner.nextCost <= toWork * n + 1e-9) {
    runner.step();
    moved = true;
    track.pending += 1;
    for (const revival of runner.lastRevivals) {
      track.revived[revival.cluster] += 1;
      track.revivals.push({ ...revival, work: workOf(track) });
      // The revived centroid jumps; its path starts again from where it lands.
      track.trails[revival.cluster].push(NaN, NaN);
    }
    if (track.pending >= lookEvery || runner.done || runner.lastRevivals.length > 0) look(track);
  }
  if (track.pending > 0) look(track);
  return moved;
}

/** Work at which the next update of this track will be complete; Infinity when it is over. */
export function nextEvent(track: Track): number {
  const { runner, n } = track;
  return runner.done ? Infinity : (runner.pointsSeen + runner.nextCost) / n;
}
