import { describe, expect, it } from 'vitest';
import {
  BUDGETS,
  LLOYD_EPOCHS,
  REACH_SLACK,
  advance,
  createEmeans,
  createLloyd,
  createMiniBatch,
  createRace,
  createRng,
  createTrack,
  deadClusters,
  finish,
  initPlusPlus,
  initRandom,
  loss,
  makeDataset,
  nextEvent,
  passOrders,
  permutation,
  studySeed,
  summarise,
  type RaceConfig,
  type RunSetup,
} from '../src/sim';

const config = (overrides: Partial<RaceConfig> = {}): RaceConfig => {
  const data = makeDataset('twoblobs', 1000);
  return {
    points: data.points,
    n: data.n,
    k: 8,
    epochs: 5,
    init: 'random',
    seed: 7,
    revival: false,
    ...overrides,
  };
};

describe('random numbers and data', () => {
  it('gives the same stream for the same seed and different ones otherwise', () => {
    const a = createRng(5, 1);
    const b = createRng(5, 1);
    const c = createRng(5, 2);
    const first = [a.next(), a.next(), a.next()];
    expect([b.next(), b.next(), b.next()]).toEqual(first);
    expect([c.next(), c.next(), c.next()]).not.toEqual(first);
  });

  it('shuffles every index exactly once', () => {
    const order = permutation(500, createRng(1));
    expect([...order].sort((x, y) => x - y)).toEqual(Array.from({ length: 500 }, (_, i) => i));
  });

  it('builds the same cloud every time, whatever the seed of the run', () => {
    expect(makeDataset('large', 3000).points).toEqual(makeDataset('large', 3000).points);
  });

  it('has the spread it was built with', () => {
    // One centroid sits at the mean, so the loss is the total variance: 2 × 1/12 for a
    // uniform square, and for a round blob twice its variance per axis.
    const uniform = makeDataset('uniform', 40000);
    const one = createLloyd(
      {
        points: uniform.points,
        n: uniform.n,
        k: 1,
        start: new Float64Array(2),
        epochs: 1,
        order: passOrders(1, uniform.n),
      },
      1,
    );
    finish(one);
    expect(loss(uniform.points, uniform.n, one.centroids, 1)).toBeCloseTo(1 / 6, 2);

    const blobs = makeDataset('twoblobs', 40000);
    const two = createLloyd({
      points: blobs.points,
      n: blobs.n,
      k: 2,
      start: Float64Array.from([0.2, 0.5, 0.8, 0.5]),
      epochs: 1,
      order: passOrders(1, blobs.n),
    });
    finish(two);
    const value = loss(blobs.points, blobs.n, two.centroids, 2);
    expect(value / (2 * 0.07 ** 2)).toBeGreaterThan(0.97);
    expect(value / (2 * 0.07 ** 2)).toBeLessThan(1.03);
  });
});

describe('starting centroids', () => {
  it('picks distinct data points at random', () => {
    const c = config();
    const start = initRandom(c.points, c.n, c.k, createRng(3, 1));
    const seen = new Set<string>();
    for (let j = 0; j < c.k; j++) {
      const key = `${start[2 * j]},${start[2 * j + 1]}`;
      seen.add(key);
      let found = false;
      for (let i = 0; i < c.n && !found; i++) {
        found = c.points[2 * i] === start[2 * j] && c.points[2 * i + 1] === start[2 * j + 1];
      }
      expect(found).toBe(true);
    }
    expect(seen.size).toBe(c.k);
  });

  it('k-means++ starts from a lower loss than random points on average', () => {
    const data = makeDataset('unequal', 2000);
    let random = 0;
    let plus = 0;
    for (let seed = 0; seed < 200; seed++) {
      random += loss(data.points, data.n, initRandom(data.points, data.n, 6, createRng(seed)), 6);
      plus += loss(data.points, data.n, initPlusPlus(data.points, data.n, 6, createRng(seed)), 6);
    }
    expect(plus).toBeLessThan(0.6 * random);
  });
});

describe("Lloyd's algorithm", () => {
  it('never increases the loss and stops moving at a fixed point', () => {
    const c = config();
    const { lloyd } = createRace(c);
    let previous = loss(c.points, c.n, lloyd.centroids, c.k);
    while (!lloyd.done) {
      lloyd.step();
      const now = loss(c.points, c.n, lloyd.centroids, c.k);
      expect(now).toBeLessThanOrEqual(previous + 1e-15);
      previous = now;
    }
    expect(lloyd.updates).toBe(LLOYD_EPOCHS);
    expect(lloyd.pointsSeen).toBe(LLOYD_EPOCHS * c.n);
  });

  it('puts a single centroid on the mean of the data in one pass', () => {
    const c = config({ k: 1 });
    const { lloyd } = createRace(c);
    lloyd.step();
    let x = 0;
    let y = 0;
    for (let i = 0; i < c.n; i++) {
      x += c.points[2 * i] / c.n;
      y += c.points[2 * i + 1] / c.n;
    }
    expect(lloyd.centroids[0]).toBeCloseTo(x, 12);
    expect(lloyd.centroids[1]).toBeCloseTo(y, 12);
  });
});

describe('mini-batch k-means', () => {
  it('keeps every centroid at the plain average of the points it was given', () => {
    const c = config();
    const race = createRace(c);
    const setup = race.setup;
    const runner = createMiniBatch(setup, 16);
    // The same walk, done by hand.
    const centroids = Float64Array.from(setup.start);
    const sums = new Float64Array(2 * c.k);
    const counts = new Float64Array(c.k);
    for (let epoch = 0; epoch < 2; epoch++) {
      const order = setup.order(epoch);
      for (let from = 0; from < c.n; from += 16) {
        const batch = order.subarray(from, Math.min(from + 16, c.n));
        const labels = new Uint8Array(c.n);
        const frozen = Float64Array.from(centroids);
        for (const i of batch) {
          let best = 0;
          let bestD = Infinity;
          for (let j = 0; j < c.k; j++) {
            const d =
              (c.points[2 * i] - frozen[2 * j]) ** 2 +
              (c.points[2 * i + 1] - frozen[2 * j + 1]) ** 2;
            if (d < bestD) {
              bestD = d;
              best = j;
            }
          }
          labels[i] = best;
        }
        for (const i of batch) {
          const j = labels[i];
          sums[2 * j] += c.points[2 * i];
          sums[2 * j + 1] += c.points[2 * i + 1];
          counts[j] += 1;
          centroids[2 * j] = sums[2 * j] / counts[j];
          centroids[2 * j + 1] = sums[2 * j + 1] / counts[j];
        }
        runner.step();
      }
    }
    for (let j = 0; j < 2 * c.k; j++) expect(runner.centroids[j]).toBeCloseTo(centroids[j], 10);
    expect(runner.pointsSeen).toBe(2 * c.n);
  });
});

describe('e-means', () => {
  it('is one Lloyd pass when the batch is the whole data set and the step is one', () => {
    const c = config();
    const race = createRace(c);
    const whole = createEmeans(
      { ...race.setup, epochs: 1 },
      { threshold: 0, uniform: () => 0.5, batchSize: c.n, alpha0: 1 },
    );
    whole.step();
    race.lloyd.step();
    for (let j = 0; j < 2 * c.k; j++) {
      expect(whole.centroids[j]).toBeCloseTo(race.lloyd.centroids[j], 12);
    }
  });

  it('follows the running count and running sum written out directly', () => {
    const c = config({ epochs: 2 });
    const { emeans, setup } = createRace(c);
    const { batchSize, alpha0, totalSteps } = emeans.recipe;
    const count = new Float64Array(c.k).fill(2 ** -16);
    const sum = new Float64Array(2 * c.k);
    for (let j = 0; j < 2 * c.k; j++) sum[j] = setup.start[j] * 2 ** -16;
    let step = 0;
    for (let epoch = 0; epoch < 2; epoch++) {
      const order = setup.order(epoch);
      for (let from = 0; from < c.n; from += batchSize) {
        const centroids = sum.map((value, j) => value / count[j >> 1]);
        const batchCount = new Float64Array(c.k);
        const batchSum = new Float64Array(2 * c.k);
        for (const i of order.subarray(from, Math.min(from + batchSize, c.n))) {
          let best = 0;
          let bestD = Infinity;
          for (let j = 0; j < c.k; j++) {
            const d =
              (c.points[2 * i] - centroids[2 * j]) ** 2 +
              (c.points[2 * i + 1] - centroids[2 * j + 1]) ** 2;
            if (d < bestD) {
              bestD = d;
              best = j;
            }
          }
          batchCount[best] += 1;
          batchSum[2 * best] += c.points[2 * i];
          batchSum[2 * best + 1] += c.points[2 * i + 1];
        }
        const alpha = alpha0 * (0.1 + 0.9 * 0.5 * (1 + Math.cos((Math.PI * step) / totalSteps)));
        for (let j = 0; j < c.k; j++) {
          count[j] = (1 - alpha) * count[j] + alpha * batchCount[j];
          sum[2 * j] = (1 - alpha) * sum[2 * j] + alpha * batchSum[2 * j];
          sum[2 * j + 1] = (1 - alpha) * sum[2 * j + 1] + alpha * batchSum[2 * j + 1];
        }
        emeans.step();
        step += 1;
        expect(emeans.alpha).toBeCloseTo(alpha, 14);
      }
    }
    expect(emeans.closing).toBe(true);
    for (let j = 0; j < c.k; j++) {
      expect(emeans.usage[j]).toBeCloseTo(count[j], 10);
      expect(emeans.centroids[2 * j]).toBeCloseTo(sum[2 * j] / count[j], 9);
      expect(emeans.centroids[2 * j + 1]).toBeCloseTo(sum[2 * j + 1] / count[j], 9);
    }
  });

  it('ends on the plain means of the last pass without looking at any more points', () => {
    const c = config({ k: 1, epochs: 2 });
    const { emeans } = createRace(c);
    while (!emeans.closing) emeans.step();
    const seen = emeans.pointsSeen;
    emeans.step();
    expect(emeans.done).toBe(true);
    expect(emeans.pointsSeen).toBe(seen);
    expect(seen).toBe(2 * c.n);
    // With one cluster the last pass gives it every point, so the result is the exact mean.
    const one = createLloyd({ ...createRace(c).setup }, 1);
    one.step();
    expect(emeans.centroids[0]).toBeCloseTo(one.centroids[0], 12);
    expect(emeans.centroids[1]).toBeCloseTo(one.centroids[1], 12);
  });

  it('revives a cluster that starts far from every point, but only when asked to', () => {
    const c = config({ k: 4 });
    const start = Float64Array.from([0.27, 0.5, 0.73, 0.5, 0.28, 0.52, 40, 40]);
    const setup: RunSetup = {
      points: c.points,
      n: c.n,
      k: 4,
      start,
      epochs: 3,
      order: passOrders(1, c.n),
    };
    const off = createEmeans(setup, { threshold: 0, uniform: createRng(1).next });
    finish(off);
    expect(off.revivals).toBe(0);
    expect(deadClusters(c.points, c.n, off.centroids, 4)).toBe(1);

    const on = createEmeans(setup, { threshold: 0.1, uniform: createRng(1).next });
    finish(on);
    expect(on.revivals).toBeGreaterThan(0);
    expect(deadClusters(c.points, c.n, on.centroids, 4)).toBe(0);
    expect(loss(c.points, c.n, on.centroids, 4)).toBeLessThan(
      loss(c.points, c.n, off.centroids, 4),
    );
  });
});

describe('the race', () => {
  it('starts all three lanes from the same centroids and replays exactly', () => {
    const a = createRace(config());
    const b = createRace(config());
    expect(a.lloyd.centroids).toEqual(a.emeans.centroids);
    expect(a.minibatch.centroids).toEqual(a.emeans.centroids);
    finish(a.emeans);
    finish(b.emeans);
    expect(a.emeans.centroids).toEqual(b.emeans.centroids);
    const other = createRace(config({ seed: 8 }));
    finish(other.emeans);
    expect(other.emeans.centroids).not.toEqual(a.emeans.centroids);
  });

  it('charges the mini-batch lanes exactly their budget of passes', () => {
    for (const epochs of [1, 2.5, 5]) {
      const c = config({ epochs });
      const race = createRace(c);
      finish(race.emeans);
      finish(race.minibatch);
      expect(race.emeans.pointsSeen).toBe(epochs * c.n);
      expect(race.minibatch.pointsSeen).toBe(epochs * c.n);
      expect(race.emeans.updates).toBe(race.emeans.recipe.totalSteps);
    }
  });

  it('reports per seed what the lanes show', () => {
    const c = config();
    const study = studySeed(c);
    const race = createRace(c);
    finish(race.lloyd);
    finish(race.emeans);
    finish(race.minibatch);
    expect(study.lloyd).toBe(loss(c.points, c.n, race.lloyd.centroids, c.k));
    expect(study.emeans).toBe(loss(c.points, c.n, race.emeans.centroids, c.k));
    expect(study.minibatch).toBe(loss(c.points, c.n, race.minibatch.centroids, c.k));
    expect(study.lloydReach).toBeGreaterThanOrEqual(1);
    expect(study.lloydReach).toBeLessThanOrEqual(LLOYD_EPOCHS);
    expect([...BUDGETS, Infinity]).toContain(study.emeansReach);
  });

  it('summarises medians, shares and the best loss over seeds', () => {
    const studies = Array.from({ length: 40 }, (_, seed) => studySeed(config({ seed })));
    const { best, methods } = summarise(studies);
    for (const name of ['lloyd', 'minibatch', 'emeans'] as const) {
      expect(methods[name].best).toBeGreaterThanOrEqual(best);
      expect(methods[name].median).toBeGreaterThanOrEqual(methods[name].best);
      expect(methods[name].worseShare).toBeGreaterThanOrEqual(0);
      expect(methods[name].worseShare).toBeLessThanOrEqual(1);
    }
    // Lloyd always reaches its own 25-pass loss by pass 25.
    expect(methods.lloyd.reachedShare).toBe(1);
  });
});

describe('the shared clock', () => {
  it('lets a lane make only the updates that fit into the work so far', () => {
    const c = config();
    const race = createRace(c);
    const lloyd = createTrack(race.lloyd, c.points, c.n, 0);
    const emeans = createTrack(race.emeans, c.points, c.n, 0);
    advance(lloyd, 0.99);
    advance(emeans, 0.99);
    expect(race.lloyd.updates).toBe(0);
    expect(race.emeans.pointsSeen).toBeLessThanOrEqual(0.99 * c.n);
    expect(race.emeans.pointsSeen).toBeGreaterThan(0.99 * c.n - race.emeans.recipe.batchSize);
    expect(nextEvent(lloyd)).toBe(1);
    advance(lloyd, 1);
    expect(race.lloyd.updates).toBe(1);
    // The closing step costs nothing, so it happens as soon as the budget is used up.
    advance(emeans, c.epochs);
    expect(race.emeans.done).toBe(true);
    expect(nextEvent(emeans)).toBe(Infinity);
    expect(emeans.work[emeans.work.length - 1]).toBe(c.epochs);
    expect(emeans.work[emeans.work.length - 2]).toBe(c.epochs);
  });

  it('records when a lane first gets to the goal, and Lloyd always gets to its own', () => {
    const c = config();
    const ahead = createRace(c).lloyd;
    finish(ahead);
    const goal = loss(c.points, c.n, ahead.centroids, c.k) * (1 + REACH_SLACK);
    const track = createTrack(createRace(c).lloyd, c.points, c.n, goal);
    advance(track, LLOYD_EPOCHS);
    expect(track.loss.length).toBe(LLOYD_EPOCHS + 1);
    expect(track.reachedAt).toBeLessThanOrEqual(LLOYD_EPOCHS);
    expect(track.loss[track.reachedIndex]).toBeLessThanOrEqual(goal);
    expect(track.loss[track.reachedIndex - 1]).toBeGreaterThan(goal);
    expect(track.work[track.reachedIndex]).toBe(track.reachedAt);
  });
});
