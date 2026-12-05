import { createRng, type Rng } from './rng';

export type DatasetId = 'twoblobs' | 'unequal' | 'elongated' | 'uniform' | 'large';

export interface DatasetSpec {
  id: DatasetId;
  label: string;
  /** Default number of points and clusters for this data set. */
  n: number;
  k: number;
}

export const DATASETS: readonly DatasetSpec[] = [
  { id: 'twoblobs', label: 'Two blobs', n: 2000, k: 8 },
  { id: 'unequal', label: 'Unequal blobs', n: 2000, k: 6 },
  { id: 'elongated', label: 'Elongated clusters', n: 2000, k: 6 },
  { id: 'uniform', label: 'Uniform noise', n: 2000, k: 12 },
  { id: 'large', label: 'Large cloud', n: 30000, k: 40 },
];

export function datasetSpec(id: DatasetId): DatasetSpec {
  return DATASETS.find((spec) => spec.id === id) ?? DATASETS[0];
}

export interface Dataset {
  id: DatasetId;
  n: number;
  /** x0, y0, x1, y1, …, all inside the unit square or close to it. */
  points: Float64Array;
}

interface Component {
  x: number;
  y: number;
  /** Standard deviation along and across the component's own axis. */
  along: number;
  across: number;
  angle: number;
  weight: number;
}

const round = (x: number, y: number, sd: number, weight = 1): Component => ({
  x,
  y,
  along: sd,
  across: sd,
  angle: 0,
  weight,
});

function components(id: DatasetId, rng: Rng): Component[] {
  switch (id) {
    case 'twoblobs':
      return [round(0.27, 0.5, 0.07), round(0.73, 0.5, 0.07)];
    case 'unequal':
      // Each blob holds half as many points as the one before it.
      return [
        round(0.22, 0.26, 0.05, 32),
        round(0.76, 0.22, 0.045, 16),
        round(0.5, 0.56, 0.04, 8),
        round(0.16, 0.76, 0.035, 4),
        round(0.84, 0.62, 0.03, 2),
        round(0.6, 0.88, 0.025, 1),
      ];
    case 'elongated':
      return [
        { x: 0.3, y: 0.24, along: 0.15, across: 0.018, angle: 0.25, weight: 1 },
        { x: 0.72, y: 0.4, along: 0.15, across: 0.018, angle: 1.35, weight: 1 },
        { x: 0.3, y: 0.68, along: 0.15, across: 0.018, angle: -0.6, weight: 1 },
        { x: 0.68, y: 0.84, along: 0.13, across: 0.018, angle: 0.05, weight: 1 },
      ];
    case 'large': {
      const list: Component[] = [];
      for (let i = 0; i < 40; i++) {
        list.push({
          x: 0.06 + 0.88 * rng.next(),
          y: 0.06 + 0.88 * rng.next(),
          along: 0.012 + 0.03 * rng.next(),
          across: 0.012 + 0.03 * rng.next(),
          angle: Math.PI * rng.next(),
          weight: 0.3 + 1.7 * rng.next(),
        });
      }
      return list;
    }
    case 'uniform':
      return [];
  }
}

/**
 * The point cloud for a data set and size. It depends on nothing else: the seed on the page
 * only chooses starting centroids and batch order, so every seed clusters the same points.
 */
export function makeDataset(id: DatasetId, n: number): Dataset {
  const rng = createRng(20261110, DATASETS.findIndex((spec) => spec.id === id) + 1);
  const points = new Float64Array(2 * n);
  const parts = components(id, rng);
  if (parts.length === 0) {
    for (let i = 0; i < 2 * n; i++) points[i] = rng.next();
    return { id, n, points };
  }
  const total = parts.reduce((sum, part) => sum + part.weight, 0);
  let placed = 0;
  let cumulative = 0;
  parts.forEach((part, index) => {
    cumulative += part.weight;
    // Shares are exact up to rounding, so a small blob never ends up empty by chance.
    const upTo = index === parts.length - 1 ? n : Math.round((cumulative / total) * n);
    const cos = Math.cos(part.angle);
    const sin = Math.sin(part.angle);
    for (; placed < upTo; placed++) {
      const u = part.along * rng.normal();
      const v = part.across * rng.normal();
      points[2 * placed] = part.x + u * cos - v * sin;
      points[2 * placed + 1] = part.y + u * sin + v * cos;
    }
  });
  return { id, n, points };
}
