import { BUDGETS, DATASETS, datasetSpec, type DatasetId, type InitKind } from '../sim';

export interface AppState {
  dataset: DatasetId;
  n: number;
  k: number;
  /** Budget of mini-batch k-means and e-means, in passes over the data. */
  epochs: number;
  init: InitKind;
  /** Revive dead clusters in e-means; the reference leaves this off in 2D. */
  revival: boolean;
  seed: number;
  /** Index into PACES. */
  rate: number;
}

export const PACES: readonly number[] = [0.25, 0.5, 1, 2, 4];

/** Point counts on offer. The largest still plays smoothly on a laptop. */
export const SIZES: readonly number[] = [500, 1000, 2000, 5000, 10000, 20000, 30000, 50000];

export const LIMITS = {
  k: [2, 64],
  seed: [0, 999999],
} as const;

export const DEFAULT_STATE: AppState = {
  dataset: 'twoblobs',
  n: 2000,
  k: 8,
  epochs: 5,
  init: 'random',
  revival: false,
  // The arXiv number of the e-means paper, 2611.09501, gave the seed.
  seed: 9501,
  rate: 2,
};

export const cloneState = (state: AppState): AppState => ({ ...state });

const clamp = (value: number, [min, max]: readonly [number, number]) =>
  Math.min(max, Math.max(min, value));

const nearestOf = (options: readonly number[], value: number) =>
  options.reduce((best, option) =>
    Math.abs(option - value) < Math.abs(best - value) ? option : best,
  );

export function encodeState(state: AppState): string {
  const params = new URLSearchParams();
  params.set('data', state.dataset);
  params.set('n', String(state.n));
  params.set('k', String(state.k));
  params.set('epochs', String(state.epochs));
  params.set('init', state.init);
  params.set('revival', state.revival ? '1' : '0');
  params.set('seed', String(state.seed));
  params.set('rate', String(state.rate));
  return params.toString();
}

/** Reads a query string; anything missing, malformed or unknown falls back to the default. */
export function decodeState(query: string): AppState {
  const params = new URLSearchParams(query);
  const d = DEFAULT_STATE;
  const number = (key: string, fallback: number, range: readonly [number, number]) => {
    const raw = params.get(key);
    if (raw === null || raw.trim() === '') return fallback;
    const value = Number(raw);
    return Number.isFinite(value) ? clamp(value, range) : fallback;
  };
  const id = params.get('data');
  const dataset = DATASETS.some((spec) => spec.id === id) ? (id as DatasetId) : d.dataset;
  // A link that names only a data set gets that data set's own size and cluster count.
  const spec = datasetSpec(dataset);
  const k = Math.round(number('k', spec.k, LIMITS.k));
  const n = nearestOf(SIZES, number('n', spec.n, [SIZES[0], SIZES[SIZES.length - 1]]));
  return {
    dataset,
    n,
    k: Math.min(k, n),
    epochs: nearestOf(BUDGETS, number('epochs', d.epochs, [BUDGETS[0], 25])),
    init: params.get('init') === 'plusplus' ? 'plusplus' : 'random',
    revival: params.get('revival') === '1',
    seed: Math.round(number('seed', d.seed, LIMITS.seed)),
    rate: Math.round(number('rate', d.rate, [0, PACES.length - 1])),
  };
}

function useDataset(state: AppState, id: DatasetId): void {
  const spec = datasetSpec(id);
  state.dataset = id;
  state.n = spec.n;
  state.k = spec.k;
}

export const PRESETS: Record<string, (state: AppState) => void> = {
  twoblobs: (state) => useDataset(state, 'twoblobs'),
  unequal: (state) => useDataset(state, 'unequal'),
  elongated: (state) => useDataset(state, 'elongated'),
  uniform: (state) => useDataset(state, 'uniform'),
  large: (state) => useDataset(state, 'large'),
  plusplus: (state) => {
    useDataset(state, 'unequal');
    state.init = 'plusplus';
  },
  oneepoch: (state) => {
    useDataset(state, 'twoblobs');
    state.epochs = 1;
  },
  revival: (state) => {
    useDataset(state, 'unequal');
    state.k = 16;
    state.revival = true;
  },
};
