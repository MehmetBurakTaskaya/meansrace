export interface Rng {
  /** Uniform on [0, 1), 53 random bits. */
  next(): number;
  /** Uniform integer in 0 .. n - 1. */
  int(n: number): number;
  /** Standard normal. */
  normal(): number;
}

function scramble(x: number): number {
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
}

/**
 * sfc32, seeded from a (seed, stream) pair. The starting centroids, every epoch's shuffle
 * and the revival draws each get a stream of their own, so the shuffle of epoch 3 is the
 * same whether or not anything else was drawn before it, and the lanes can share it.
 */
export function createRng(seed: number, stream = 0): Rng {
  let a = scramble(seed >>> 0);
  let b = scramble((stream >>> 0) ^ 0x51ed270b);
  let c = scramble(a ^ Math.imul(b, 0x2c1b3c6d) ^ 0x297a2d39);
  let d = 1;
  const next32 = () => {
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    c = (c + t) | 0;
    return t >>> 0;
  };
  for (let i = 0; i < 12; i++) next32();
  const next = () => (next32() * 2097152 + (next32() >>> 11)) / 9007199254740992;
  let spare = NaN;
  return {
    next,
    int: (n) => Math.floor(next() * n),
    normal: () => {
      if (!Number.isNaN(spare)) {
        const value = spare;
        spare = NaN;
        return value;
      }
      // Box-Muller; 1 - u keeps the logarithm away from zero.
      const radius = Math.sqrt(-2 * Math.log(1 - next()));
      const angle = 2 * Math.PI * next();
      spare = radius * Math.sin(angle);
      return radius * Math.cos(angle);
    },
  };
}

/** A random order of 0 .. n - 1 (Fisher-Yates). */
export function permutation(n: number, rng: Rng): Int32Array {
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  for (let i = n - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    const t = order[i];
    order[i] = order[j];
    order[j] = t;
  }
  return order;
}
