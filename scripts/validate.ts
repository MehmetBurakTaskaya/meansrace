/**
 * Checks this project's e-means against the reference implementation in Faiss and rewrites
 * the fixture the unit tests use.
 *
 *   python3 -m venv .venv && .venv/bin/pip install faiss-cpu==1.16.0 numpy
 *   EMEANS_PYTHON=.venv/bin/python npm run validate
 *
 * Two comparisons are made on the same points.
 *
 * Replay: the reference reports the starting points, shuffles and revival draws of a run;
 * fed the same numbers, this implementation has to land on the same centroids. The reference
 * computes in 32-bit floats and this one in 64-bit, so "the same" means to about six digits.
 *
 * Distribution: each side runs many seeds with its own random numbers, and the two sets of
 * final losses are compared with a two-sample Kolmogorov-Smirnov test.
 */
import { spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { quantile } from '../src/sim';
import {
  CASES,
  KS_LIMIT,
  REPLAY_TOLERANCE,
  SEEDS,
  casePoints,
  ksStatistic,
  ownLosses,
  replay,
  type ReferenceFile,
} from '../tests/reference';

const root = resolve(new URL('..', import.meta.url).pathname);
const work = resolve(tmpdir(), 'meansrace');
const python = process.env.EMEANS_PYTHON ?? 'python3';
mkdirSync(work, { recursive: true });

const seeds = Array.from({ length: SEEDS }, (_, i) => i);
const input = resolve(work, 'validate-input.json');
const output = resolve(work, 'validate-output.json');
writeFileSync(
  input,
  JSON.stringify({
    cases: CASES.map((item) => ({
      name: item.name,
      k: item.k,
      epochs: item.epochs,
      threshold: item.threshold,
      points: Array.from(casePoints(item)),
      seeds,
      replay: [0, 1, 2, 3, 4, 5],
    })),
  }),
);
const run = spawnSync(python, [resolve(root, 'scripts/faiss_reference.py'), input, output], {
  stdio: ['ignore', 'inherit', 'inherit'],
});
if (run.status !== 0) throw new Error(`The reference run failed. Is ${python} set up with faiss?`);
const reference = JSON.parse(readFileSync(output, 'utf8')) as ReferenceFile;
console.log(`Reference: faiss ${reference.faiss}, ${SEEDS} seeds per case\n`);

let failed = false;
console.log('Replay with the reference’s own random numbers (largest centroid difference)');
for (const item of CASES) {
  const theirs = reference.cases.find((entry) => entry.name === item.name)!;
  for (const record of theirs.replays) {
    const mine = replay(item, record);
    const ok =
      mine.difference < REPLAY_TOLERANCE &&
      mine.batchSize === record.batchSize &&
      mine.totalSteps === record.totalSteps &&
      Math.abs(mine.alpha0 - record.alpha0) < 1e-12 &&
      mine.splits === record.splits;
    failed ||= !ok;
    console.log(
      `  ${item.name.padEnd(22)} seed ${record.seed}  B ${String(mine.batchSize).padStart(3)}  α₀ ${mine.alpha0.toFixed(4)}  steps ${String(mine.totalSteps).padStart(4)}  revivals ${String(mine.splits).padStart(2)}/${String(record.splits).padEnd(2)}  max |Δ| ${mine.difference.toExponential(1)}  loss ${mine.loss.toExponential(5)} / ${record.loss.toExponential(5)}  ${ok ? 'ok' : 'MISMATCH'}`,
    );
  }
}

console.log(`\nFinal loss over ${SEEDS} seeds, own random numbers on each side`);
console.log(
  '  case                    median mine / Faiss       90th pct mine / Faiss     KS      limit',
);
for (const item of CASES) {
  const theirs = Float64Array.from(
    reference.cases.find((entry) => entry.name === item.name)!.losses,
  ).sort();
  const mine = Float64Array.from(ownLosses(item, seeds)).sort();
  const ks = ksStatistic(mine, theirs);
  failed ||= ks > KS_LIMIT;
  const e = (value: number) => value.toExponential(4);
  console.log(
    `  ${item.name.padEnd(22)}  ${e(quantile(mine, 0.5))} / ${e(quantile(theirs, 0.5))}   ${e(quantile(mine, 0.9))} / ${e(quantile(theirs, 0.9))}   ${ks.toFixed(3)}   ${KS_LIMIT.toFixed(3)}  ${ks > KS_LIMIT ? 'MISMATCH' : 'ok'}`,
  );
}

// Six significant digits are plenty for a rank test and keep the fixture small.
const trimmed: ReferenceFile = {
  faiss: reference.faiss,
  cases: reference.cases.map((entry) => ({
    ...entry,
    losses: entry.losses.map((value) => Number(value.toPrecision(6))),
    // One replay per case goes into the repository, the one with the most revivals where
    // there are any; the others were checked above.
    replays: CASES.find((item) => item.name === entry.name)!.stored
      ? [...entry.replays].sort((a, b) => b.splits - a.splits).slice(0, 1)
      : [],
  })),
};
const fixture = resolve(root, 'tests/fixtures/faiss-reference.json');
writeFileSync(fixture, JSON.stringify(trimmed) + '\n');
console.log(`\nWrote ${fixture}`);
if (failed) {
  console.error('The implementations do not agree.');
  process.exit(1);
}
