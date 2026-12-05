/**
 * Prints the figures quoted in the README.
 * Usage: npm run measure -- [seeds per case]
 */
import { readFileSync } from 'node:fs';
import {
  DATASETS,
  REACH_SLACK,
  WORSE_BY,
  createRace,
  createTrack,
  advance,
  finish,
  loss,
  makeDataset,
  quantile,
  recipeFor,
  studySeed,
  summarise,
  createLloyd,
  type DatasetId,
  type InitKind,
  type SeedStudy,
} from '../src/sim';
import {
  CASES,
  KS_LIMIT,
  SEEDS,
  ksStatistic,
  ownLosses,
  replay,
  type ReferenceFile,
} from '../tests/reference';

const wanted = Number(process.argv[2] ?? 300);
const EPOCHS = 5;

const title = (text: string) => console.log(`\n${text}\n${'-'.repeat(text.length)}`);
const pct = (share: number, digits = 0) => `${(share * 100).toFixed(digits)}%`.padStart(5);
const reach = (value: number) => (Number.isFinite(value) ? String(value) : '>25').padStart(4);

interface Setup {
  dataset: DatasetId;
  n: number;
  k: number;
  epochs?: number;
  init?: InitKind;
  revival?: boolean;
  seeds?: number;
  slack?: number;
}

function study(setup: Setup): SeedStudy[] {
  const data = makeDataset(setup.dataset, setup.n);
  const studies: SeedStudy[] = [];
  // Seeds 1, 2, 3, … as in the page's panel, so these are the numbers the page shows.
  for (let seed = 1; seed <= (setup.seeds ?? wanted); seed++) {
    studies.push(
      studySeed(
        {
          points: data.points,
          n: data.n,
          k: setup.k,
          epochs: setup.epochs ?? EPOCHS,
          init: setup.init ?? 'random',
          revival: setup.revival ?? false,
          seed,
        },
        setup.slack ?? REACH_SLACK,
      ),
    );
  }
  return studies;
}

function report(label: string, studies: SeedStudy[]): void {
  const { best, methods } = summarise(studies);
  console.log(`  ${label} (${studies.length} seeds)`);
  console.log(
    '    method       median epochs   reached   median loss   >10% above   lower / level / higher',
  );
  console.log(
    '                 to reach        by 25     above best    the best     than Lloyd, same start',
  );
  for (const name of ['lloyd', 'minibatch', 'emeans'] as const) {
    const m = methods[name];
    console.log(
      `    ${name.padEnd(12)} ${reach(m.medianReach)}            ${pct(m.reachedShare)}     ${pct(m.median / best - 1, 2).padStart(7)}       ${pct(m.worseShare)}        ${name === 'lloyd' ? '' : `${pct(m.versusLloyd.lower)} / ${pct(m.versusLloyd.level)} / ${pct(m.versusLloyd.higher)}`}`,
    );
  }
}

title('1. What the scaling laws give at browser sizes (budget 5 epochs)');
for (const spec of DATASETS) {
  const r = recipeFor(spec.n, spec.k, EPOCHS);
  console.log(
    `  ${spec.label.padEnd(20)} n ${String(spec.n).padStart(6)}  k ${String(spec.k).padStart(2)}   batch law ${r.rawBatch.toFixed(1).padStart(6)} -> B = ${String(r.batchSize).padStart(3)}   updates per epoch ${String(Math.ceil(spec.n / r.batchSize)).padStart(3)}   α₀ = ${r.alpha0.toFixed(3)}`,
  );
}

title("2. The page's default run: two blobs, 2,000 points, k = 8, seed 9501");
{
  const data = makeDataset('twoblobs', 2000);
  const config = {
    points: data.points,
    n: data.n,
    k: 8,
    epochs: EPOCHS,
    init: 'random' as const,
    seed: 9501,
    revival: false,
  };
  const race = createRace(config);
  const ahead = createLloyd(race.setup);
  finish(ahead);
  const yardstick = loss(data.points, data.n, ahead.centroids, 8);
  const goal = yardstick * (1 + REACH_SLACK);
  console.log(
    `  starting loss ${loss(data.points, data.n, race.setup.start, 8).toPrecision(4)}, Lloyd after 25 epochs ${yardstick.toPrecision(4)}`,
  );
  for (const runner of [race.lloyd, race.minibatch, race.emeans]) {
    const track = createTrack(runner, data.points, data.n, goal);
    advance(track, 25);
    const last = track.loss[track.loss.length - 1];
    console.log(
      `  ${runner.method.padEnd(10)} final loss ${last.toPrecision(4)} (${((last / yardstick - 1) * 100).toFixed(2)}% against Lloyd), first within 0.1% of Lloyd's final loss after ${Number.isFinite(track.reachedAt) ? track.reachedAt.toFixed(2) : 'never'} epochs`,
    );
  }
}

title(`3. Many starts per data set, budget ${EPOCHS} epochs, random starting points, revival off`);
console.log(
  `  "to reach": within ${REACH_SLACK * 100}% of Lloyd's 25-epoch loss from the same start; "the best": lowest loss of any run; threshold ${WORSE_BY * 100}%`,
);
for (const spec of DATASETS) {
  report(
    `${spec.label}, n = ${spec.n}, k = ${spec.k}`,
    study({
      dataset: spec.id,
      n: spec.n,
      k: spec.k,
      seeds: spec.id === 'large' ? Math.min(wanted, 40) : wanted,
    }),
  );
}

title('4. Does the answer depend on the 0.1% allowance? Two blobs again');
for (const slack of [0, 0.001, 0.01]) {
  report(`allowance ${slack * 100}%`, study({ dataset: 'twoblobs', n: 2000, k: 8, slack }));
}

title('5. Other choices on the unequal blobs');
report('k = 6, k-means++ start', study({ dataset: 'unequal', n: 2000, k: 6, init: 'plusplus' }));
report(
  'k = 16, revival off (reference default in 2D)',
  study({ dataset: 'unequal', n: 2000, k: 16 }),
);
report(
  'k = 16, revival on (τ = 0.1)',
  study({ dataset: 'unequal', n: 2000, k: 16, revival: true }),
);

title('6. Size of the cloud: two blobs, k = 8');
for (const n of [500, 2000, 10000]) {
  report(
    `n = ${n}`,
    study({ dataset: 'twoblobs', n, k: 8, seeds: Math.min(wanted, n > 5000 ? 100 : wanted) }),
  );
}

title('7. Agreement with the Faiss reference (from tests/fixtures/faiss-reference.json)');
{
  const reference = JSON.parse(
    readFileSync(new URL('../tests/fixtures/faiss-reference.json', import.meta.url), 'utf8'),
  ) as ReferenceFile;
  const seeds = Array.from({ length: SEEDS }, (_, i) => i);
  console.log(
    `  faiss ${reference.faiss}; ${SEEDS} seeds per side; KS limit ${KS_LIMIT.toFixed(3)}`,
  );
  console.log(
    '  case                     median loss mine / Faiss     KS distance   replay: largest centroid difference',
  );
  for (const item of CASES) {
    const theirs = reference.cases.find((entry) => entry.name === item.name)!;
    const faiss = Float64Array.from(theirs.losses).sort();
    const mine = Float64Array.from(ownLosses(item, seeds)).sort();
    const replayed = theirs.replays.map((record) => replay(item, record));
    console.log(
      `  ${item.name.padEnd(24)} ${quantile(mine, 0.5).toExponential(4)} / ${quantile(faiss, 0.5).toExponential(4)}    ${ksStatistic(mine, faiss).toFixed(3)}         ${replayed.length > 0 ? `${replayed[0].difference.toExponential(1)} (${replayed[0].splits} revivals)` : 'checked by npm run validate only'}`,
    );
  }
}
