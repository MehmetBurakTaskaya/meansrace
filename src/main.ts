import './styles.css';
import {
  BUDGETS,
  DATASETS,
  LLOYD_EPOCHS,
  REACH_SLACK,
  WORSE_BY,
  advance,
  createLloyd,
  createRace,
  createTrack,
  datasetSpec,
  finish,
  loss,
  makeDataset,
  nextEvent,
  type Dataset,
  type DatasetId,
  type EmeansRunner,
  type Track,
} from './sim';
import { ChartView } from './ui/chartview';
import { epochs, fixed, int, list, percent, versus } from './ui/format';
import { LaneView, boundsOf, type Bounds } from './ui/laneview';
import {
  DEFAULT_STATE,
  LIMITS,
  PACES,
  PRESETS,
  SIZES,
  cloneState,
  decodeState,
  encodeState,
  type AppState,
} from './ui/state';
import { StudyView } from './ui/studyview';
import { initTheme, readPalette } from './ui/theme';
import type { StudyReply, StudyRequest } from './worker/study.worker';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const NAMES = ['Lloyd’s k-means', 'Mini-batch k-means', 'e-means'] as const;
const SHORT = ['Lloyd', 'mini-batch', 'e-means'] as const;
const DATA_NOTES: Record<DatasetId, string> = {
  twoblobs:
    'Two round blobs of equal size. My own stand-in for the two-blob toy problem; not taken from the paper.',
  unequal: 'Six round blobs, each with half as many points as the one before.',
  elongated: 'Four long, thin clusters at different angles.',
  uniform: 'Points spread evenly over a square: no clusters to find at all.',
  large: 'Forty overlapping blobs of different size and shape.',
};

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

let state: AppState = decodeState(window.location.search);
let palette = readPalette();

let data: Dataset = makeDataset(state.dataset, state.n);
let bounds: Bounds = boundsOf(data.points, data.n);
let tracks: Track[] = [];
let emeans: EmeansRunner;
/** Lloyd's loss after 25 epochs from this start: what the other lanes are measured against. */
let yardstick = 1;
let startLoss = 1;
/** The shared clock, in epochs of work. Every lane has made the updates that fit into it. */
let clock = 0;
let playing = false;
/** Running to the end as fast as the machine allows: after "Skip to the end", or with reduced motion. */
let finishing = false;
let lanesDirty = true;
let textDirty = true;
let chartDirty = true;
let lastFrame = 0;
let lastText = 0;

const playButton = $<HTMLButtonElement>('play');
const seedInput = $<HTMLInputElement>('seed');
const rateOutput = $('rate');
const clockLine = $('clock');
const datasetSelect = $<HTMLSelectElement>('dataset');
const pointsSelect = $<HTMLSelectElement>('points');
const clustersInput = $<HTMLInputElement>('clusters');
const epochsSelect = $<HTMLSelectElement>('epochs');
const initSelect = $<HTMLSelectElement>('init');
const revivalBox = $<HTMLInputElement>('revival');

datasetSelect.innerHTML = DATASETS.map(
  (spec) => `<option value="${spec.id}">${spec.label}</option>`,
).join('');
pointsSelect.innerHTML = SIZES.map((n) => `<option value="${n}">${int(n)}</option>`).join('');
epochsSelect.innerHTML = BUDGETS.map((t) => `<option value="${t}">${t}</option>`).join('');

const laneViews = NAMES.map((name, i) => new LaneView(i, name));
$('lanes').append(...laneViews.map((view) => view.root));
const chartView = new ChartView($<HTMLCanvasElement>('chart-canvas'));
const studyView = new StudyView($<HTMLCanvasElement>('study-canvas'), $('study-grid'), NAMES);

// The simulation

const allDone = () => tracks.every((track) => track.runner.done);
const lastEpoch = () => Math.max(LLOYD_EPOCHS, state.epochs);

/** With many points the loss is not measured after every single update. */
const lookEvery = () => Math.max(1, Math.ceil((data.n * state.k) / 150_000));

function reset(): void {
  if (data.id !== state.dataset || data.n !== state.n) {
    data = makeDataset(state.dataset, state.n);
    bounds = boundsOf(data.points, data.n);
  }
  const config = {
    points: data.points,
    n: data.n,
    k: state.k,
    epochs: state.epochs,
    init: state.init,
    seed: state.seed,
    revival: state.revival,
  };
  const race = createRace(config);
  // Lloyd is cheap enough to run ahead once, so that the line to get under is on the chart
  // from the first frame and every lane can be told when it has got there.
  const ahead = createLloyd(race.setup);
  finish(ahead);
  yardstick = loss(data.points, data.n, ahead.centroids, state.k);
  startLoss = loss(data.points, data.n, race.setup.start, state.k);
  const goal = yardstick * (1 + REACH_SLACK);
  emeans = race.emeans;
  tracks = [race.lloyd, race.minibatch, race.emeans].map((runner) =>
    createTrack(runner, data.points, data.n, goal),
  );
  clock = 0;
  // With reduced motion nothing moves in front of the visitor: the lanes are computed
  // straight to the end and the page shows the result.
  finishing = reducedMotion.matches;
  playing = true;
  lanesDirty = true;
  textDirty = true;
  chartDirty = true;
}

/** Moves the clock and lets every lane catch up with it. */
function runTo(target: number, every = lookEvery()): void {
  clock = Math.min(target, lastEpoch());
  let moved = false;
  for (const track of tracks) moved = advance(track, clock, every) || moved;
  if (moved) {
    lanesDirty = true;
    chartDirty = true;
  }
  textDirty = true;
}

/** The moment the next update of any lane is complete. */
const nextMoment = () => Math.min(...tracks.map(nextEvent));

function runToEnd(budgetMs: number): void {
  const started = performance.now();
  // Coarser looks while skipping: forty per epoch are plenty for the chart.
  const every = Math.max(lookEvery(), Math.ceil(data.n / emeans.recipe.batchSize / 40));
  while (!allDone() && performance.now() - started < budgetMs) {
    runTo(Math.max(nextMoment(), clock + 0.05), every);
  }
}

// Page furniture

function laneTexts(): Array<{ name: string; unit: string; note: string; yardstick: number }> {
  const [lloyd, mini, em] = tracks;
  const { batchSize, alpha0, totalSteps } = emeans.recipe;
  const perEpoch = Math.ceil(data.n / batchSize);
  const batch = `${int(batchSize)} ${batchSize === 1 ? 'point' : 'points'}`;
  const reached = (track: Track) =>
    Number.isFinite(track.reachedAt)
      ? `Got to Lloyd’s final loss after ${epochs(track.reachedAt)} ${track.reachedAt === 1 ? 'epoch' : 'epochs'}.`
      : track.runner.done
        ? 'Did not get to Lloyd’s final loss.'
        : '';
  return [
    {
      name: NAMES[0],
      unit: `one update per epoch, from all ${int(data.n)} points`,
      note: `Every update gives each point to its nearest centroid and moves each centroid to the average of its points. ${
        Number.isFinite(lloyd.reachedAt)
          ? `Within 0.1% of its own final loss after ${epochs(lloyd.reachedAt)} ${lloyd.reachedAt === 1 ? 'epoch' : 'epochs'}.`
          : ''
      }`,
      yardstick,
    },
    {
      name: NAMES[1],
      unit: `one update per batch of ${batch}, ${int(perEpoch)} per epoch`,
      note: `Each centroid moves towards a new point by one over the number of points it has been given so far, so its moves keep shrinking. ${reached(mini)}`,
      yardstick,
    },
    {
      name: NAMES[2],
      unit: `one update per batch of ${batch}, ${int(perEpoch)} per epoch`,
      note: em.runner.done
        ? `Closing step done: every centroid now sits on the average of the points it was given in the last epoch. ${reached(em)}`
        : `Step size α is ${fixed(emeans.alpha, 3)} now; it runs from ${fixed(alpha0, 3)} down to ${fixed(alpha0 / 10, 3)} over ${int(totalSteps)} updates. ${reached(em)}`,
      yardstick,
    },
  ];
}

const above = (track: Track) => versus(track.loss[track.loss.length - 1], yardstick);
/** The same without its sign, for sentences that say “above” or “below” in words. */
const gap = (track: Track) => above(track).replace(/^[+−]/, '');

function updateVerdict(): void {
  const [lloyd, mini, em] = tracks;
  const budget = `${epochs(state.epochs)} ${state.epochs === 1 ? 'epoch' : 'epochs'}`;
  let line: string;
  if (!allDone()) {
    const parts = tracks.map((track, i) => `${SHORT[i]} is at ${above(track)}`);
    line =
      clock === 0
        ? `All three start from the same centroids, ${versus(startLoss, yardstick)} above the loss Lloyd’s k-means will end on.`
        : `After ${epochs(Number(clock.toFixed(2)))} epochs of work ${list(parts)} against Lloyd’s final loss.`;
  } else {
    const eLoss = em.loss[em.loss.length - 1];
    const lloydTook = `Lloyd’s k-means needed ${epochs(lloyd.reachedAt)} to settle there`;
    if (eLoss < yardstick * (1 - REACH_SLACK)) {
      line = `e-means used its ${budget} and ended ${gap(em)} below where Lloyd’s k-means was after 25: a better arrangement, not just a faster one.`;
    } else if (Number.isFinite(em.reachedAt)) {
      line =
        em.reachedAt < state.epochs
          ? `e-means got to Lloyd’s final loss after ${epochs(em.reachedAt)} epochs; ${lloydTook}.`
          : `e-means got to Lloyd’s final loss with its closing step, at the end of its ${budget}; ${lloydTook}.`;
    } else {
      line = `e-means used its ${budget} and ended ${gap(em)} above Lloyd’s final loss: on this run it did not get there.`;
    }
    line += Number.isFinite(mini.reachedAt)
      ? ` Mini-batch k-means got there after ${epochs(mini.reachedAt)}.`
      : ` Mini-batch k-means ended ${gap(mini)} ${mini.loss[mini.loss.length - 1] >= yardstick ? 'above' : 'below'} it.`;
  }
  $('verdict-line').textContent = line;
  $('verdict-detail').textContent =
    `“Got to” means within ${percent(REACH_SLACK, 1)} of the loss Lloyd’s k-means has after 25 epochs from these starting centroids, the dashed line in the chart. While e-means is running, its centroids jitter with every batch; the closing step takes that jitter out, which is why its line often drops at the very end. To see how small a budget is enough, lower the epochs in the settings; the panel below does that for many seeds at once.`;
}

function updateText(): void {
  textDirty = false;
  const done = allDone();
  clockLine.innerHTML =
    (done
      ? `<b>All lanes finished</b> after ${epochs(lastEpoch())} epochs`
      : `Epoch <b>${fixed(clock, 2)}</b> of ${epochs(lastEpoch())}`) +
    ` · seed ${state.seed} · ${int(data.n)} points, ${state.k} clusters`;
  playButton.textContent = done ? 'Replay' : playing ? 'Pause' : 'Play';
  rateOutput.textContent = `${PACES[state.rate]}× speed`;
  $<HTMLButtonElement>('slower').disabled = state.rate === 0;
  $<HTMLButtonElement>('faster').disabled = state.rate === PACES.length - 1;
  for (const id of ['step-update', 'step-epoch', 'finish']) {
    $<HTMLButtonElement>(id).disabled = done;
  }
  if (document.activeElement !== seedInput) seedInput.value = String(state.seed);
  const texts = laneTexts();
  laneViews.forEach((view, i) => view.updateText(tracks[i], texts[i]));
  updateVerdict();
}

function updateSettings(): void {
  datasetSelect.value = state.dataset;
  pointsSelect.value = String(state.n);
  if (document.activeElement !== clustersInput) clustersInput.value = String(state.k);
  epochsSelect.value = String(state.epochs);
  initSelect.value = state.init;
  revivalBox.checked = state.revival;
  $('dataset-note').textContent = DATA_NOTES[state.dataset];
  const { batchSize, alpha0, rawBatch, totalSteps } = emeans.recipe;
  const perEpoch = Math.ceil(data.n / batchSize);
  $('recipe').innerHTML =
    `For these settings the scaling laws give e-means batches of <b>${int(batchSize)} ${batchSize === 1 ? 'point' : 'points'}</b> and a starting step of <b>${fixed(alpha0, 3)}</b>.`;
  $('recipe-prose').textContent =
    `For the settings chosen now (n = ${int(data.n)}, k = ${state.k}, T = ${epochs(state.epochs)}) the first formula gives ${fixed(rawBatch, 1)}, so B = ${int(batchSize)} ${batchSize === 1 ? 'point' : 'points'} per batch and ${int(perEpoch)} updates per epoch, and the second gives α₀ = ${fixed(alpha0, 3)}, which shrinks to ${fixed(alpha0 / 10, 3)} over the run’s ${int(totalSteps)} updates.`;
  $('chart-canvas').setAttribute(
    'aria-label',
    'Loss of the three lanes against epochs of work, relative to the loss of Lloyd’s k-means after 25 epochs.',
  );
}

function changed(model: boolean): void {
  if (model) {
    reset();
    updateSettings();
    restartStudy();
  }
  lanesDirty = true;
  textDirty = true;
  scheduleUrl();
}

let urlTimer = 0;
function scheduleUrl(): void {
  window.clearTimeout(urlTimer);
  urlTimer = window.setTimeout(() => {
    const query = encodeState(state);
    const fresh = query === encodeState(DEFAULT_STATE);
    history.replaceState(null, '', fresh ? window.location.pathname : `?${query}`);
  }, 200);
}

// The many-seeds panel

let studyWorker: Worker | null = null;
let studyId = 0;
let studySeen = false;
let studyRunning = false;
let studySeeds = 0;
let studyTimer = 0;
const studyStatus = $('study-status');

/** Three hundred seeds where that takes a few seconds, fewer for the big clouds. */
function seedsFor(n: number, k: number): number {
  return Math.round(Math.min(300, Math.max(40, (300 * 60_000) / (n * k))) / 10) * 10;
}

function studyGo(): void {
  studyId += 1;
  studyView.reset();
  studySeeds = seedsFor(state.n, state.k);
  studyRunning = true;
  studyWorker ??= new Worker(new URL('./worker/study.worker.ts', import.meta.url), {
    type: 'module',
  });
  studyWorker.onmessage = (event: MessageEvent<StudyReply>) => {
    const reply = event.data;
    if (reply.id !== studyId) return;
    studyView.add(reply.studies);
    if (reply.done) studyRunning = false;
    syncStudy();
  };
  const request: StudyRequest = {
    type: 'run',
    id: studyId,
    dataset: state.dataset,
    n: state.n,
    k: state.k,
    epochs: state.epochs,
    init: state.init,
    revival: state.revival,
    seeds: studySeeds,
  };
  studyWorker.postMessage(request);
  syncStudy();
}

/** A change of settings restarts the panel, but not on every keystroke. */
function restartStudy(): void {
  if (!studySeen) return;
  window.clearTimeout(studyTimer);
  studyTimer = window.setTimeout(studyGo, 400);
}

function syncStudy(): void {
  const count = studyView.count;
  const budget = `${epochs(state.epochs)} ${state.epochs === 1 ? 'epoch' : 'epochs'}`;
  studyStatus.textContent = studyRunning
    ? `Seed ${int(count)} of ${int(studySeeds)}…`
    : count > 0
      ? `${int(count)} seeds (1 to ${int(count)}) on ${datasetSpec(state.dataset).label.toLowerCase()}, ${int(state.n)} points, ${state.k} clusters; budget ${budget}.`
      : '';
  $('study-canvas').setAttribute(
    'aria-label',
    `Final loss of ${int(count)} runs per method, one row of dots per method on a shared axis.`,
  );
  const summary = $('study-summary');
  if (count < 10) {
    summary.textContent = '';
    return;
  }
  const { methods } = studyView.summary();
  const e = methods.emeans;
  const l = methods.lloyd;
  const m = methods.minibatch;
  const reach = (value: number) =>
    Number.isFinite(value)
      ? `${epochs(value)} ${value === 1 ? 'epoch' : 'epochs'}`
      : 'more than 25 epochs';
  let speed: string;
  if (e.medianReach < l.medianReach) {
    speed = `Yes, on this data set it shows: over ${int(count)} starts e-means needed a median budget of ${reach(e.medianReach)} to reach the loss Lloyd’s k-means has after 25, where Lloyd’s own median was ${reach(l.medianReach)}`;
  } else if (e.medianReach === l.medianReach) {
    speed = `On this data set there is no speed-up to see: over ${int(count)} starts e-means and Lloyd’s k-means both needed a median of ${reach(e.medianReach)} to reach Lloyd’s 25-epoch loss`;
  } else {
    speed = `On this data set it is the other way round: over ${int(count)} starts e-means needed a median budget of ${reach(e.medianReach)} to reach the loss Lloyd’s k-means has after 25, and Lloyd’s own median was ${reach(l.medianReach)}`;
  }
  speed += `; mini-batch k-means needed ${reach(m.medianReach)}.`;
  const worse =
    Math.abs(e.worseShare - l.worseShare) < 0.02
      ? `It does not escape bad starts, though: e-means ended more than ${percent(WORSE_BY)} above the best loss in ${percent(e.worseShare)} of runs, Lloyd in ${percent(l.worseShare)}.`
      : e.worseShare < l.worseShare
        ? `It also ended in a clearly worse arrangement less often: ${percent(e.worseShare)} of runs against ${percent(l.worseShare)} for Lloyd and ${percent(m.worseShare)} for mini-batch.`
        : `But it ended in a clearly worse arrangement more often: ${percent(e.worseShare)} of runs against ${percent(l.worseShare)} for Lloyd and ${percent(m.worseShare)} for mini-batch.`;
  const paired = `With its budget of ${budget}, e-means finished lower than Lloyd from the same start in ${percent(e.versusLloyd.lower)} of runs, level in ${percent(e.versusLloyd.level)} and higher in ${percent(e.versusLloyd.higher)}.`;
  summary.textContent = `${speed} ${worse} ${paired}`;
}

$('study-run').addEventListener('click', () => {
  studySeen = true;
  studyGo();
});

new IntersectionObserver(
  (entries, observer) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    observer.disconnect();
    studySeen = true;
    studyGo();
  },
  { rootMargin: '100px' },
).observe($('study'));

// Controls

function setPlaying(next: boolean): void {
  playing = next;
  finishing = false;
  textDirty = true;
}

function stepUpdate(): void {
  setPlaying(false);
  if (!allDone()) runTo(nextMoment());
}

function stepEpoch(): void {
  setPlaying(false);
  if (!allDone()) runTo(Math.floor(clock + 1e-9) + 1);
}

function skipToEnd(): void {
  finishing = true;
  playing = true;
  textDirty = true;
}

function togglePlay(): void {
  if (allDone()) {
    reset();
    changed(false);
  } else setPlaying(!playing);
}

function restart(): void {
  reset();
  changed(false);
}

function setRate(next: number): void {
  state.rate = Math.min(PACES.length - 1, Math.max(0, next));
  changed(false);
}

function setSeed(seed: number): void {
  state.seed = Math.min(LIMITS.seed[1], Math.max(LIMITS.seed[0], Math.round(seed)));
  // The many-seeds panel does not depend on the page's seed, so it is left alone.
  reset();
  updateSettings();
  changed(false);
}

playButton.addEventListener('click', togglePlay);
$('finish').addEventListener('click', skipToEnd);
$('step-update').addEventListener('click', stepUpdate);
$('step-epoch').addEventListener('click', stepEpoch);
$('slower').addEventListener('click', () => setRate(state.rate - 1));
$('faster').addEventListener('click', () => setRate(state.rate + 1));
$('restart').addEventListener('click', restart);
$('reseed').addEventListener('click', () => setSeed(Math.floor(Math.random() * 1e6)));
seedInput.addEventListener('change', () => {
  const value = Number(seedInput.value);
  if (Number.isFinite(value)) setSeed(value);
  else seedInput.value = String(state.seed);
});

datasetSelect.addEventListener('change', () => {
  // A data set comes with a size and a cluster count that suit it.
  const spec = datasetSpec(datasetSelect.value as DatasetId);
  state.dataset = spec.id;
  state.n = spec.n;
  state.k = spec.k;
  changed(true);
});
pointsSelect.addEventListener('change', () => {
  state.n = Number(pointsSelect.value);
  changed(true);
});
clustersInput.addEventListener('change', () => {
  const value = Number(clustersInput.value);
  if (Number.isFinite(value) && clustersInput.value.trim() !== '') {
    state.k = Math.min(LIMITS.k[1], Math.max(LIMITS.k[0], Math.round(value)));
  }
  clustersInput.value = String(state.k);
  changed(true);
});
epochsSelect.addEventListener('change', () => {
  state.epochs = Number(epochsSelect.value);
  changed(true);
});
initSelect.addEventListener('change', () => {
  state.init = initSelect.value === 'plusplus' ? 'plusplus' : 'random';
  changed(true);
});
revivalBox.addEventListener('change', () => {
  state.revival = revivalBox.checked;
  changed(true);
});

document.querySelectorAll<HTMLButtonElement>('[data-preset]').forEach((button) => {
  button.addEventListener('click', () => {
    const next = cloneState(DEFAULT_STATE);
    next.seed = state.seed;
    next.rate = state.rate;
    PRESETS[button.dataset.preset ?? 'twoblobs']?.(next);
    state = next;
    changed(true);
  });
});

$('reset').addEventListener('click', () => {
  state = cloneState(DEFAULT_STATE);
  changed(true);
});

const copyButton = $<HTMLButtonElement>('copy-link');
copyButton.addEventListener('click', async () => {
  const url = `${window.location.origin}${window.location.pathname}?${encodeState(state)}`;
  let label = 'Link copied';
  try {
    await navigator.clipboard.writeText(url);
  } catch {
    // No clipboard access: the address bar already holds the same link.
    history.replaceState(null, '', url);
    label = 'Link is in the address bar';
  }
  copyButton.textContent = label;
  window.setTimeout(() => (copyButton.textContent = 'Copy link to this setup'), 1600);
});

const shortcuts = $<HTMLDialogElement>('shortcuts');
$('shortcuts-open').addEventListener('click', () => shortcuts.showModal());

const themeLabel = $('theme-label');
const toggleTheme = initTheme(() => {
  palette = readPalette();
  themeLabel.textContent = document.documentElement.dataset.theme === 'dark' ? 'Light' : 'Dark';
  lanesDirty = true;
  chartDirty = true;
  studyView.dirty = true;
});
$('theme-toggle').addEventListener('click', toggleTheme);

document.addEventListener('keydown', (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const target = event.target as HTMLElement;
  const typing =
    target instanceof HTMLSelectElement ||
    target instanceof HTMLTextAreaElement ||
    (target instanceof HTMLInputElement && target.type !== 'checkbox');
  if (typing || shortcuts.open) return;
  switch (event.key) {
    case ' ':
      // A focused button or checkbox already reacts to the space bar.
      if (target instanceof HTMLButtonElement || target instanceof HTMLInputElement) return;
      event.preventDefault();
      togglePlay();
      break;
    case '.':
      stepUpdate();
      break;
    case '/':
      event.preventDefault();
      stepEpoch();
      break;
    case 's':
    case 'S':
      skipToEnd();
      break;
    case '[':
      setRate(state.rate - 1);
      break;
    case ']':
      setRate(state.rate + 1);
      break;
    case 'r':
    case 'R':
      restart();
      break;
    case 'n':
    case 'N':
      setSeed(Math.floor(Math.random() * 1e6));
      break;
    case 't':
    case 'T':
      toggleTheme();
      break;
    case '?':
      shortcuts.showModal();
      break;
  }
});

// The frame loop

function frame(now: number): void {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;

  if (playing && allDone()) {
    playing = false;
    finishing = false;
    textDirty = true;
  }
  if (playing) {
    if (finishing) {
      runToEnd(12);
    } else {
      // The mini-batch lanes get about ten seconds for their budget whatever it is; once
      // only Lloyd is left, with one update per epoch, the clock runs faster.
      const batching = !tracks[1].runner.done || !tracks[2].runner.done;
      const pace = Math.max(0.5, state.epochs / 10);
      runTo(clock + dt * PACES[state.rate] * (batching ? pace : Math.max(3, pace)));
    }
  }

  if (lanesDirty) {
    lanesDirty = false;
    laneViews.forEach((view, i) => view.draw(tracks[i], bounds, palette));
  }
  if (chartDirty) {
    chartDirty = false;
    chartView.draw(
      tracks.map((track, i) => ({ track, name: SHORT[i] })),
      yardstick,
      palette,
    );
  }
  // Text is not worth rewriting sixty times a second.
  if (textDirty && (!playing || now - lastText > 100)) {
    lastText = now;
    updateText();
  }
  if (studyView.dirty) {
    studyView.draw(palette, { names: [...NAMES], epochs: state.epochs });
  }

  requestAnimationFrame(frame);
}

let resizeTimer = 0;
window.addEventListener('resize', () => {
  window.clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(() => {
    lanesDirty = true;
    chartDirty = true;
    studyView.dirty = true;
  }, 80);
});

reset();
updateSettings();
changed(false);
document.fonts.ready.then(() => {
  lanesDirty = true;
  chartDirty = true;
  studyView.dirty = true;
});
requestAnimationFrame((now) => {
  lastFrame = now;
  frame(now);
});
