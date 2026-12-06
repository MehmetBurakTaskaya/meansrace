/**
 * Draws the two figures of the README from a fresh set of runs.
 * Usage: npm run figures -- [seeds per data set]
 */
import { writeFileSync } from 'node:fs';
import {
  DATASETS,
  REACH_SLACK,
  makeDataset,
  quantile,
  studySeed,
  summarise,
  type SeedStudy,
} from '../src/sim';

const wanted = Number(process.argv[2] ?? 300);
const EPOCHS = 5;
const METHODS = ['lloyd', 'minibatch', 'emeans'] as const;
type Method = (typeof METHODS)[number];

const LABEL: Record<Method, string> = {
  lloyd: "Lloyd's k-means",
  minibatch: 'mini-batch k-means',
  emeans: 'e-means',
};
// The lane colours of the page, in its light and dark themes.
const LIGHT: Record<Method, string> = { lloyd: '#2a5f9e', minibatch: '#1c7c62', emeans: '#9a3378' };
const DARK: Record<Method, string> = { lloyd: '#7db1ee', minibatch: '#5fcaa2', emeans: '#ea8fc6' };

const esc = (text: string) =>
  text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function css(): string {
  const rules = METHODS.map((m) => `.c-${m}{fill:${LIGHT[m]};stroke:${LIGHT[m]}}`).join('');
  const dark = METHODS.map((m) => `.c-${m}{fill:${DARK[m]};stroke:${DARK[m]}}`).join('');
  return `<style>
    .bg{fill:#ffffff}
    text{font-family:'Helvetica Neue',Helvetica,Arial,sans-serif;fill:#191c22}
    .muted{fill:#5a6170}
    .rule{stroke:#d9dce3;stroke-width:1}
    .axis{stroke:#5a6170;stroke-width:1}
    ${rules}
    @media (prefers-color-scheme: dark){
      .bg{fill:#14161b}
      text{fill:#e9eaed}
      .muted{fill:#9aa1ae}
      .rule{stroke:#2b2f38}
      .axis{stroke:#9aa1ae}
      ${dark}
    }
  </style>`;
}

interface Row {
  label: string;
  k: number;
  seeds: number;
  reach: Record<Method, { median: number; lo: number; hi: number; share: number }>;
  versus: Record<'minibatch' | 'emeans', { lower: number; level: number; higher: number }>;
}

function measure(): Row[] {
  const rows: Row[] = [];
  for (const spec of DATASETS) {
    const data = makeDataset(spec.id, spec.n);
    const seeds = spec.n > 20000 ? Math.min(40, wanted) : wanted;
    const studies: SeedStudy[] = [];
    for (let seed = 1; seed <= seeds; seed++) {
      studies.push(
        studySeed(
          {
            points: data.points,
            n: data.n,
            k: spec.k,
            epochs: EPOCHS,
            init: 'random',
            revival: false,
            seed,
          },
          REACH_SLACK,
        ),
      );
    }
    const { methods } = summarise(studies);
    const reach = {} as Row['reach'];
    for (const name of METHODS) {
      const key = `${name}Reach` as 'lloydReach' | 'minibatchReach' | 'emeansReach';
      const all = studies.map((s) => s[key]);
      const finite = all.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
      reach[name] = {
        median: methods[name].medianReach,
        lo: quantile(finite, 0.25),
        hi: quantile(finite, 0.75),
        share: methods[name].reachedShare,
      };
    }
    rows.push({
      label: spec.label,
      k: spec.k,
      seeds,
      reach,
      versus: { minibatch: methods.minibatch.versusLloyd, emeans: methods.emeans.versusLloyd },
    });
    console.log(`  ${spec.label}: ${seeds} seeds done`);
  }
  return rows;
}

/** Figure 1: median epochs each method needs to reach Lloyd's 25-epoch loss. */
function epochsToTarget(rows: Row[]): string {
  const W = 760;
  const left = 168;
  const right = 150;
  const top = 64;
  const rowH = 74;
  const H = top + rows.length * rowH + 64;
  const plot = W - left - right;
  const min = 1;
  const max = 25;
  const x = (v: number) =>
    left +
    ((Math.log(Math.min(Math.max(v, min), max)) - Math.log(min)) /
      (Math.log(max) - Math.log(min))) *
      plot;

  const parts: string[] = [];
  parts.push(`<rect class="bg" width="${W}" height="${H}"/>`);
  parts.push(
    `<text x="${left}" y="26" font-size="15" font-weight="600">Epochs needed to reach the loss Lloyd's k-means has after 25</text>`,
  );
  parts.push(
    `<text x="${left}" y="44" font-size="11" class="muted">median over starts, bar is the middle half; lower is faster. A hollow circle means the median start never got there.</text>`,
  );

  for (const tick of [1, 2, 5, 10, 25]) {
    parts.push(
      `<line class="rule" x1="${x(tick).toFixed(1)}" y1="${top - 6}" x2="${x(tick).toFixed(1)}" y2="${top + rows.length * rowH - 18}"/>`,
    );
    parts.push(
      `<text x="${x(tick).toFixed(1)}" y="${top + rows.length * rowH - 2}" font-size="10.5" class="muted" text-anchor="middle">${tick}</text>`,
    );
  }
  parts.push(
    `<text x="${(left + plot / 2).toFixed(1)}" y="${top + rows.length * rowH + 20}" font-size="11" class="muted" text-anchor="middle">epochs of work over the data (log scale)</text>`,
  );

  rows.forEach((row, index) => {
    const base = top + index * rowH;
    parts.push(
      `<text x="${left - 14}" y="${base + 20}" font-size="12" text-anchor="end">${esc(row.label)}</text>`,
    );
    parts.push(
      `<text x="${left - 14}" y="${base + 35}" font-size="10" class="muted" text-anchor="end">k = ${row.k} · ${row.seeds} starts</text>`,
    );
    METHODS.forEach((name, i) => {
      const y = base + 8 + i * 15;
      const m = row.reach[name];
      if (Number.isFinite(m.median)) {
        if (Number.isFinite(m.lo) && Number.isFinite(m.hi) && m.hi > m.lo) {
          parts.push(
            `<line class="c-${name}" x1="${x(m.lo).toFixed(1)}" y1="${y}" x2="${x(m.hi).toFixed(1)}" y2="${y}" stroke-width="3" stroke-linecap="round" opacity="0.35"/>`,
          );
        }
        parts.push(`<circle class="c-${name}" cx="${x(m.median).toFixed(1)}" cy="${y}" r="5"/>`);
        parts.push(
          `<text x="${(x(m.median) + 10).toFixed(1)}" y="${y + 4}" font-size="10.5" class="muted">${m.median % 1 === 0 ? m.median : m.median.toFixed(1)}</text>`,
        );
      } else {
        parts.push(
          `<text x="${(x(max) + 10).toFixed(1)}" y="${y + 4}" font-size="10.5" class="muted">never</text>`,
        );
        parts.push(
          `<circle class="c-${name}" cx="${x(max).toFixed(1)}" cy="${y}" r="5" fill="none" stroke-width="1.6"/>`,
        );
      }
    });
  });

  const legend = METHODS.map((name, i) => {
    const cx = left + i * 170;
    return `<circle class="c-${name}" cx="${cx}" cy="${H - 22}" r="5"/><text x="${cx + 12}" y="${H - 18}" font-size="11">${LABEL[name]}</text>`;
  }).join('');
  parts.push(legend);
  return wrap(W, H, parts.join(''));
}

/** Figure 2: where each mini-batch method ends after 5 epochs, against Lloyd from the same start. */
function whereItEnds(rows: Row[]): string {
  const W = 760;
  const left = 168;
  const right = 92;
  const top = 72;
  const rowH = 62;
  const H = top + rows.length * rowH - 10;
  const plot = W - left - right;
  const parts: string[] = [];
  parts.push(`<rect class="bg" width="${W}" height="${H}"/>`);
  parts.push(
    `<text x="${left}" y="26" font-size="15" font-weight="600">After 5 epochs, against Lloyd's 25 from the same start</text>`,
  );
  parts.push(
    `<text x="${left}" y="44" font-size="11" class="muted">share of starts that end below, level with (within 0.1%), or above Lloyd's loss</text>`,
  );

  const LOWER = '#1c7c62';
  const LEVEL = '#9aa1ae';
  const HIGHER = '#b4452f';
  parts.push(`<g>
    <rect x="${left}" y="${top - 26}" width="11" height="11" fill="${LOWER}"/><text x="${left + 16}" y="${top - 17}" font-size="11">lower than Lloyd</text>
    <rect x="${left + 134}" y="${top - 26}" width="11" height="11" fill="${LEVEL}"/><text x="${left + 150}" y="${top - 17}" font-size="11">level</text>
    <rect x="${left + 214}" y="${top - 26}" width="11" height="11" fill="${HIGHER}"/><text x="${left + 230}" y="${top - 17}" font-size="11">higher than Lloyd</text>
  </g>`);

  rows.forEach((row, index) => {
    const base = top + index * rowH;
    parts.push(
      `<text x="${left - 14}" y="${base + 18}" font-size="12" text-anchor="end">${esc(row.label)}</text>`,
    );
    (['emeans', 'minibatch'] as const).forEach((name, i) => {
      const y = base + i * 24;
      const v = row.versus[name];
      let cursor = left;
      for (const [share, colour] of [
        [v.lower, LOWER],
        [v.level, LEVEL],
        [v.higher, HIGHER],
      ] as const) {
        const width = share * plot;
        if (width > 0.5) {
          parts.push(
            `<rect x="${cursor.toFixed(1)}" y="${y}" width="${width.toFixed(1)}" height="15" fill="${colour}" opacity="0.9"/>`,
          );
          if (width > 34) {
            parts.push(
              `<text x="${(cursor + width / 2).toFixed(1)}" y="${y + 11}" font-size="10" text-anchor="middle" fill="#ffffff">${Math.round(share * 100)}%</text>`,
            );
          }
        }
        cursor += width;
      }
      parts.push(
        `<text x="${left - 14}" y="${y + 11}" font-size="10.5" class="muted" text-anchor="end" opacity="0">x</text>`,
      );
      parts.push(
        `<text x="${(left + plot + 6).toFixed(1)}" y="${y + 11}" font-size="10" class="muted">${name === 'emeans' ? 'e-means' : 'mini-batch'}</text>`,
      );
    });
  });
  return wrap(W, H, parts.join(''));
}

function wrap(w: number, h: number, body: string): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img">${css()}${body}</svg>\n`;
}

console.log(`Measuring (${wanted} starts per data set, budget ${EPOCHS} epochs)`);
const rows = measure();
writeFileSync('docs/media/epochs-to-target.svg', epochsToTarget(rows));
writeFileSync('docs/media/where-it-ends.svg', whereItEnds(rows));
console.log('wrote docs/media/epochs-to-target.svg and docs/media/where-it-ends.svg');
