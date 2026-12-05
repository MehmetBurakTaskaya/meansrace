import { WORSE_BY, summarise, type MethodSummary, type SeedStudy } from '../sim';
import { epochs, percent, versus } from './format';
import { fitCanvas, withAlpha, type Palette } from './theme';

const NAMES = ['lloyd', 'minibatch', 'emeans'] as const;

/** A fixed pseudo-random height for a seed's dot, so the dots do not hop about on redraw. */
function jitter(seed: number, row: number): number {
  let h = Math.imul(seed + 1, 0x9e3779b1) ^ Math.imul(row + 1, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
}

export interface StudyLabels {
  names: [string, string, string];
  /** Budget of the two mini-batch methods, for the wording. */
  epochs: number;
}

/**
 * Final loss of every seed and method on one axis, one row of dots per method, with the
 * figures the page draws its conclusion from in a card per method below.
 */
export class StudyView {
  dirty = true;
  private studies: SeedStudy[] = [];
  private readonly cards: HTMLElement[];

  constructor(
    private readonly canvas: HTMLCanvasElement,
    grid: HTMLElement,
    names: readonly string[],
  ) {
    this.cards = names.map((name, index) => {
      const card = document.createElement('div');
      card.style.setProperty('--lane-colour', `var(--lane-${index + 1})`);
      card.innerHTML = `<h3>${name}</h3><dl class="figures"></dl>`;
      grid.append(card);
      return card.querySelector('dl')!;
    });
  }

  get count(): number {
    return this.studies.length;
  }

  reset(): void {
    this.studies = [];
    this.dirty = true;
  }

  add(studies: SeedStudy[]): void {
    this.studies.push(...studies);
    this.dirty = true;
  }

  summary() {
    return summarise(this.studies);
  }

  draw(palette: Palette, labels: StudyLabels): void {
    this.dirty = false;
    const width = this.canvas.clientWidth;
    if (width === 0) return;
    const rowH = 64;
    const top = 8;
    const bottom = 44;
    const height = top + 3 * rowH + bottom;
    const ctx = fitCanvas(this.canvas, width, height);
    ctx.clearRect(0, 0, width, height);
    const left = 12;
    const right = 16;
    const plotW = width - left - right;
    const { best, methods } = this.summary();
    this.fillCards(methods, best, labels);
    if (this.studies.length === 0) return;

    let worst = 1 + 2 * WORSE_BY;
    for (const name of NAMES) worst = Math.max(worst, methods[name].worst / best);
    const max = 1 + (worst - 1) * 1.04;
    const x = (ratio: number) => left + ((ratio - 1) / (max - 1)) * plotW;

    ctx.font = `500 11px ${palette.fontSans}`;
    ctx.textBaseline = 'top';
    ctx.lineWidth = 1;
    const span = (max - 1) * 100;
    const step = [1, 2, 5, 10, 20, 25, 50, 100, 200].find(
      (s) => span / s <= (width < 520 ? 5 : 9),
    )!;
    for (let p = 0; p <= span; p += step) {
      const px = Math.round(x(1 + p / 100)) + 0.5;
      ctx.strokeStyle = palette.line;
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, top + 3 * rowH);
      ctx.stroke();
      ctx.fillStyle = palette.muted;
      ctx.textAlign = p === 0 ? 'left' : 'center';
      ctx.fillText(p === 0 ? 'best' : `+${p}%`, p === 0 ? px - 2 : px, top + 3 * rowH + 6);
    }
    ctx.textAlign = 'center';
    ctx.fillText(
      'final loss, as a percentage above the lowest loss any run reached',
      left + plotW / 2,
      height - 16,
    );

    // Beyond this line a run counts as having ended in a clearly worse arrangement.
    const limit = Math.round(x(1 + WORSE_BY)) + 0.5;
    ctx.strokeStyle = palette.accent;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(limit, top);
    ctx.lineTo(limit, top + 3 * rowH);
    ctx.stroke();
    ctx.setLineDash([]);

    NAMES.forEach((name, row) => {
      const y0 = top + row * rowH;
      ctx.strokeStyle = palette.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(left, Math.round(y0 + rowH) + 0.5);
      ctx.lineTo(left + plotW, Math.round(y0 + rowH) + 0.5);
      ctx.stroke();
      ctx.fillStyle = withAlpha(palette.lanes[row], this.studies.length > 120 ? 0.4 : 0.6);
      for (const study of this.studies) {
        const px = x(study[name] / best);
        const py = y0 + 20 + jitter(study.seed, row) * (rowH - 28);
        ctx.beginPath();
        ctx.arc(px, py, 2.6, 0, 2 * Math.PI);
        ctx.fill();
      }
      // The median run.
      const median = Math.round(x(methods[name].median / best)) + 0.5;
      ctx.strokeStyle = palette.ink;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(median, y0 + 16);
      ctx.lineTo(median, y0 + rowH - 4);
      ctx.stroke();
      ctx.font = `700 12px ${palette.fontSans}`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'top';
      ctx.fillStyle = palette.lanes[row];
      ctx.fillText(labels.names[row], left + plotW - 2, y0 + 3);
    });
  }

  private fillCards(
    methods: Record<(typeof NAMES)[number], MethodSummary>,
    best: number,
    labels: StudyLabels,
  ): void {
    NAMES.forEach((name, index) => {
      const m = methods[name];
      const empty = this.studies.length === 0;
      const reach = empty
        ? '–'
        : Number.isFinite(m.medianReach)
          ? epochs(m.medianReach)
          : 'more than 25';
      const rows: Array<[string, string]> = [
        [
          'Median final loss',
          empty ? '–' : `${versus(m.median, best).replace('+', '')} above the best`,
        ],
        [
          `Ended more than ${percent(WORSE_BY)} above the best`,
          empty ? '–' : percent(m.worseShare),
        ],
        ['Median epochs to reach Lloyd’s loss', reach],
        ['Reached it within 25 epochs', empty ? '–' : percent(m.reachedShare)],
        [
          name === 'lloyd'
            ? 'Its own yardstick'
            : `After ${epochs(labels.epochs)} ${labels.epochs === 1 ? 'epoch' : 'epochs'}: lower / level / higher than Lloyd`,
          empty || name === 'lloyd'
            ? '–'
            : `${percent(m.versusLloyd.lower)} / ${percent(m.versusLloyd.level)} / ${percent(m.versusLloyd.higher)}`,
        ],
      ];
      this.cards[index].innerHTML = rows
        .map(([term, value]) => `<div><dt>${term}</dt><dd>${value}</dd></div>`)
        .join('');
    });
  }
}
