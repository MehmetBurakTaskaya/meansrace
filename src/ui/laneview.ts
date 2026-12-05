import { deadIn, workOf, type Track } from '../sim';
import { epochs, int, lossText, versus } from './format';
import { CLUSTER_COLOURS, channels, pixelRatio, pixelWord, withAlpha, type Palette } from './theme';

export interface Bounds {
  minX: number;
  minY: number;
  /** Side of the square that holds every point with a margin. */
  span: number;
}

export function boundsOf(points: Float64Array, n: number): Bounds {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    minX = Math.min(minX, points[2 * i]);
    maxX = Math.max(maxX, points[2 * i]);
    minY = Math.min(minY, points[2 * i + 1]);
    maxY = Math.max(maxY, points[2 * i + 1]);
  }
  const span = Math.max(maxX - minX, maxY - minY) * 1.06;
  return {
    minX: (minX + maxX) / 2 - span / 2,
    minY: (minY + maxY) / 2 - span / 2,
    span,
  };
}

export interface LaneText {
  name: string;
  /** What one update of this method is, in a few words. */
  unit: string;
  /** Lloyd's loss after 25 epochs from the same start; the yardstick of every lane. */
  yardstick: number;
  note: string;
}

const MAX_SIDE = 560;

export class LaneView {
  readonly root: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly unit: HTMLElement;
  private readonly work: HTMLElement;
  private readonly lossOut: HTMLElement;
  private readonly lossSmall: HTMLElement;
  private readonly dead: HTMLElement;
  private readonly note: HTMLElement;
  private image: ImageData | null = null;
  private words: Uint32Array | null = null;

  constructor(index: number, name: string) {
    this.root = document.createElement('article');
    this.root.className = 'lane';
    this.root.style.setProperty('--lane-colour', `var(--lane-${index + 1})`);
    this.root.innerHTML = `
      <h2 class="lane-title">${name}<small></small></h2>
      <canvas class="lane-canvas" role="img"></canvas>
      <dl class="lane-readouts">
        <div><dt>Work done</dt><dd class="is-work"></dd></div>
        <div><dt>Loss against Lloyd’s final</dt><dd class="is-loss"><b></b><small></small></dd></div>
        <div><dt>Dead clusters</dt><dd class="is-dead"></dd></div>
      </dl>
      <p class="lane-note"></p>`;
    this.canvas = this.root.querySelector('canvas')!;
    this.unit = this.root.querySelector('.lane-title small')!;
    this.work = this.root.querySelector('.is-work')!;
    this.lossOut = this.root.querySelector('.is-loss b')!;
    this.lossSmall = this.root.querySelector('.is-loss small')!;
    this.dead = this.root.querySelector('.is-dead')!;
    this.note = this.root.querySelector('.lane-note')!;
  }

  updateText(track: Track, text: LaneText): void {
    const { runner } = track;
    const value = track.loss[track.loss.length - 1];
    const total = runner.totalPoints / track.n;
    const dead = deadIn(track);
    this.unit.textContent = text.unit;
    this.work.innerHTML = `${epochs(workOf(track))} <small>of ${epochs(total)} epochs, ${int(runner.updates)} ${runner.updates === 1 ? 'update' : 'updates'}</small>`;
    this.lossOut.textContent = versus(value, text.yardstick);
    this.lossSmall.textContent = `loss ${lossText(value)}`;
    this.dead.innerHTML =
      `${dead}` +
      (runner.method === 'emeans' ? ` <small>${int(runner.revivals)} revived so far</small>` : '');
    this.note.textContent = text.note;
    this.canvas.setAttribute(
      'aria-label',
      `${text.name}: ${int(track.n)} points coloured by their nearest of ${runner.k} centroids after ${epochs(workOf(track))} epochs of work; loss ${versus(value, text.yardstick)} against Lloyd’s final loss, ${dead} dead clusters.`,
    );
  }

  draw(track: Track, bounds: Bounds, palette: Palette): void {
    const side = Math.min(this.canvas.clientWidth, MAX_SIDE);
    if (side === 0) return;
    const ratio = pixelRatio();
    const size = Math.max(1, Math.round(side * ratio));
    if (this.canvas.width !== size || this.canvas.height !== size) {
      this.canvas.width = size;
      this.canvas.height = size;
      this.canvas.style.height = `${side}px`;
      this.image = null;
    }
    const ctx = this.canvas.getContext('2d')!;
    if (!this.image) {
      this.image = ctx.createImageData(size, size);
      this.words = new Uint32Array(this.image.data.buffer);
    }
    const words = this.words!;
    words.fill(pixelWord(palette.surface));

    // The points go straight into the pixel buffer; tens of thousands of fillRect calls
    // per lane and frame would not keep up.
    const surface = channels(palette.surface);
    const colours = palette.clusters.map((hex) => {
      const [r, g, b] = channels(hex);
      const soften = (v: number, s: number) => Math.round(v + (s - v) * 0.12);
      return (
        ((255 << 24) |
          (soften(b, surface[2]) << 16) |
          (soften(g, surface[1]) << 8) |
          soften(r, surface[0])) >>>
        0
      );
    });
    const { points, n, labels, runner } = track;
    const scale = size / bounds.span;
    const dot = Math.max(1, Math.round((n <= 3000 ? 2.2 : n <= 12000 ? 1.6 : 1.1) * ratio));
    for (let i = 0; i < n; i++) {
      const px = Math.round((points[2 * i] - bounds.minX) * scale - dot / 2);
      const py = Math.round((points[2 * i + 1] - bounds.minY) * scale - dot / 2);
      if (px < 0 || py < 0 || px + dot > size || py + dot > size) continue;
      const colour = colours[labels[i] % CLUSTER_COLOURS];
      for (let dy = 0; dy < dot; dy++) {
        const row = (py + dy) * size + px;
        for (let dx = 0; dx < dot; dx++) words[row + dx] = colour;
      }
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.putImageData(this.image, 0, 0);

    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const x = (v: number) => ((v - bounds.minX) / bounds.span) * side;
    const y = (v: number) => ((v - bounds.minY) / bounds.span) * side;

    // Where every centroid has been.
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    for (const width of [3.5, 1.5]) {
      ctx.lineWidth = width;
      ctx.strokeStyle = width > 2 ? withAlpha(palette.surface, 0.85) : palette.ink;
      ctx.beginPath();
      for (const trail of track.trails) {
        let pen = false;
        for (let p = 0; p < trail.length; p += 2) {
          if (Number.isNaN(trail[p])) {
            pen = false;
            continue;
          }
          if (pen) ctx.lineTo(x(trail[p]), y(trail[p + 1]));
          else ctx.moveTo(x(trail[p]), y(trail[p + 1]));
          pen = true;
        }
      }
      ctx.stroke();
    }

    // A revived centroid jumps from where it died to its donor; the jump is drawn dashed.
    ctx.strokeStyle = palette.accent;
    ctx.lineWidth = 1.25;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    for (const trail of track.trails) {
      for (let p = 2; p + 3 < trail.length; p += 2) {
        if (!Number.isNaN(trail[p])) continue;
        ctx.moveTo(x(trail[p - 2]), y(trail[p - 1]));
        ctx.lineTo(x(trail[p + 2]), y(trail[p + 3]));
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);

    const radius = runner.k > 24 ? 4 : 5.5;
    for (let j = 0; j < runner.k; j++) {
      const cx = x(runner.centroids[2 * j]);
      const cy = y(runner.centroids[2 * j + 1]);
      // The starting position, as a small hollow square.
      const sx = x(track.trails[j][0]);
      const sy = y(track.trails[j][1]);
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = palette.ink;
      ctx.fillStyle = palette.surface;
      ctx.fillRect(sx - 2.5, sy - 2.5, 5, 5);
      ctx.strokeRect(sx - 2.5, sy - 2.5, 5, 5);

      if (track.sizes[j] === 0) {
        // Dead: no point is nearest to it.
        ctx.lineWidth = 4.5;
        ctx.strokeStyle = palette.surface;
        for (const stroke of [palette.surface, palette.accent]) {
          ctx.strokeStyle = stroke;
          ctx.beginPath();
          ctx.moveTo(cx - radius, cy - radius);
          ctx.lineTo(cx + radius, cy + radius);
          ctx.moveTo(cx + radius, cy - radius);
          ctx.lineTo(cx - radius, cy + radius);
          ctx.stroke();
          ctx.lineWidth = 2.25;
        }
        continue;
      }
      if (track.revived[j] > 0) {
        ctx.lineWidth = 2;
        ctx.strokeStyle = palette.accent;
        ctx.beginPath();
        ctx.arc(cx, cy, radius + 4, 0, 2 * Math.PI);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
      ctx.fillStyle = palette.clusters[j % CLUSTER_COLOURS];
      ctx.fill();
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = palette.surface;
      ctx.stroke();
      ctx.lineWidth = 1.75;
      ctx.strokeStyle = palette.ink;
      ctx.stroke();
    }
  }
}
