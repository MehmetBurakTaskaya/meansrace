import { type Track } from '../sim';
import { epochs } from './format';
import { fitCanvas, withAlpha, type Palette } from './theme';

const X_MIN = 0.1;
const X_MAX = 25;
const X_TICKS = [0.1, 0.25, 0.5, 1, 2, 5, 10, 25];
const Y_TICKS = [0.5, 0.67, 0.8, 0.9, 0.95, 1, 1.05, 1.1, 1.2, 1.3, 1.5, 2, 3, 4, 6, 8];

export interface ChartLane {
  name: string;
  track: Track;
}

/**
 * The one chart of the page: loss against work for the three lanes. Work runs on a
 * logarithmic axis, because most of what happens happens in the first few epochs; loss is
 * drawn relative to the loss Lloyd's algorithm ends on, which is the line to get under.
 */
export class ChartView {
  constructor(private readonly canvas: HTMLCanvasElement) {}

  draw(lanes: ChartLane[], yardstick: number, palette: Palette): void {
    const width = this.canvas.clientWidth;
    if (width === 0) return;
    const narrow = width < 520;
    const height = narrow ? 300 : 340;
    const ctx = fitCanvas(this.canvas, width, height);
    ctx.clearRect(0, 0, width, height);
    const left = 50;
    const right = narrow ? 12 : 20;
    const top = 16;
    const bottom = 40;
    const plotW = width - left - right;
    const plotH = height - top - bottom;

    // Half as much again as Lloyd's final loss at the top unless a lane ends higher; a little
    // below it at the bottom, or as far down as a lane has got.
    let low = 0.94;
    let high = 1.5;
    for (const { track } of lanes) {
      const last = track.loss[track.loss.length - 1] / yardstick;
      if (track.runner.done) high = Math.max(high, last * 1.15);
      for (const value of track.loss) low = Math.min(low, (value / yardstick) * 0.985);
    }
    const x = (work: number) =>
      left + (Math.log(Math.max(work, X_MIN) / X_MIN) / Math.log(X_MAX / X_MIN)) * plotW;
    const y = (ratio: number) => top + (Math.log(high / ratio) / Math.log(high / low)) * plotH;

    ctx.font = `500 11px ${palette.fontSans}`;
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    let lastY = Infinity;
    for (const ratio of Y_TICKS) {
      if (ratio < low || ratio > high) continue;
      const py = Math.round(y(ratio)) + 0.5;
      if (lastY - py < 16) continue;
      lastY = py;
      ctx.strokeStyle = palette.line;
      ctx.beginPath();
      ctx.moveTo(left, py);
      ctx.lineTo(left + plotW, py);
      ctx.stroke();
      ctx.fillStyle = palette.muted;
      const percent = Math.round((ratio - 1) * 100);
      ctx.fillText(
        percent === 0 ? '0%' : `${percent > 0 ? '+' : '−'}${Math.abs(percent)}%`,
        left - 7,
        py,
      );
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const work of X_TICKS) {
      const px = Math.round(x(work)) + 0.5;
      ctx.strokeStyle = palette.line;
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, top + plotH);
      ctx.stroke();
      ctx.fillStyle = palette.muted;
      ctx.fillText(String(work), px, top + plotH + 7);
    }
    ctx.fillStyle = palette.muted;
    ctx.fillText('work done, in epochs (passes over all points)', left + plotW / 2, height - 15);

    // The line to get under.
    const goalY = Math.round(y(1)) + 0.5;
    ctx.strokeStyle = palette.accent;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(left, goalY);
    ctx.lineTo(left + plotW, goalY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = palette.accent;
    ctx.font = `650 11px ${palette.fontSans}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      narrow ? 'Lloyd after 25 epochs' : 'Lloyd’s loss after 25 epochs',
      left + 6,
      goalY + 5,
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, plotW, plotH);
    ctx.clip();
    ctx.lineJoin = 'round';
    lanes.forEach(({ track }, index) => {
      const colour = palette.lanes[index];
      ctx.strokeStyle = colour;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let pen = false;
      for (let p = 0; p < track.work.length; p++) {
        // Zero work has no place on a logarithmic axis; the curves enter from the left edge.
        if (track.work[p] < X_MIN) continue;
        const px = x(track.work[p]);
        const py = y(Math.min(track.loss[p] / yardstick, high * 1.5));
        if (pen) ctx.lineTo(px, py);
        else ctx.moveTo(px, py);
        pen = true;
      }
      ctx.stroke();
      if (track.runner.method === 'lloyd') {
        // Lloyd only has a new loss once per epoch; the dots are those moments.
        ctx.fillStyle = colour;
        for (let p = 1; p < track.work.length; p++) {
          ctx.beginPath();
          ctx.arc(x(track.work[p]), y(Math.min(track.loss[p] / yardstick, high * 1.5)), 2.5, 0, 7);
          ctx.fill();
        }
      }
    });
    ctx.restore();

    // Where each lane first got to the line.
    ctx.font = `700 11px ${palette.fontSans}`;
    ctx.textBaseline = 'middle';
    lanes.forEach(({ track, name }, index) => {
      if (!Number.isFinite(track.reachedAt)) return;
      const colour = palette.lanes[index];
      const px = x(track.reachedAt);
      const py = y(track.loss[track.reachedIndex] / yardstick);
      const flagY = goalY - 20 - index * 17;
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px, flagY);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, 2 * Math.PI);
      ctx.fillStyle = colour;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = palette.surface;
      ctx.stroke();
      const label = `${name}: ${epochs(track.reachedAt)}`;
      const textW = ctx.measureText(label).width + 10;
      const flip = px + textW + 4 > left + plotW;
      ctx.fillStyle = withAlpha(palette.surface, 0.9);
      ctx.fillRect(flip ? px - textW - 2 : px + 2, flagY - 8, textW, 16);
      ctx.fillStyle = colour;
      ctx.textAlign = flip ? 'right' : 'left';
      ctx.fillText(label, flip ? px - 7 : px + 7, flagY);
    });
  }
}
