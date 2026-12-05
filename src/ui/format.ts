const grouped = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });

export const int = (value: number) => grouped.format(Math.round(value));

export function fixed(value: number, digits: number): string {
  return Number.isFinite(value) ? value.toFixed(digits) : '–';
}

export function plural(count: number, word: string): string {
  return `${epochs(count)} ${word}${count === 1 ? '' : 's'}`;
}

/** "a", "a and b", "a, b and c". */
export function list(items: string[]): string {
  if (items.length <= 1) return items.join('');
  return `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

/** A number of epochs without needless zeros: 5, 2.5, 0.38. */
export function epochs(value: number): string {
  if (!Number.isFinite(value)) return '–';
  if (Number.isInteger(value)) return int(value);
  return value >= 10 ? value.toFixed(1) : String(Number(value.toFixed(2)));
}

/** A loss as a signed percentage of a reference loss: "+3.4%", "−0.2%", "0.0%". */
export function versus(value: number, reference: number): string {
  if (!Number.isFinite(value) || !(reference > 0)) return '–';
  const percent = (value / reference - 1) * 100;
  const digits = Math.abs(percent) >= 100 ? 0 : Math.abs(percent) >= 10 ? 1 : 2;
  const text = Math.abs(percent).toFixed(digits);
  if (Number(text) === 0) return `${text}%`;
  return `${percent > 0 ? '+' : '−'}${text}%`;
}

export function percent(share: number, digits = 0): string {
  return Number.isFinite(share) ? `${(share * 100).toFixed(digits)}%` : '–';
}

/** A loss in plain decimals with four significant digits. */
export function lossText(value: number): string {
  return Number.isFinite(value) ? Number(value.toPrecision(4)).toString() : '–';
}
