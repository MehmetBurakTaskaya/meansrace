export interface Palette {
  paper: string;
  surface: string;
  ink: string;
  muted: string;
  line: string;
  accent: string;
  lanes: [string, string, string];
  /** Colours the clusters cycle through; cluster j has the same colour in every lane. */
  clusters: string[];
  fontSans: string;
}

export const CLUSTER_COLOURS = 12;

export function readPalette(): Palette {
  const style = getComputedStyle(document.documentElement);
  const read = (name: string) => style.getPropertyValue(name).trim();
  return {
    paper: read('--paper'),
    surface: read('--surface'),
    ink: read('--ink'),
    muted: read('--muted'),
    line: read('--line'),
    accent: read('--accent'),
    lanes: [read('--lane-1'), read('--lane-2'), read('--lane-3')],
    clusters: Array.from({ length: CLUSTER_COLOURS }, (_, i) => read(`--cluster-${i + 1}`)),
    fontSans: read('--font-sans'),
  };
}

const STORAGE_KEY = 'theme';

/** Applies the stored or system theme and returns the function that flips it. */
export function initTheme(onChange: () => void): () => void {
  const system = window.matchMedia('(prefers-color-scheme: dark)');
  let chosen: string | null = null;
  try {
    chosen = localStorage.getItem(STORAGE_KEY);
  } catch {
    // Private windows may refuse storage; the system setting decides then.
  }
  const apply = (theme: string) => {
    document.documentElement.dataset.theme = theme;
    onChange();
  };
  apply(chosen ?? (system.matches ? 'dark' : 'light'));
  system.addEventListener('change', (event) => {
    if (!chosen) apply(event.matches ? 'dark' : 'light');
  });
  return () => {
    chosen = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    try {
      localStorage.setItem(STORAGE_KEY, chosen);
    } catch {
      // Still applies for this visit.
    }
    apply(chosen);
  };
}

export const pixelRatio = () => Math.min(window.devicePixelRatio || 1, 2);

/** Sizes the backing store for the screen's pixel ratio; drawing then uses CSS pixels. */
export function fitCanvas(
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
): CanvasRenderingContext2D {
  const ratio = pixelRatio();
  const w = Math.max(1, Math.round(width * ratio));
  const h = Math.max(1, Math.round(height * ratio));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    canvas.style.height = `${height}px`;
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return ctx;
}

export function channels(hex: string): [number, number, number] {
  const h = hex.replace('#', '');
  const full = h.length === 3 ? [...h].map((c) => c + c).join('') : h;
  const value = parseInt(full, 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

export function withAlpha(hex: string, alpha: number): string {
  const [r, g, b] = channels(hex);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/** A hex colour as one little-endian RGBA word, for writing pixels directly. */
export function pixelWord(hex: string): number {
  const [r, g, b] = channels(hex);
  return ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;
}
