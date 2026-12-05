/**
 * Records the README media from the production build.
 *
 *   npm run build && npm run capture
 *
 * Needs a Chromium-based browser and ffmpeg. The browser is taken from CHROME_PATH, then
 * /usr/bin/google-chrome, then whatever playwright-core can find by itself.
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { chromium } from 'playwright-core';

const root = resolve(new URL('..', import.meta.url).pathname);
const media = resolve(root, 'docs/media');
const tmp = resolve(tmpdir(), 'meansrace', 'capture');
const port = 4461;
const origin = `http://localhost:${port}/`;
const ffmpeg =
  process.env.FFMPEG_PATH ??
  (existsSync('/usr/local/bin/ffmpeg') ? '/usr/local/bin/ffmpeg' : 'ffmpeg');

const titleOf = (html) => /<title>([^<]*)<\/title>/.exec(html)?.[1] ?? '';

async function launch() {
  const attempts = [
    process.env.CHROME_PATH && { executablePath: process.env.CHROME_PATH },
    existsSync('/usr/bin/google-chrome') && { executablePath: '/usr/bin/google-chrome' },
    { channel: 'chrome' },
    {},
  ].filter(Boolean);
  let lastError;
  for (const options of attempts) {
    try {
      return await chromium.launch({ ...options, args: ['--no-sandbox'] });
    } catch (error) {
      lastError = error;
    }
  }
  throw new Error(`No usable browser found. Set CHROME_PATH.\n${lastError}`);
}

async function portInUse() {
  try {
    await fetch(origin);
    return true;
  } catch {
    return false;
  }
}

function startPreview() {
  // Vite is run directly, not through npx, so that killing this child stops the server.
  return spawn(
    process.execPath,
    [
      resolve(root, 'node_modules/vite/bin/vite.js'),
      'preview',
      '--port',
      String(port),
      '--strictPort',
    ],
    { cwd: root, stdio: 'ignore' },
  );
}

async function waitForServer(expected) {
  for (let i = 0; i < 50; i++) {
    try {
      const response = await fetch(origin);
      if (response.ok) {
        // Some other project on this port would otherwise be recorded without complaint.
        const served = titleOf(await response.text());
        if (served !== expected) {
          throw new Error(
            `Port ${port} serves "${served}", not "${expected}". Free the port and try again.`,
          );
        }
        return;
      }
    } catch (error) {
      if (String(error.message).startsWith('Port')) throw error;
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error('Preview server did not start');
}

function frameDir(name) {
  const dir = resolve(tmp, name);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  return dir;
}

/** ffmpeg wants frames of one size, so the clip is measured once and reused. */
async function clipOf(locator) {
  const box = await locator.boundingBox();
  return {
    x: Math.floor(box.x),
    y: Math.floor(box.y),
    width: Math.ceil(box.width),
    height: Math.ceil(box.height),
  };
}

function toGif(dir, output, { fps, width, colours = 64 }) {
  const filter =
    `fps=${fps},scale=${width}:-1:flags=lanczos,split[a][b];` +
    `[a]palettegen=max_colors=${colours}:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle`;
  const result = spawnSync(
    ffmpeg,
    [
      '-y',
      '-framerate',
      String(fps),
      '-i',
      resolve(dir, '%04d.png'),
      '-vf',
      filter,
      '-loop',
      '0',
      output,
    ],
    { stdio: ['ignore', 'ignore', 'pipe'] },
  );
  if (result.status !== 0) throw new Error(`ffmpeg failed:\n${result.stderr}`);
  return `${(statSync(output).size / 1e6).toFixed(2)} MB`;
}

const settle = (page) =>
  page.evaluate(
    () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))),
  );

const finished = async (page) => (await page.locator('#clock').textContent()).includes('finished');

/** The page's clock, in epochs: it reads "Epoch 1.25 of 25" while running. */
const clockOf = async (page) => Number(await page.locator('#clock b').first().textContent());

/**
 * Opens the page with motion allowed, where it starts playing by itself, and brings it back
 * to the starting centroids, paused.
 */
async function openAtZero(context, query = '') {
  const page = await context.newPage();
  await page.goto(origin + query);
  await page.evaluate(() => document.fonts.ready);
  await page.keyboard.press('r');
  await page.keyboard.press(' ');
  await settle(page);
  if ((await finished(page)) || (await clockOf(page)) > 0.05) {
    throw new Error('Could not bring the page back to the start');
  }
  return page;
}

function shooter(page, dir, clip) {
  let frame = 0;
  const shoot = async (times = 1) => {
    for (let i = 0; i < times; i++) {
      const path = resolve(dir, `${String(frame++).padStart(4, '0')}.png`);
      await page.screenshot({ path, clip });
    }
  };
  return { shoot, count: () => frame };
}

if (!existsSync(resolve(root, 'dist/index.html'))) {
  throw new Error('dist/ is missing. Run "npm run build" first.');
}
const expectedTitle = titleOf(readFileSync(resolve(root, 'dist/index.html'), 'utf8'));
if (await portInUse()) {
  // Whatever answers there was not started here and is left running.
  await waitForServer(expectedTitle);
  throw new Error(`Port ${port} is already in use. Stop that server and try again.`);
}

const server = startPreview();
let browser;
try {
  await waitForServer(expectedTitle);
  browser = await launch();
  mkdirSync(media, { recursive: true });

  // Hero: the default race. The first updates are made one at a time with the page's own
  // single-update step, so the opening is easy to follow; then the page plays on by itself
  // and is photographed until every lane has finished.
  {
    const context = await browser.newContext({
      viewport: { width: 900, height: 1500 },
      deviceScaleFactor: 1,
      colorScheme: 'light',
    });
    const page = await openAtZero(context);
    const dir = frameDir('hero');
    const { shoot, count } = shooter(page, dir, await clipOf(page.locator('#race-area')));
    await shoot(5);
    for (let i = 0; i < 24; i++) {
      await page.keyboard.press('.');
      await settle(page);
      await shoot();
    }
    await page.keyboard.press(' ');
    for (let i = 0; i < 400 && !(await finished(page)); i++) {
      await page.waitForTimeout(90);
      await shoot();
    }
    await settle(page);
    await shoot(24);
    const size = toGif(dir, resolve(media, 'hero.gif'), { fps: 8, width: 800, colours: 64 });
    console.log(`hero.gif: ${count()} frames, ${size}`);
    await context.close();
  }

  // The many-starts panel filling up, seed by seed, as the worker reports back.
  {
    const context = await browser.newContext({
      viewport: { width: 1000, height: 1100 },
      deviceScaleFactor: 1,
      colorScheme: 'dark',
      reducedMotion: 'reduce',
    });
    const page = await context.newPage();
    await page.goto(origin);
    await page.evaluate(() => document.fonts.ready);
    const panel = page.locator('#study');
    const dir = frameDir('study');
    await panel.evaluate((el) => el.scrollIntoView({ block: 'start' }));
    const status = page.locator('#study-status');
    await status.filter({ hasText: /Seed|seeds/ }).waitFor({ timeout: 30000 });
    const clip = await clipOf(page.locator('#study-canvas'));
    // The cards below the chart belong in the picture; the prose around them does not.
    const cards = await clipOf(page.locator('#study-grid'));
    clip.height = cards.y + cards.height - clip.y;
    const { shoot, count } = shooter(page, dir, clip);
    for (let i = 0; i < 300 && !/seeds \(/.test(await status.textContent()); i++) {
      await shoot();
      await page.waitForTimeout(40);
    }
    await settle(page);
    await shoot(24);
    const size = toGif(dir, resolve(media, 'study.gif'), { fps: 8, width: 900, colours: 48 });
    console.log(`study.gif: ${count()} frames, ${size}`);
    await context.close();
  }

  // Stills. With reduced motion the page computes straight to the end and shows the result.
  const still = async (colorScheme, query, shots) => {
    const context = await browser.newContext({
      viewport: { width: 1360, height: 900 },
      deviceScaleFactor: 1,
      colorScheme,
      reducedMotion: 'reduce',
    });
    const page = await context.newPage();
    await page.goto(origin + query);
    await page.evaluate(() => document.fonts.ready);
    await page.locator('#clock').filter({ hasText: 'finished' }).waitFor({ timeout: 60000 });
    await page.waitForTimeout(300);
    await shots(page);
    await context.close();
  };
  await still('light', '', async (page) => {
    await page.locator('#race-area').screenshot({ path: resolve(media, 'run-light.png') });
  });
  await still('dark', '?data=large', async (page) => {
    await page.locator('#race-area').screenshot({ path: resolve(media, 'large-dark.png') });
  });
  console.log('run-light.png, large-dark.png');

  // Social preview: the SVG is drawn inside the app's own page so that it gets the same fonts.
  {
    const context = await browser.newContext({ viewport: { width: 1280, height: 640 } });
    const page = await context.newPage();
    await page.goto(origin);
    await page.evaluate(() => document.fonts.ready);
    const svg = readFileSync(resolve(media, 'social-preview.svg'), 'utf8');
    await page.evaluate((markup) => {
      document.body.innerHTML = markup;
      document.body.style.margin = '0';
      document.body.style.overflow = 'hidden';
    }, svg);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(300);
    await page.screenshot({ path: resolve(media, 'social-preview.png') });
    await page.screenshot({ path: resolve(root, 'public/social-preview.png') });
    await context.close();
    console.log('social-preview.png');
  }
} finally {
  await browser?.close();
  server.kill();
  rmSync(tmp, { recursive: true, force: true });
}
