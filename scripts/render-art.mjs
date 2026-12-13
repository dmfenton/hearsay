// Render the README art: node scripts/render-art.mjs  (needs Playwright with Chromium)
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const page_url = "file://" + path.join(root, "docs/art/art.html");
const out = path.join(root, "docs/images");
const browser = await chromium.launch(process.env.CHROME ? { executablePath: process.env.CHROME } : {});
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 }, deviceScaleFactor: 2 });
await page.goto(page_url);
await page.evaluate(() => document.fonts.ready);
const only = process.argv.slice(2);
for (const theme of ["light", "dark"]) {
  await page.evaluate((t) => document.body.classList.toggle("dark", t === "dark"), theme);
  for (const id of ["hero", "how", "anywhere", "speed", "tricks", "term"]) {
    if (only.length && !only.includes(id)) continue;
    await page.locator(`#${id}`).screenshot({ path: `${out}/${id}-${theme}.png`, omitBackground: true });
  }
}
await browser.close();
