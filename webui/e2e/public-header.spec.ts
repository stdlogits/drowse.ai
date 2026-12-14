import { expect, test } from "@playwright/test";
import { resolve } from "node:path";
import { dashboardSource } from "../scripts/drowse-package.mjs";

const devUrl = "http://127.0.0.1:4176";

for (const path of ["/", "/credits", "/app?layoutFixture=setup", "compact"]) {
  test(`navigation and wordmark remain reachable on ${path}`, async ({ page, browserName }, testInfo) => {
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(`${devUrl}${path === "compact" ? "/outside-the-workbench" : path}`);
    if (path === "compact") await page.evaluate(async url => {
      const [{ default: Header }, { mount }] = await Promise.all([import(url), import("/e2e/svelte-runtime.ts")]);
      document.body.replaceChildren();
      mount(Header, { target: document.body, props: { current: "chats" } });
    }, `/@fs${resolve("src/hosted/ui/SiteHeader.svelte")}`);
    await page.evaluate(() => document.fonts.ready);
    const header = page.locator(".page-header");
    const brand = header.locator(".page-brand");
    const nav = header.getByRole("navigation", { name: "Primary navigation" });
    const site = path === "/" || path === "/credits";
    const destinations = site ? ["Learn", "Models", "Credits", "Contribute"] : ["Chats", "Models"];
    for (const width of [1440, 800, 761, 760, 600, 481, 480, 468, 431, 390, 375, 320, 390, 600, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      await expect(brand).toBeVisible();
      await expect.poll(() => header.evaluate(h => {
        // The header can re-render mid-resize; a missing part is "not yet", polled again.
        const nav = h.querySelector("nav");
        const headerEnd = h.querySelector(".header-end");
        if (!nav || !headerEnd) return false;
        const box = nav.getBoundingClientRect();
        const end = headerEnd.getBoundingClientRect();
        // Public pages put their links on a row of their own on a phone; the app keeps one row.
        const separateRow = innerWidth <= 720 && !h.classList.contains("app");
        return h.scrollWidth <= h.clientWidth + 1 && nav.scrollWidth <= nav.clientWidth + 1
          && [...nav.children].every(link => {
            const bounds = link.getBoundingClientRect();
            return bounds.left >= box.left - 1 && bounds.right <= box.right + 1
              && (separateRow ? bounds.top >= end.bottom - 1 : bounds.right <= end.left + 1);
          });
      })).toBe(true);
      await expect(nav.getByRole("link")).toHaveText(destinations);
      if (width === 320) {
        await expect(header.getByRole("link", { name: "Drowse home" })).toHaveAttribute("href", "/");
        await nav.getByRole("link", { name: destinations[0], exact: true }).focus();
        for (const name of destinations.slice(1)) {
          await page.keyboard.press(browserName === "webkit" ? "Alt+Tab" : "Tab");
          await expect(nav.getByRole("link", { name, exact: true })).toBeFocused();
        }
      }
      if ([320, 390, 1440].includes(width)) await header.screenshot({ path: testInfo.outputPath(`header-${width}.png`) });
    }
    expect(errors).toEqual([]);
  });
}

test("the theme button closes the header on its inline end in both directions", async ({ page }, testInfo) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto(`${devUrl}/credits`);
  await page.evaluate(() => document.fonts.ready);
  const header = page.locator(".page-header");
  for (const direction of ["ltr", "rtl"]) {
    for (const theme of ["dark", "light"]) {
      await page.evaluate(async ({ direction, theme, themeUrl }) => {
        document.documentElement.dir = direction;
        (await import(themeUrl)).setTheme(theme);
      }, { direction, theme, themeUrl: `/@fs${dashboardSource}/lib/theme.ts` });
      for (const width of [320, 390, 480, 760, 1440]) {
        await page.setViewportSize({ width, height: 900 });
        await expect.poll(() => header.evaluate(element => {
          const header = element.getBoundingClientRect();
          const style = getComputedStyle(element);
          const button = element.querySelector(".header-end > :last-child")!.getBoundingClientRect();
          const nav = element.querySelector("nav");
          const inset = style.direction === "rtl" ? button.left - header.left : header.right - button.right;
          return {
            aligned: Math.abs(inset - parseFloat(style.paddingInlineEnd)) <= 1,
            fits: button.left >= 0 && button.right <= document.documentElement.clientWidth
              && element.scrollWidth <= element.clientWidth + 1 && (!nav || nav.scrollWidth <= nav.clientWidth + 1),
          };
        })).toEqual({ aligned: true, fits: true });
        if (width === 390) await header.screenshot({ path: testInfo.outputPath(`aligned-${direction}-${theme}.png`) });
      }
    }
  }
});

test("the workbench keeps its own mark without the public navigation row", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 844 });
  await page.goto(`${devUrl}/app?layoutFixture=base`);
  await expect(page.locator(".dw-mark").first()).toBeVisible();
  await expect(page.getByRole("navigation", { name: "Primary navigation" })).toHaveCount(0);
});

test("page navigation and footer links reflow at narrow widths and enlarged text", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const path of ["/", "/credits", "/app?layoutFixture=setup"]) {
    await page.goto(`${devUrl}${path}`);
    await page.evaluate(() => document.fonts.ready);
    for (const { width, fontSize } of [{ width: 320, fontSize: "100%" }, { width: 390, fontSize: "200%" }]) {
      await page.setViewportSize({ width, height: 900 });
      await page.evaluate(size => document.documentElement.style.fontSize = size, fontSize);
      await expect.poll(() => page.evaluate(() => {
        const regions = [...document.querySelectorAll<HTMLElement>(".page-header, .page-footer")];
        return regions.length === 2 && regions.every(region =>
          region.scrollWidth <= region.clientWidth + 1
          && [...region.querySelectorAll("a, button")].every(control => {
            const box = control.getBoundingClientRect();
            return box.width > 0 && box.left >= -1 && box.right <= innerWidth + 1;
          }));
      })).toBe(true);
      await expect(page.getByRole("navigation", { name: "Primary navigation" })).toBeVisible();
      await expect(page.getByRole("navigation", { name: "Footer", exact: true })).toBeVisible();
    }
  }
});
