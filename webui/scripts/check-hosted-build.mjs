import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readdir, readFile, stat } from "node:fs/promises";
import { resolve } from "node:path";
import { siteDescription, siteAccent, themeColors, socialImagePath, socialImageType, socialImageAlt } from "./site-metadata.mjs";
import { guidePages, htmlGuidePaths, sitePages } from "./site-content.mjs";
import { themeInitScript } from "./site-publication.mjs";
import { agentCatalogPaths, agentResources, releaseRobots } from "./agent-discovery.mjs";
import { drowseVersion } from "./drowse-package.mjs";
import { hostedConnectOrigins } from "./hugging-face-origins.mjs";

const root = resolve("dist-hosted");
const release = process.argv.includes("--release");
const manifest = JSON.parse(await readFile(resolve(root, "manifest.webmanifest"), "utf8"));
const index = await readFile(resolve(root, "index.html"), "utf8");
const notFound = await readFile(resolve(root, "404.html"), "utf8");
const redirects = await readFile(resolve(root, "_redirects"), "utf8");
assert.match(notFound, /name="robots" content="noindex, follow"/);
assert.doesNotMatch(notFound, /rel="canonical"|application\/ld\+json|data-prerendered/);
assert.match(index, /data-prerendered="landing"/);
const redirectRules = redirects.trim().split("\n").map(line => line.split(/\s+/));
assert.deepEqual(redirectRules.slice(0, 2), [["/app", "/app-shell", "200"], ["/app/", "/app-shell", "200"]]);
assert.ok(!redirectRules.some(([from]) => from.includes("*")), "unknown /app/* paths must reach the real 404 page");
const appShell = await readFile(resolve(root, "app-shell.html"), "utf8");
assert.match(appShell, /name="robots" content="noindex, follow"/);
assert.match(appShell, /<title>Drowse workbench<\/title>/);
// Every public page is a real prerendered document with its own metadata and a hydration key.
const guideByPath = new Map(guidePages.map(page => [page.path, page]));
for (const page of [...htmlGuidePaths.map(path => guideByPath.get(path)), ...sitePages]) {
  const html = await readFile(resolve(root, `${page.path.slice(1)}.html`), "utf8");
  const escaped = text => text.replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  assert.ok(html.includes(`<title>${page.title.replaceAll("&", "&amp;").replaceAll("<", "&lt;")}</title>`), `${page.path} title`);
  assert.ok(html.includes(`name="description"\n      content="${escaped(page.description)}"`) || html.includes(`name="description" content="${escaped(page.description)}"`), `${page.path} description`);
  assert.match(html, /data-prerendered="[^"]+"/, `${page.path} must be prerendered`);
  assert.match(html, /<h1\b/, `${page.path} needs a heading`);
  assert.doesNotMatch(html, /name="robots"|__DROWSE_/, `${page.path} must be indexable and fully resolved`);
  if (/rel="canonical"/.test(index)) assert.match(html, new RegExp(`rel="canonical" href="https://[^"]+${page.path}"`), `${page.path} canonical`);
}
const serviceWorker = await readFile(resolve(root, "sw.js"), "utf8");
assert.match(serviceWorker, /\.clientsClaim\(\)/u, "first-visit model code must be controlled and cached without a reload");
const offlineRuntimeManifest = JSON.parse(await readFile(resolve(root, "runtime-assets.json"), "utf8"));
const offlineRuntimeFiles = (await readdir(resolve(root, "assets"))).filter(name =>
  /^(?:(?:App|browser\.worker|fitting\.worker|registry|worker-inbox|runtime-shared|drowse-melatonin|melatoninBackend)-[^/]+\.(?:css|js)|(?:drowse_core_wasm_bg|melatonin_wasm_bg)-[^/]+\.wasm)$/u.test(name)
).map(name => `/assets/${name}`).sort();
assert.deepEqual(offlineRuntimeManifest.assets, offlineRuntimeFiles, "offline model setup must include its exact app-code closure");
const headers = await readFile(resolve(root, "_headers"), "utf8");
const robots = await readFile(resolve(root, "robots.txt"), "utf8");
const [builtLicense, sourceLicense] = await Promise.all([
  readFile(resolve(root, "LICENSE"), "utf8"),
  readFile(resolve("..", "LICENSE"), "utf8"),
]);
const runtimeLock = JSON.parse(await readFile(
  resolve("..", "browser-runtime", "runtime-lock.json"),
  "utf8",
));
assert.ok(drowseVersion, "could not resolve the Drowse source version");
const metadata = (name) => {
  const match = new RegExp(`<meta\\s+(?:name|property)="${name}"\\s+content="([^"]+)"\\s*\\/>`).exec(index);
  assert.ok(match, `hosted index is missing ${name}`);
  return match[1];
};
const pageDescription = siteDescription;
const manifestDescription = siteDescription;
const sourceRevision = metadata("drowse-source-revision");
const sourceUrl = metadata("drowse-source-url");
const entryScript = /<script[^>]+src="\/assets\/([^"]+\.js)"/.exec(index)?.[1];
assert.ok(entryScript, "hosted index is missing its entry script");

assert.equal(manifest.id, "/app");
assert.equal(manifest.start_url, "/app");
assert.equal(manifest.scope, "/");
assert.equal(manifest.display, "standalone");
assert.equal(manifest.theme_color, siteAccent);
assert.ok(index.includes(`<meta name="theme-color" media="(prefers-color-scheme: dark)" content="${themeColors.dark}" />`));
assert.ok(index.includes(`<meta name="theme-color" media="(prefers-color-scheme: light)" content="${themeColors.light}" />`));
assert.equal(metadata("og:image:type"), socialImageType);
const { source: themeSource, cspSource } = await themeInitScript();
assert.ok(index.includes(`<script data-ledger-theme-key="drowse.theme">${themeSource}</script>`), "the pre-paint theme script must be inlined with its key");
assert.doesNotMatch(index, /<script src="\/theme-init\.js"/);
assert.doesNotMatch(index, /icons\/tab-/, "no tab-identity icons");
for (const icon of ['href="/favicon.ico"', 'href="/favicon.svg"', 'href="/icons/apple-touch-icon.png"']) assert.ok(index.includes(icon), `index links ${icon}`);
assert.match(index, /<link rel="preload" href="\/assets\/WixMadeforText-normal-latin-[^"]+\.woff2" as="font" type="font\/woff2" crossorigin \/>/);
assert.match(index, /<link rel="preload" href="\/assets\/WixMadeforDisplay-latin-[^"]+\.woff2" as="font" type="font\/woff2" crossorigin \/>/);
assert.equal(metadata("description"), siteDescription);
assert.equal(metadata("og:description"), siteDescription);
assert.equal(metadata("twitter:description"), siteDescription);
assert.equal(metadata("og:image:alt"), socialImageAlt);
assert.equal(metadata("twitter:image:alt"), socialImageAlt);
assert.ok(metadata("og:image").endsWith(socialImagePath));
assert.ok(metadata("twitter:image").endsWith(socialImagePath));
assert.equal(
  manifest.description,
  manifestDescription,
);
assert.deepEqual(
  manifest.icons.map(({ src, sizes, purpose }) => ({ src, sizes, purpose: purpose ?? "any" })),
  [
    { src: "/icons/drowse-192.png", sizes: "192x192", purpose: "any" },
    { src: "/icons/drowse-512.png", sizes: "512x512", purpose: "any" },
    { src: "/icons/drowse-maskable-512.png", sizes: "512x512", purpose: "maskable" },
  ],
);

assert.match(index, /manifest\.webmanifest/);
assert.doesNotMatch(index, /registerSW\.js/);
assert.doesNotMatch(index, /\/src\/main\.ts|\/drowse\/v1|api-key/);
assert.doesNotMatch(index, /__DROWSE_/);
assert.equal(metadata("drowse-release-channel"), release ? "release" : "preview");
assert.equal(metadata("drowse-version"), drowseVersion);
assert.equal(
  metadata("drowse-artifact-source-revision"),
  release
    ? sourceRevision
    : execFileSync("git", ["rev-parse", "HEAD"], {
        cwd: resolve(".."),
        encoding: "utf8",
      }).trim(),
);
const runtimeEngine = `melatonin@${runtimeLock.engine.melatoninVersion}+drowse-core@${runtimeLock.engine.drowseCoreVersion}`;
assert.equal(metadata("drowse-runtime-engine"), runtimeEngine);
assert.equal(metadata("drowse-wire-format"), runtimeLock.wireFormat);
assert.equal(metadata("drowse-artifact-verification"), release ? "verified" : "unverified");
assert.ok(
  index.includes(`content="${pageDescription}"`),
  "hosted index is missing the on-device description",
);
if (release) {
  assert.match(sourceRevision, /^[0-9a-f]{40}$/);
  assert.equal(sourceUrl, `https://github.com/stdlogits/drowse.ai/tree/${sourceRevision}`);
} else {
  assert.equal(sourceRevision, "preview");
  assert.equal(sourceUrl, "https://github.com/stdlogits/drowse.ai");
}
assert.equal(builtLicense, sourceLicense, "hosted build has the wrong AGPL license");
assert.match(serviceWorker, /index\.html/);
assert.match(serviceWorker, /drowse-192\.png/);
assert.match(serviceWorker, /LICENSE/);
assert.match(serviceWorker, /drowse-hosted-on-demand-assets-v1/);
const precacheUrls = [...serviceWorker.matchAll(/\burl:"([^"]+)"/g)].map(match => match[1]);
assert.equal(new Set(precacheUrls).size, precacheUrls.length, "service worker precache entries must be unique");
for (const url of precacheUrls) {
  assert.doesNotMatch(url, /^icons\/tab-|^assets\/gemma-.*\.json$|^recordings\//, `${url} must load on demand, not in the precache`);
}
// /app is precached in place of the shell file it rewrites to (the file's own URL is a 404).
const precacheFile = url => url === "app" ? "app-shell.html" : url;
assert.ok(precacheUrls.includes("app") && !precacheUrls.includes("app-shell.html"), "the app shell must be precached as /app");
const precacheBytes = (await Promise.all(precacheUrls.map(url => stat(resolve(root, precacheFile(url)))))).reduce((sum, file) => sum + file.size, 0);
// drowse-core's wasm (about 900 KB with the grammar and fit surface) loads on demand with the app
// and its workers, and offline setup caches it with them, so the precache stays the landing's.
assert.ok(precacheBytes < 2.2 * 1024 * 1024, `service worker precache grew to ${precacheBytes} bytes`);
assert.doesNotMatch(serviceWorker, /url:"assets\/[^"]+",revision:"/, "content-hashed assets must not carry a revision");
for (const cache of ["drowse-hosted-on-demand-assets-v1", "drowse-hosted-sae-descriptions-v1"]) {
  assert.match(serviceWorker, new RegExp(`cacheName:"${cache}",(?:matchOptions:\\{[^}]*\\},)?plugins:\\[new [A-Za-z_$][\\w$]*\\.ExpirationPlugin\\(`), `${cache} must be bounded`);
}
assert.doesNotMatch(serviceWorker, /the-uncertain-loom/);
assert.doesNotMatch(serviceWorker, /landing-shader|ethereal-orb|\.mp4"/, "the landing is static: no shader, video or orb artwork");
assert.doesNotMatch(serviceWorker, /drowse-hosted-tab-icons|icons\\\/tab-/, "the tab-icon cache left with tab identity");
// The fitting worker runs drowse-core's kernel: the same hashed wasm asset the page and the runtime
// worker load, so one download serves all three.
const coreWasm = (await readdir(resolve(root, "assets"))).filter(name => /^drowse_core_wasm_bg-[A-Za-z0-9_-]+\.wasm$/u.test(name));
assert.equal(coreWasm.length, 1, "hosted build must emit drowse-core's wasm once");
const bundledWorkers = (await readdir(resolve(root, "assets"))).filter(name => /^fitting\.worker-.*\.js$/.test(name));
assert.equal(bundledWorkers.length, 1, "hosted build must contain one fitting worker");
// The runtime worker starts the fitting worker by its hashed name: that name must be the emitted file
// (production once shipped a runtime worker naming a fitting worker the build had dropped).
const runtimeWorkerNames = (await readdir(resolve(root, "assets"))).filter(name => /^browser\.worker-[A-Za-z0-9_-]+\.js$/u.test(name));
assert.equal(runtimeWorkerNames.length, 1, "hosted build must contain one browser runtime worker");
assert.deepEqual(
  [...new Set((await readFile(resolve(root, "assets", runtimeWorkerNames[0]), "utf8")).match(/fitting\.worker-[A-Za-z0-9_-]+\.js/gu) ?? [])],
  bundledWorkers,
  "the runtime worker must start the emitted fitting worker",
);
assert.ok(
  (await readFile(resolve(root, "assets", bundledWorkers[0]), "utf8")).includes(coreWasm[0]),
  "the fitting worker must load drowse-core's wasm",
);
assert.doesNotMatch(serviceWorker, /huggingface|cdn\.hf\.co|model-.*\.safetensors/i);
if (release) {
  assert.doesNotMatch(headers.split(/\n\s*\n/)[0], /X-Robots-Tag:\s*noindex/i);
  assert.match(headers, /\/app\n  X-Robots-Tag: noindex, follow/);
  const origin = new URL(/<link rel="canonical" href="([^"]+)"/.exec(index)[1]).origin;
  assert.equal(robots, releaseRobots(origin));
  const resources = agentResources(origin);
  for (const path of agentCatalogPaths) {
    assert.equal(await readFile(resolve(root, path.slice(1)), "utf8"), resources.get(path.slice(1)), `${path} must describe the exact released skill`);
  }
} else {
  assert.match(headers, /X-Robots-Tag: noindex, nofollow/);
  assert.match(robots, /^User-agent: \*\nDisallow: \/\n$/);
}
assert.ok(headers.includes(`script-src 'self' ${cspSource}`), "CSP must allow exactly the inlined theme script");
for (const required of [
  "Strict-Transport-Security: max-age=31536000",
  "Content-Security-Policy-Report-Only: require-trusted-types-for 'script'",
  "Cross-Origin-Opener-Policy: same-origin",
  "Cross-Origin-Embedder-Policy: require-corp",
  "Cross-Origin-Resource-Policy: same-origin",
  "Content-Security-Policy:",
  "frame-ancestors 'none'",
  "object-src 'none'",
  "Permissions-Policy:",
  "Referrer-Policy: no-referrer",
  "X-Content-Type-Options: nosniff",
  "X-Frame-Options: DENY",
]) {
  assert.ok(headers.includes(required), `hosted headers are missing ${required}`);
}

const expectedConnectSrc = `connect-src 'self' ${hostedConnectOrigins().join(" ")};`;
assert.ok(
  headers.includes(expectedConnectSrc),
  `hosted connect-src must name exactly the download and description origins: ${expectedConnectSrc}`,
);
assert.doesNotMatch(headers, /connect-src[^;]*https:\/\/\*/);
assert.match(headers, /\/assets\/\*[\s\S]*Cache-Control: public, max-age=31536000, immutable/);
assert.ok(headers.includes("/icons/*\n  Cache-Control: public, max-age=86400, stale-while-revalidate=604800"), "/icons/* must revalidate");
assert.doesNotMatch(headers, /^\/(?:video|images)\/\*/m, "no rules for the landing's retired video and artwork");
assert.ok(headers.includes("/social/*\n  ! Cross-Origin-Resource-Policy\n  Cross-Origin-Resource-Policy: cross-origin"), "share images must be embeddable by other sites");
const thirdPartyLicenses = await readFile(resolve(root, "third-party-licenses.txt"), "utf8");
for (const name of ["@stdlogits/melatonin", "svelte", "workbox-core"]) {
  assert.ok(thirdPartyLicenses.includes(`\n${name} `), `third-party notices must cover ${name}`);
}
assert.match(thirdPartyLicenses, /@stdlogits\/melatonin [^\n]+\nLicense: MIT/);
assert.match(thirdPartyLicenses, /--- dist\/NOTICE ---\nTHIRD-PARTY SOFTWARE NOTICES[\s\S]*Rust Crates Bundled in dist\/wasm\/melatonin_wasm_bg\.wasm/, "third-party notices must carry melatonin's bundled crates");
assert.match(thirdPartyLicenses, /drowse-core wasm \(in @stdlogits\/drowse[\s\S]*Third-party notices for drowse-core's wasm build/, "third-party notices must carry drowse-core's wasm crates");
assert.doesNotMatch(thirdPartyLicenses, /web-llm|mlc-ai|Apache TVM/i, "third-party notices still name the retired WebLLM engine");
for (const path of ["/sw.js", "/manifest.webmanifest"]) {
  assert.ok(
    headers.includes(`${path}\n  Cache-Control: no-cache`),
    `${path} must revalidate so PWA updates are discoverable`,
  );
}

for (const icon of ["drowse-192.png", "drowse-512.png", "drowse-maskable-512.png"]) {
  const iconStat = await stat(resolve(root, "icons", icon));
  assert.ok(iconStat.size > 1_000, `${icon} is unexpectedly small`);
}

const assets = await readdir(resolve(root, "assets"));
assert.ok(assets.some((name) => name.endsWith(".woff2")), "hosted build is missing its local font");
assert.ok(assets.some((name) => name.endsWith(".css")), "hosted build is missing extracted CSS");
const runtimeWorkers = assets.filter((name) => /^browser\.worker-[A-Za-z0-9_-]+\.js$/u.test(name));
const engineChunks = assets.filter((name) => /^drowse-melatonin-[A-Za-z0-9_-]+\.js$/u.test(name));
const engineWasm = assets.filter((name) => /^melatonin_wasm_bg-[A-Za-z0-9_-]+\.wasm$/u.test(name));
assert.ok(!assets.some((name) => /web-?llm|mlc|tvm/iu.test(name)), "hosted build still emits a WebLLM/MLC asset");
const landingChunks = assets.filter((name) => /^LandingRoot-[A-Za-z0-9_-]+\.js$/u.test(name));
assert.ok(!assets.some((name) => /^(?:heroShaderRuntime|typescript)-/u.test(name)), "the landing ships no shader renderer");
assert.equal(runtimeWorkers.length, 1, "hosted build must contain one browser runtime worker");
assert.equal(engineChunks.length, 1, "hosted build must split the melatonin engine from onboarding");
assert.equal(engineWasm.length, 1, "hosted build must emit melatonin's wasm once");
assert.ok(
  (await readFile(resolve(root, "assets", engineChunks[0]), "utf8")).includes(engineWasm[0]),
  "the melatonin chunk must load the emitted melatonin wasm",
);
assert.equal(landingChunks.length, 1, "hosted build must split the landing route from the app");
assert.ok(
  ![...engineChunks, ...engineWasm].some((name) => serviceWorker.includes(`url:"assets/${name}"`)),
  "hosted service worker must not download the melatonin engine before the user loads a model",
);
assert.ok(
  !serviceWorker.includes(`url:"assets/${runtimeWorkers[0]}"`),
  "hosted service worker must not download the browser worker on the landing page",
);
for (const pattern of [
  /^App-.*\.(?:css|js)$/u, /^fitting\.worker-.*\.js$/u, /^drowse_core_wasm_bg-.*\.wasm$/u, /^melatonin_wasm_bg-.*\.wasm$/u,
  /^(?:worker-inbox|runtime-shared|melatoninBackend|drowse-melatonin)-.*\.js$/u,
]) {
  for (const name of assets.filter((asset) => pattern.test(asset))) {
    assert.ok(
      !serviceWorker.includes(`url:"assets/${name}"`),
      `hosted service worker must not precache on-demand asset ${name}`,
    );
  }
}
assert.ok(
  (await stat(resolve(root, "assets", entryScript))).size < 10 * 1024,
  "the route entry eagerly bundles hosted application code",
);
assert.ok(
  (await stat(resolve(root, "assets", landingChunks[0]))).size < 50 * 1024,
  "the landing route eagerly bundles hosted application code",
);
assert.ok(
  (await stat(resolve(root, "assets", engineChunks[0]))).size <= 8 * 1024 * 1024,
  "the melatonin engine chunk exceeds the hosted service worker precache limit",
);
assert.ok(
  (await stat(resolve(root, "assets", runtimeWorkers[0]))).size < 2 * 1024 * 1024,
  "browser onboarding worker eagerly bundled the melatonin engine",
);
// The worker imports the engine on demand: its lazy backend chunk (melatoninBackend-*, the
// backend's own modules) imports melatonin's package chunk, and nothing the worker loads at start
// (its entry and the code it shares with the backend, runtime-shared-*) imports either. Code the
// two share stays out of the lazy chunks.
const backendChunks = assets.filter((name) => /^melatoninBackend-[A-Za-z0-9_-]+\.js$/u.test(name));
const sharedChunks = assets.filter((name) => /^runtime-shared-[A-Za-z0-9_-]+\.js$/u.test(name));
assert.equal(backendChunks.length, 1, "hosted build must split the melatonin backend into one lazy chunk");
assert.ok(sharedChunks.length <= 1, "the runtime worker shares one chunk with its lazy backend");
const quoted = (name) => [`\"`, "'", "`"].map((quote) => `${quote}./${name}${quote}`);
const staticallyImports = (source, name) => quoted(name).some((specifier) =>
  new RegExp(`(?:^|[;}\\s])import[^(]*?from\\s*${escapeRegExp(specifier)}`).test(source)
);
const runtimeWorkerSource = await readFile(resolve(root, "assets", runtimeWorkers[0]), "utf8");
// The worker must listen before anything awaits at top level: runtime-shared ends in drowse-core's
// wasm init, and a chunk's imports run before its own code, so the early-message inbox is a chunk
// of its own that the entry imports first and that imports nothing itself.
const inboxChunks = assets.filter((name) => /^worker-inbox-[A-Za-z0-9_-]+\.js$/u.test(name));
assert.equal(inboxChunks.length, 1, "hosted build must put the worker's early-message inbox in one chunk");
const firstImport = runtimeWorkerSource.match(/^\s*import\s*(?:[^"'`(]*?from\s*)?(["'`])\.\/([^"'`]+)\1/u);
assert.equal(firstImport?.[2], inboxChunks[0], "the runtime worker must import its early-message inbox before any other chunk");
const inboxSource = await readFile(resolve(root, "assets", inboxChunks[0]), "utf8");
assert.doesNotMatch(inboxSource, /(?:^|[;}\s])import\b/u, "the early-message inbox chunk must import nothing");
assert.match(inboxSource, /addEventListener\(\s*["'`]message["'`]/u, "the early-message inbox chunk must listen for messages");
for (const startup of [runtimeWorkers[0], ...sharedChunks]) {
  const source = await readFile(resolve(root, "assets", startup), "utf8");
  for (const lazy of [...engineChunks, ...backendChunks]) {
    assert.ok(!staticallyImports(source, lazy), `${startup} statically imports the melatonin engine (${lazy})`);
  }
}
const lazyTargets = [...runtimeWorkerSource.matchAll(/import\(\s*(["'`])\.\/([^"'`]+)\1\s*\)/gu)].map((match) => match[2]);
assert.deepEqual(lazyTargets, backendChunks, "browser worker does not lazy-load the melatonin backend chunk");
assert.ok(
  staticallyImports(await readFile(resolve(root, "assets", backendChunks[0]), "utf8"), engineChunks[0]),
  "the melatonin backend chunk must import melatonin's package chunk",
);
let hasUpdatePrompt = false;
let bundledSource = "";
for (const name of assets.filter((asset) => asset.endsWith(".js"))) {
  const source = await readFile(resolve(root, "assets", name), "utf8");
  bundledSource += source;
  if (source.includes("A Drowse update is ready.")) hasUpdatePrompt = true;
  assert.doesNotMatch(source, /\/drowse\/v1|DROWSE_API_KEY/);
  assert.doesNotMatch(source, /@huggingface\/transformers/);
  // The retired engine's cache names stay (legacy storage cleanup); its code must not.
  assert.doesNotMatch(source, /MLCEngine|@mlc-ai\/web-llm|tvmjs\.instantiate/u, `${name} still carries the retired WebLLM engine`);
}
assert.doesNotMatch(bundledSource, /browser-preview|["']browser-v1["']/);
for (const identity of [
  drowseVersion,
  metadata("drowse-artifact-source-revision"),
  runtimeEngine,
  runtimeLock.wireFormat,
]) {
  assert.ok(bundledSource.includes(identity), `hosted artifact provenance is missing ${identity}`);
}
assert.equal(hasUpdatePrompt, true, "hosted build is missing its prompt-style update UI");
assert.ok(bundledSource.includes(sourceUrl), "hosted UI does not expose the exact source URL");
assert.ok(bundledSource.includes("GNU AGPL v3 or later"), "hosted UI is missing its license notice");
assert.ok(
  bundledSource.includes("Open source. Inference and saved work stay on your device."),
  "hosted landing page is missing its local-compute promise",
);

console.log(`Hosted ${release ? "release" : "preview"} shell build passed`);

function escapeRegExp(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
}
