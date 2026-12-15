// First: it holds the page's messages while the rest of the graph loads (see workerInbox).
import { releaseEarlyMessages } from "./workerInbox";
import { BrowserDrowseArchiveService } from "../artifacts/service";
import { HostedRuntimeWorker } from "./worker";
import { createLazyBrowserModelBackend } from "./browserModelBackend";

const artifacts = new BrowserDrowseArchiveService();

new HostedRuntimeWorker(
  globalThis as unknown as import("./worker").WorkerScopeLike,
  {
    artifactService: artifacts,
    modelBackend: createLazyBrowserModelBackend(
      () => import("./melatonin/melatoninBackend"),
      artifacts,
    ),
  },
);
releaseEarlyMessages();
