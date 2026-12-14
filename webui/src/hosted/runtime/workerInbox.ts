// A module worker runs, and its message queue opens, as soon as its module graph starts evaluating.
// The runtime worker's graph awaits at top level (the steering grammar loads drowse-core's wasm), so
// the runtime starts listening only after that await, and a message the page posts meanwhile would
// arrive with no listener and be dropped. A worker entry imports this module first, before anything
// that awaits: it holds those messages, and `releaseEarlyMessages` hands them, in order, to the
// listener the runtime has installed by then.

const held: MessageEvent[] = [];
const hold = (event: Event) => {
  held.push(event as MessageEvent);
};
globalThis.addEventListener("message", hold);

/** Stops holding and redelivers what arrived before the runtime listened. Call it right after the
 *  runtime installs its listener, in the same task, so later messages follow these. */
export function releaseEarlyMessages(): void {
  globalThis.removeEventListener("message", hold);
  for (const event of held.splice(0)) {
    globalThis.dispatchEvent(new MessageEvent("message", { data: event.data, ports: [...event.ports] }));
  }
}
