/** The open thread lives in the URL hash (`#/t/<id>`): it works under any URL prefix and
 * needs no server route. A thread gets its URL when its first run starts. */

export function threadFromHash(hash: string): string | null {
  const id = /^#\/t\/([\w-]+)$/.exec(hash)?.[1];
  return id ?? null;
}

export function hashForThread(id: string | null): string {
  return id ? `#/t/${id}` : "";
}

/** Point the URL at a thread (or at the home page with null); a new history entry, so Back works. */
export function showThread(id: string | null): void {
  if (threadFromHash(window.location.hash) === id) return;
  window.history.pushState(null, "", hashForThread(id) || window.location.pathname + window.location.search);
}
