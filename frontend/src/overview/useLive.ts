import { useCallback, useEffect, useRef, useState } from 'react';
import type { Json } from './data';

export type Live = { data: Json | null; error: string | null; at: number | null };

/** Poll one read-only endpoint while the page is visible. The last good answer is kept on failure. */
export function useLive(url: string, everyMs: number, refreshSignal: number): Live {
  const [state, setState] = useState<Live>({ data: null, error: null, at: null });
  const busy = useRef(false);
  const last = useRef(0);
  const load = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    last.current = Date.now();
    const abort = new AbortController();
    const timer = window.setTimeout(() => abort.abort(), 60000);
    try {
      const response = await fetch(url, { headers: { Accept: 'application/json' }, signal: abort.signal });
      const body = await response.json();
      if (!response.ok) throw new Error(typeof body?.detail === 'string' ? body.detail : 'HTTP ' + response.status);
      setState({ data: body, error: null, at: Date.now() });
    } catch (error) {
      const message = abort.signal.aborted ? 'Timed out' : error instanceof Error ? error.message : 'Request failed';
      setState((previous) => ({ ...previous, error: message }));
    } finally {
      window.clearTimeout(timer);
      busy.current = false;
    }
  }, [url]);

  useEffect(() => {
    void load();
    const tick = window.setInterval(() => { if (!document.hidden) void load(); }, everyMs);
    const wake = () => { if (!document.hidden && Date.now() - last.current >= everyMs) void load(); };
    document.addEventListener('visibilitychange', wake);
    return () => { window.clearInterval(tick); document.removeEventListener('visibilitychange', wake); };
  }, [load, everyMs, refreshSignal]);

  return state;
}
