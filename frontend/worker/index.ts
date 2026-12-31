// Cloudflare Worker: serves the site and forwards /api/* to the Render backend,
// adding the secret key on the server so it never reaches the browser.
interface Env {
  ASSETS: { fetch(request: Request): Promise<Response> };
  API_ORIGIN: string;
  V6_SYNTHETIC_API_KEY?: string;
}
const ALLOWED = ['/v6/chart-candles', '/v6/synthetic-fx/candles', '/v6/synthetic-fx/live', '/v6/research/currency-forecast'];

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (!url.pathname.startsWith('/api/')) return env.ASSETS.fetch(request);
    const path = url.pathname.slice(4);
    if (request.method !== 'GET' || !ALLOWED.includes(path)) return Response.json({ detail: 'Not found' }, { status: 404 });
    const headers = new Headers({ Accept: 'application/json' });
    if (path.startsWith('/v6/synthetic-fx/') && env.V6_SYNTHETIC_API_KEY) headers.set('x-v6-synthetic-key', env.V6_SYNTHETIC_API_KEY);
    try {
      const upstream = await fetch(env.API_ORIGIN + path + url.search, { headers });
      return new Response(upstream.body, { status: upstream.status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store' } });
    } catch {
      return Response.json({ detail: 'The forecasting server could not be reached' }, { status: 502 });
    }
  },
};
