export interface Env {
  ASSETS: { fetch(request: Request): Promise<Response> };
  V6_API_BASE_URL: string;
  V6_SYNTHETIC_API_KEY: string;
}

const CHART_PATH = "/api/v6/synthetic-fx/chart-analysis";
const LIVE_PATH = "/api/v6/synthetic-fx/live";
const FORECAST_PATH = "/api/v6/research/currency-forecast";
const TWELVE_LIVE_PATH = "/api/v6/live/twelvedata";
const ALLOWED_PATHS = new Set([CHART_PATH, LIVE_PATH, FORECAST_PATH, TWELVE_LIVE_PATH]);
const ALLOWED_ROUTES = new Set(["GBP", "JPY", "CHF"]);
const ALLOWED_TIMEFRAMES = new Set(["M15", "H1", "H4", "D1"]);

function json(body: Record<string, unknown>, status: number): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "private, no-store",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const incoming = new URL(request.url);
    if (!ALLOWED_PATHS.has(incoming.pathname)) return env.ASSETS.fetch(request);
    if (request.method !== "GET") return json({ detail: "method_not_allowed" }, 405);
    if (!env.V6_API_BASE_URL) return json({ detail: "chart_data_proxy_not_configured" }, 503);

    const requiresSyntheticKey = incoming.pathname === CHART_PATH || incoming.pathname === LIVE_PATH || incoming.pathname === TWELVE_LIVE_PATH;
    if (requiresSyntheticKey && !env.V6_SYNTHETIC_API_KEY) {
      return json({ detail: "synthetic_chart_proxy_secret_not_configured" }, 503);
    }

    let upstream: URL;
    if (incoming.pathname === CHART_PATH) {
      const provider = (incoming.searchParams.get("provider") || "currency_derived").toLowerCase();
      const route = (incoming.searchParams.get("route") || "GBP").toUpperCase();
      const timeframe = (incoming.searchParams.get("timeframe") || "H1").toUpperCase();
      const historyMode = (incoming.searchParams.get("history_mode") || "biquote").toLowerCase();
      const limit = Number(incoming.searchParams.get("limit") || "5000");
      if (!["currency_derived", "twelve_data", "dukascopy"].includes(provider)) {
        return json({ detail: "provider_must_be_currency_derived_twelve_data_or_dukascopy" }, 400);
      }
      if (provider === "currency_derived" && !ALLOWED_ROUTES.has(route)) {
        return json({ detail: "route_must_be_GBP_JPY_or_CHF_for_currency_derived_data" }, 400);
      }
      if (provider === "currency_derived" && !["biquote", "component_history"].includes(historyMode)) {
        return json({ detail: "history_mode_must_be_biquote_or_component_history" }, 400);
      }
      if (!ALLOWED_TIMEFRAMES.has(timeframe)) {
        return json({ detail: "timeframe_must_be_M15_H1_H4_or_D1" }, 400);
      }
      if (!Number.isInteger(limit) || limit < 1 || limit > 5000) {
        return json({ detail: "limit_must_be_an_integer_from_1_to_5000" }, 400);
      }
      upstream = new URL("/v6/synthetic-fx/chart-analysis", env.V6_API_BASE_URL);
      upstream.searchParams.set("provider", provider);
      if (provider === "currency_derived") {
        upstream.searchParams.set("route", route);
        upstream.searchParams.set("history_mode", historyMode);
      }
      upstream.searchParams.set("timeframe", timeframe);
      upstream.searchParams.set("limit", String(limit));
    } else if (incoming.pathname === TWELVE_LIVE_PATH) {
      upstream = new URL("/v6/live/twelvedata", env.V6_API_BASE_URL);
    } else if (incoming.pathname === LIVE_PATH) {
      const route = (incoming.searchParams.get("route") || "GBP").toUpperCase();
      if (!ALLOWED_ROUTES.has(route)) return json({ detail: "route_must_be_GBP_JPY_or_CHF" }, 400);
      upstream = new URL("/v6/synthetic-fx/live", env.V6_API_BASE_URL);
    } else {
      const timeframe = (incoming.searchParams.get("timeframe") || "H1").toUpperCase();
      const horizon = Number(incoming.searchParams.get("horizon_bars") || "72");
      if (!ALLOWED_TIMEFRAMES.has(timeframe) || !Number.isInteger(horizon) || horizon < 1 || horizon > 240) {
        return json({ detail: "invalid_currency_forecast_timeframe_or_horizon" }, 400);
      }
      upstream = new URL("/v6/research/currency-forecast", env.V6_API_BASE_URL);
      upstream.searchParams.set("timeframe", timeframe);
      upstream.searchParams.set("horizon_bars", String(horizon));
    }

    let response: Response;
    try {
      const headers = new Headers({ Accept: "application/json" });
      if (requiresSyntheticKey) headers.set("X-V6-Synthetic-Key", env.V6_SYNTHETIC_API_KEY);
      response = await fetch(upstream.toString(), { method: "GET", headers, redirect: "error" });
    } catch {
      return json({ detail: "v6_chart_backend_unreachable" }, 502);
    }

    const headers = new Headers(response.headers);
    headers.set("Cache-Control", "private, no-store");
    headers.set("X-Content-Type-Options", "nosniff");
    headers.delete("Set-Cookie");
    return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
  },
};
