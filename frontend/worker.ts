export interface Env {
  ASSETS: { fetch(request: Request): Promise<Response> };
  V6_API_BASE_URL: string;
  V6_SYNTHETIC_API_KEY: string;
}

const CHART_PATH = "/api/v6/synthetic-fx/chart-analysis";
const ALLOWED_ROUTES = new Set(["GBP", "JPY", "CHF"]);
const ALLOWED_TIMEFRAMES: Record<string, Set<string>> = {
  currency_derived: new Set(["M15", "H1", "H4", "D1"]),
  twelve_data: new Set(["M15", "H1", "H4", "D1"]),
  dukascopy: new Set(["M15", "H1", "H4", "D1"]),
};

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
    if (incoming.pathname !== CHART_PATH) {
      return env.ASSETS.fetch(request);
    }

    if (request.method !== "GET") {
      return json({ detail: "method_not_allowed" }, 405);
    }
    if (!env.V6_API_BASE_URL || !env.V6_SYNTHETIC_API_KEY) {
      return json({ detail: "chart_data_proxy_not_configured" }, 503);
    }

    const provider = (incoming.searchParams.get("provider") || "currency_derived").toLowerCase();
    const route = (incoming.searchParams.get("route") || "GBP").toUpperCase();
    const timeframe = (incoming.searchParams.get("timeframe") || "H1").toUpperCase();
    const limit = Number(incoming.searchParams.get("limit") || "500");
    if (!Object.prototype.hasOwnProperty.call(ALLOWED_TIMEFRAMES, provider)) {
      return json({ detail: "provider_must_be_currency_derived_twelve_data_or_dukascopy" }, 400);
    }
    if (provider === "currency_derived" && !ALLOWED_ROUTES.has(route)) {
      return json({ detail: "route_must_be_GBP_JPY_or_CHF_for_currency_derived_data" }, 400);
    }
    if (!ALLOWED_TIMEFRAMES[provider].has(timeframe)) {
      return json({ detail: provider + "_timeframe_must_be_" + [...ALLOWED_TIMEFRAMES[provider]].join("_") }, 400);
    }
    if (!Number.isInteger(limit) || limit < 1 || limit > 5000) {
      return json({ detail: "limit_must_be_an_integer_from_1_to_5000" }, 400);
    }

    const upstream = new URL("/v6/synthetic-fx/chart-analysis", env.V6_API_BASE_URL);
    upstream.searchParams.set("provider", provider);
    if (provider === "currency_derived") upstream.searchParams.set("route", route);
    upstream.searchParams.set("timeframe", timeframe);
    upstream.searchParams.set("limit", String(limit));

    let response: Response;
    try {
      response = await fetch(upstream.toString(), {
        method: "GET",
        headers: {
          Accept: "application/json",
          "X-V6-Synthetic-Key": env.V6_SYNTHETIC_API_KEY,
        },
        redirect: "error",
      });
    } catch {
      return json({ detail: provider + "_chart_backend_unreachable" }, 502);
    }

    const headers = new Headers(response.headers);
    headers.set("Cache-Control", "private, no-store");
    headers.set("X-Content-Type-Options", "nosniff");
    headers.delete("Set-Cookie");
    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers,
    });
  },
};
