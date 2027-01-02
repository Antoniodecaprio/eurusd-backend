export type JsonPayload = Record<string, any>;
export type FetchJson = typeof fetch;

/**
 * Fetch JSON with an optional total deadline. Provider Evidence alone enables
 * one retry for an immediate network-level TypeError; HTTP failures, aborts
 * and slow transport failures are terminal.
 */
export async function requestJson(
  path: string,
  apiBase: string,
  timeoutMs?: number,
  fetchImpl: FetchJson = fetch,
): Promise<JsonPayload> {
  const requestUrl = path.startsWith('/api/') ? path : apiBase + path;
  const startedAt = Date.now();
  const totalTimeoutMs = timeoutMs ?? 0;
  let attempt = 0;

  while (true) {
    const elapsedMs = Date.now() - startedAt;
    const remainingMs = timeoutMs === undefined ? undefined : timeoutMs - elapsedMs;
    if (remainingMs !== undefined && remainingMs <= 0) {
      throw new Error('Request timed out after ' + Math.ceil(totalTimeoutMs / 1000) + ' seconds');
    }

    const controller = remainingMs === undefined ? undefined : new AbortController();
    const timeoutId = controller
      ? setTimeout(() => controller.abort(), remainingMs)
      : undefined;

    try {
      const response = await fetchImpl(requestUrl, {
        headers: { Accept: 'application/json' },
        ...(controller ? { signal: controller.signal } : {}),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = payload?.detail;
        const message = typeof detail === 'string'
          ? detail
          : detail ? JSON.stringify(detail) : 'HTTP ' + response.status;
        throw new Error(message);
      }
      return payload;
    } catch (error) {
      if (controller?.signal.aborted) {
        throw new Error('Request timed out after ' + Math.ceil(totalTimeoutMs / 1000) + ' seconds');
      }

      const immediateTransportFailure = (
        timeoutMs !== undefined &&
        path.includes('/v6/provider-evidence') &&
        error instanceof TypeError &&
        Date.now() - startedAt <= 2_000 &&
        attempt === 0
      );
      if (immediateTransportFailure) {
        attempt += 1;
        const retryDelayMs = 500;
        if (Date.now() - startedAt + retryDelayMs >= totalTimeoutMs) {
          throw new Error('Request timed out after ' + Math.ceil(totalTimeoutMs / 1000) + ' seconds');
        }
        await new Promise((resolve) => setTimeout(resolve, retryDelayMs));
        continue;
      }
      throw error;
    } finally {
      if (timeoutId !== undefined) clearTimeout(timeoutId);
    }
  }
}
