import test from 'node:test';
import assert from 'node:assert/strict';
import { requestJson } from '../src/providerEvidenceRequest.ts';

const providerPath = '/v6/provider-evidence?timeframe=H1';
const apiBase = 'https://example.test';

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

test('Provider Evidence retries one immediate network TypeError and succeeds', async () => {
  let calls = 0;
  const started = Date.now();
  const fetcher = async () => {
    calls += 1;
    if (calls === 1) throw new TypeError('Failed to fetch');
    return jsonResponse({ retrieval_state: 'partial' });
  };

  const result = await requestJson(providerPath, apiBase, 3_000, fetcher);

  assert.equal(calls, 2);
  assert.equal(result.retrieval_state, 'partial');
  assert.ok(Date.now() - started >= 450, 'retry must preserve the 500ms backoff');
});

test('Provider Evidence does not retry an HTTP error', async () => {
  let calls = 0;
  const fetcher = async () => {
    calls += 1;
    return jsonResponse({ detail: 'Yahoo HTTP 429' }, 429);
  };

  await assert.rejects(
    requestJson(providerPath, apiBase, 3_000, fetcher),
    /Yahoo HTTP 429/,
  );
  assert.equal(calls, 1);
});

test('Provider Evidence does not retry a transport failure outside the immediate window', async () => {
  let calls = 0;
  const realNow = Date.now;
  let fakeNow = 10_000;
  Date.now = () => fakeNow;
  try {
    const fetcher = async () => {
      calls += 1;
      fakeNow += 2_001;
      throw new TypeError('late network failure');
    };
    await assert.rejects(
      requestJson(providerPath, apiBase, 5_000, fetcher),
      /late network failure/,
    );
    assert.equal(calls, 1);
  } finally {
    Date.now = realNow;
  }
});

test('Provider Evidence timeout is terminal and does not retry an aborted request', async () => {
  let calls = 0;
  const fetcher = async (_url, init) => {
    calls += 1;
    return await new Promise((_resolve, reject) => {
      init.signal.addEventListener('abort', () => {
        reject(new DOMException('The operation was aborted.', 'AbortError'));
      }, { once: true });
    });
  };

  await assert.rejects(
    requestJson(providerPath, apiBase, 25, fetcher),
    /Request timed out after 1 seconds/,
  );
  assert.equal(calls, 1);
});

test('retry delay remains inside the original total deadline', async () => {
  let calls = 0;
  const fetcher = async () => {
    calls += 1;
    throw new TypeError('Failed to fetch');
  };

  await assert.rejects(
    requestJson(providerPath, apiBase, 250, fetcher),
    /Request timed out after 1 seconds/,
  );
  assert.equal(calls, 1);
});
