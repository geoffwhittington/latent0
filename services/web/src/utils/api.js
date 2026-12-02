const API_BASE = (import.meta.env.VITE_API_BASE || '/api').replace(/\/$/, '');

async function request(path, { method = 'GET', token, body, signal } = {}) {
  const headers = {};
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }

  const res = await fetch(`${API_BASE}${path}`, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  });

  const text = await res.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { raw: text };
    }
  }

  if (!res.ok) {
    const message =
      data?.error?.message ||
      data?.message ||
      `Request failed (${res.status})`;
    const err = new Error(message);
    err.status = res.status;
    err.data = data;
    throw err;
  }

  return data;
}

export function getHealth() {
  return request('/health');
}

export function registerAccount(email) {
  return request('/v1/users', {
    method: 'POST',
    body: email ? { email } : {},
  });
}

export function startTotpRegistration(email, password) {
  return request('/v1/auth/register/start', {
    method: 'POST',
    body: { email, password },
  });
}

export function completeTotpRegistration(registration_id, code) {
  return request('/v1/auth/register/complete', {
    method: 'POST',
    body: { registration_id, code },
  });
}

export function discoverAuth(email) {
  return request('/v1/auth/discover', {
    method: 'POST',
    body: { email },
  });
}

export function loginWithPassword(email, password) {
  return request('/v1/auth/login/password', {
    method: 'POST',
    body: { email, password },
  });
}

export function verifyLogin2fa(challenge_id, code) {
  return request('/v1/auth/login/2fa', {
    method: 'POST',
    body: { challenge_id, code },
  });
}

export function changePassword(userToken, current_password, new_password) {
  return request('/v1/auth/password/change', {
    method: 'POST',
    token: userToken,
    body: current_password ? { current_password, new_password } : { new_password },
  });
}

export function getDeleteAccountPreview(userToken) {
  return request('/v1/me/delete-preview', {
    token: userToken,
  });
}

export function deleteAccount(userToken, { confirm, password } = {}) {
  return request('/v1/me', {
    method: 'DELETE',
    token: userToken,
    body: password ? { confirm, password } : { confirm },
  });
}

export function setupTotp(userToken) {
  return request('/v1/auth/totp/setup', {
    method: 'POST',
    token: userToken,
    body: {},
  });
}

export function confirmTotp(userToken, secret, code) {
  return request('/v1/auth/totp/confirm', {
    method: 'POST',
    token: userToken,
    body: { secret, code },
  });
}

export function requestMagicLink(email, create = false) {
  return request('/v1/auth/magic-link', {
    method: 'POST',
    body: { email, create },
  });
}

export function verifyMagicLink(token) {
  return request('/v1/auth/verify', {
    method: 'POST',
    body: { token },
  });
}

export function getMe(userToken) {
  return request('/v1/me', { token: userToken });
}

export function listApiTokens(userToken) {
  return request('/v1/api-tokens', { token: userToken });
}

export function createApiToken(userToken, label) {
  return request('/v1/api-tokens', {
    method: 'POST',
    token: userToken,
    body: { label },
  });
}

export function revokeApiToken(userToken, tokenId) {
  return request(`/v1/api-tokens/${encodeURIComponent(tokenId)}`, {
    method: 'DELETE',
    token: userToken,
  });
}

export function createContributorToken(userToken, label) {
  return request('/v1/contributor-tokens', {
    method: 'POST',
    token: userToken,
    body: { label },
  });
}

export function listWorkers(token) {
  return request('/v1/workers', { token });
}

export function getWorker(userToken, workerId) {
  return request(`/v1/workers/${encodeURIComponent(workerId)}`, { token: userToken });
}

export function createWorker(userToken, payload) {
  return request('/v1/workers', {
    method: 'POST',
    token: userToken,
    body: payload,
  });
}

export function updateWorker(userToken, workerId, payload) {
  return request(`/v1/workers/${encodeURIComponent(workerId)}`, {
    method: 'PATCH',
    token: userToken,
    body: payload,
  });
}

export function rotateWorkerToken(userToken, workerId) {
  return request(`/v1/workers/${encodeURIComponent(workerId)}/rotate-token`, {
    method: 'POST',
    token: userToken,
  });
}

export function listWorkerGroups(token) {
  return request('/v1/worker-groups', { token });
}

export function createWorkerGroup(userToken, payload) {
  return request('/v1/worker-groups', {
    method: 'POST',
    token: userToken,
    body: payload,
  });
}

export function getWorkerGroup(token, groupId) {
  return request(`/v1/worker-groups/${encodeURIComponent(groupId)}`, { token });
}

export function deleteWorkerGroup(userToken, groupId) {
  return request(`/v1/worker-groups/${encodeURIComponent(groupId)}`, {
    method: 'DELETE',
    token: userToken,
  });
}

export function getEarnings(userToken, days = 30) {
  return request(`/v1/earnings?days=${encodeURIComponent(days)}`, { token: userToken });
}

export function getPayoutAccount(userToken) {
  return request('/v1/payout-account', { token: userToken });
}

export function savePayoutAccount(userToken, payload) {
  return request('/v1/payout-account', {
    method: 'PUT',
    token: userToken,
    body: payload,
  });
}

export function listModels(apiToken) {
  return request('/v1/models', { token: apiToken });
}

export async function chatCompletion(
  apiToken,
  { model, messages, max_tokens = 64, stream = false },
  onDelta,
  signal
) {
  if (!stream) {
    return request('/v1/chat/completions', {
      method: 'POST',
      token: apiToken,
      body: {
        model,
        messages,
        max_tokens,
        temperature: 0.0,
        stream: false,
      },
      signal,
    });
  }

  const res = await fetch(`${API_BASE}/v1/chat/completions`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiToken}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model,
      messages,
      max_tokens,
      temperature: 0.0,
      stream: true,
    }),
    signal,
  });

  if (!res.ok) {
    const text = await res.text();
    let msg = `Request failed (${res.status})`;
    try {
      const parsed = JSON.parse(text);
      msg = parsed?.error?.message || msg;
    } catch {
      if (text) msg = text;
    }
    throw new Error(msg);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let fullContent = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (payload === '[DONE]') {
        return { content: fullContent };
      }
      try {
        const chunk = JSON.parse(payload);
        const delta = chunk?.choices?.[0]?.delta?.content || '';
        if (delta) {
          fullContent += delta;
          if (onDelta) onDelta(delta, fullContent);
        }
      } catch {
        // ignore partial keepalive lines
      }
    }
  }

  return { content: fullContent };
}

export function getApiBaseDisplay() {
  if (typeof window === 'undefined') return 'https://api.latent0.ai/v1';
  if (API_BASE.startsWith('http')) return `${API_BASE}/v1`;
  return `${window.location.origin}${API_BASE}/v1`;
}

// Public, aggregated network telemetry (no authentication; see docs/NETWORK_TELEMETRY.md)
export function getNetworkSummary() {
  return request('/v1/network/summary');
}

export function getPublicDemoConfig() {
  return request('/v1/public/demo/config');
}

/**
 * Submit a prompt directly through the OpenAI-compatible `POST /v1/chat/completions` endpoint.
 * - Logged-in callers pass `token` (session or API Bearer token) and optional `pool` slug (no Turnstile needed).
 * - Unauthenticated callers pass `turnstile_token` (Cloudflare Turnstile) to run on the public network.
 */
export async function streamOpenAiTestCompletion({
  prompt,
  model,
  max_tokens = 48,
  token = null,
  pool = null,
  turnstile_token = null,
  onStatus,
  onToken,
  onDone,
  signal,
}) {
  const headers = { 'Content-Type': 'application/json' };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  } else if (turnstile_token) {
    headers['X-Turnstile-Token'] = turnstile_token;
  }

  const body = {
    model,
    messages: [
      {
        role: 'system',
        content:
          'You are a concise, helpful AI assistant running on the Latent0 verified distributed inference network. Answer clearly in 1–3 sentences.',
      },
      { role: 'user', content: prompt },
    ],
    max_tokens,
    temperature: 0.0,
    stream: true,
  };
  if (token && pool) {
    body.pool = pool;
  }
  if (!token && turnstile_token) {
    body.turnstile_token = turnstile_token;
  }

  const res = await fetch(`${API_BASE}/v1/chat/completions`, {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok) {
    const text = await res.text();
    let msg = `Request failed (${res.status})`;
    let code = null;
    try {
      const parsed = JSON.parse(text);
      msg = parsed?.error?.message || parsed?.error || msg;
      code = parsed?.code || null;
    } catch {
      if (text) msg = text;
    }
    const err = new Error(msg);
    err.status = res.status;
    err.code = code;
    throw err;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let fullText = '';
  let lastUsage = null;
  let lastLatent0 = null;
  let lastModel = model;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload) continue;
      if (payload === '[DONE]') {
        const meta = { model: lastModel, usage: lastUsage, verification: lastLatent0 };
        if (onDone) onDone(meta, fullText);
        return { content: fullText, meta };
      }
      let chunk;
      try {
        chunk = JSON.parse(payload);
      } catch {
        continue;
      }
      if (chunk?.error) {
        throw new Error(chunk.error?.message || chunk.error || 'Verified inference failed');
      }
      if (chunk?.model) lastModel = chunk.model;
      if (chunk?.usage) lastUsage = chunk.usage;
      if (chunk?.latent0) lastLatent0 = chunk.latent0;
      if (chunk?.latent0_status && onStatus) {
        onStatus(chunk.latent0_status);
      }
      const delta = chunk?.choices?.[0]?.delta?.content || '';
      if (delta) {
        fullText += delta;
        if (onToken) onToken(delta, fullText);
      }
    }
  }

  const meta = { model: lastModel, usage: lastUsage, verification: lastLatent0 };
  if (onDone) onDone(meta, fullText);
  return { content: fullText, meta };
}

export function getNetworkWorkers() {
  return request('/v1/network/workers');
}

export function getNetworkMetrics() {
  return request('/v1/network/metrics');
}

export function getNetworkHistory(range, model) {
  const qs = new URLSearchParams({ range });
  if (model && model !== 'all') qs.set('model', model);
  return request(`/v1/network/history?${qs.toString()}`);
}

export function networkStreamUrl() {
  return `${API_BASE}/v1/network/stream`;
}

export function getNetworkPlanner() {
  return request('/v1/network/planner');
}

// ---------------------------------------------------------------------------
// Unified Platform APIs (context, pools, cross-pool grants, routing, models, stats, local runtime)
// ---------------------------------------------------------------------------

export function getDeploymentContext() {
  return request('/v1/context');
}

export function getPublicStats() {
  return request('/v1/stats/public');
}

export function listPublicPools() {
  return request('/v1/public/pools');
}

export function getPublicPoolInfo(slug) {
  return request(`/v1/public/pools/${encodeURIComponent(slug)}`);
}

export function authorizePoolContributor(token, targetSlug, sourcePoolSlug = null) {
  return request(`/v1/pools/${encodeURIComponent(targetSlug)}/authorize-contributor`, {
    method: 'POST',
    token,
    body: { source_pool_slug: sourcePoolSlug },
  });
}

export function getPoolBadgeUrl(slug, style = 'violet') {
  const base = API_BASE.startsWith('http') ? API_BASE : 'https://api.latent0.com';
  const qs = style && style !== 'violet' ? `?style=${encodeURIComponent(style)}` : '';
  return `${base}/v1/badges/pool/${encodeURIComponent(slug)}.svg${qs}`;
}

export function listPools(token) {
  return request('/v1/pools', { token });
}

export function createPool(token, payload) {
  return request('/v1/pools', { method: 'POST', token, body: payload });
}

export function getPool(token, slug) {
  return request(`/v1/pools/${encodeURIComponent(slug)}`, { token });
}

export function getPoolSummary(token, slug) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/summary`, { token });
}

export function getPoolStats(token, slug, params = {}) {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== '') qs.set(k, String(v));
  });
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return request(`/v1/pools/${encodeURIComponent(slug)}/stats${suffix}`, { token });
}

export function updatePoolRouting(token, slug, policy) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/routing`, {
    method: 'PUT',
    token,
    body: policy,
  });
}

export function dryRunPoolRouting(token, slug, payload) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/routing/dry-run`, {
    method: 'POST',
    token,
    body: payload,
  });
}

export function createPoolGrant(token, slug, payload) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/grants`, {
    method: 'POST',
    token,
    body: payload,
  });
}

export function revokePoolGrant(token, slug, grantId) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/grants/${encodeURIComponent(grantId)}`, {
    method: 'DELETE',
    token,
  });
}

export function listPoolMembers(token, slug) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/members`, { token });
}

export function addPoolMember(token, slug, payload) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/members`, {
    method: 'POST',
    token,
    body: payload,
  });
}

export function updatePoolMember(token, slug, userId, role) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/members/${encodeURIComponent(userId)}`, {
    method: 'PATCH',
    token,
    body: { role },
  });
}

export function removePoolMember(token, slug, userId) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/members/${encodeURIComponent(userId)}`, {
    method: 'DELETE',
    token,
  });
}

export function rotatePoolContributionKey(token, slug) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/contribution-key/rotate`, {
    method: 'POST',
    token,
  });
}

export function listPoolApiKeys(token, slug) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/api-keys`, { token });
}

export function createPoolApiKey(token, slug, label = '') {
  return request(`/v1/pools/${encodeURIComponent(slug)}/api-keys`, {
    method: 'POST',
    token,
    body: { label },
  });
}

export function revokePoolApiKey(token, slug, tokenId) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/api-keys/${encodeURIComponent(tokenId)}`, {
    method: 'DELETE',
    token,
  });
}

export function listPoolContributionTokens(token, slug) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/contribution-tokens`, { token });
}

export function createPoolContributionToken(token, slug, payload) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/contribution-tokens`, {
    method: 'POST',
    token,
    body: payload,
  });
}

export function revokePoolContributionToken(token, slug, tokenId) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/contribution-tokens/${encodeURIComponent(tokenId)}`, {
    method: 'DELETE',
    token,
  });
}

export function listCatalogModels(token, poolSlug) {
  const qs = poolSlug ? `?pool=${encodeURIComponent(poolSlug)}` : '';
  return request(`/v1/catalog/models${qs}`, { token });
}

export function enableCatalogModel(token, modelId, poolSlug) {
  return request('/v1/models/manage/enable', {
    method: 'POST',
    token,
    body: { model_id: modelId, pool_slug: poolSlug },
  });
}

export function disableCatalogModel(token, modelId, poolSlug) {
  return request('/v1/models/manage/disable', {
    method: 'POST',
    token,
    body: { model_id: modelId, pool_slug: poolSlug },
  });
}

export function removeCatalogModel(token, modelId) {
  return request('/v1/models/manage/remove', {
    method: 'POST',
    token,
    body: { model_id: modelId },
  });
}

export function listModelJobs(token) {
  return request('/v1/models/manage/jobs', { token });
}

export function getPoolCredits(token, slug) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/credits`, { token });
}

export function transferPoolCredits(token, slug, payload) {
  return request(`/v1/pools/${encodeURIComponent(slug)}/credits/transfer`, {
    method: 'POST',
    token,
    body: payload,
  });
}

export function getLocalRuntimeStatus(token) {
  return request('/v1/local/runtime', { token });
}

export function updateLocalRuntime(token, payload) {
  return request('/v1/local/runtime', { method: 'POST', token, body: payload });
}

export function updateContributionPolicy(token, payload) {
  return request('/v1/local/contribution', { method: 'PUT', token, body: payload });
}
