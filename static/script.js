/* Wallet Risk Monitor — frontend
 * Every number rendered here comes from a real backend response.
 * No Math.random(), no hardcoded KPIs, no fake progress bars.
 */
(function () {
  'use strict';

  const hasAnime = typeof anime === 'function';

  // ---------------------------------------------------------------------
  // HTML escaping — every string that could originate from user input
  // (a typed wallet address, an error message that echoes back invalid
  // input, chat text) must go through this before being placed into
  // innerHTML. Never trust backend error text or user-echoed values.
  // ---------------------------------------------------------------------
  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  // ---------------------------------------------------------------------
  // API client
  // ---------------------------------------------------------------------
  async function api(path, options = {}) {
    const opts = Object.assign({ headers: { 'Content-Type': 'application/json' } }, options);
    let res, body;
    try {
      res = await fetch(path, opts);
    } catch (networkErr) {
      throw new ApiError('Network error — could not reach the server.', 0, null);
    }
    try {
      body = await res.json();
    } catch (e) {
      body = null;
    }
    if (!res.ok || (body && body.success === false)) {
      const msg = (body && body.error) || `Request failed (${res.status})`;
      throw new ApiError(msg, res.status, body);
    }
    return body;
  }

  function ApiError(message, status, body) {
    this.message = message;
    this.status = status;
    this.body = body;
  }
  ApiError.prototype = Object.create(Error.prototype);

  // ---------------------------------------------------------------------
  // Toasts
  // ---------------------------------------------------------------------
  function toast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const el = document.createElement('div');
    el.className = `toast toast-${type}`;
    el.textContent = message;
    container.appendChild(el);
    if (hasAnime) {
      anime({ targets: el, translateX: [40, 0], opacity: [0, 1], duration: 260, easing: 'easeOutCubic' });
    }
    setTimeout(() => {
      if (hasAnime) {
        anime({ targets: el, opacity: [1, 0], translateX: [0, 40], duration: 220, easing: 'easeInCubic', complete: () => el.remove() });
      } else {
        el.remove();
      }
    }, 4200);
  }

  // ---------------------------------------------------------------------
  // Reusable state-panel renderers (loading / empty / offline / error)
  // ---------------------------------------------------------------------
  function stateHTML(kind, { icon, title, message, retryId } = {}) {
    const icons = { loading: 'fa-circle-notch', empty: 'fa-inbox', offline: 'fa-plug-circle-xmark', error: 'fa-triangle-exclamation' };
    const cls = { loading: 'state-loading', empty: 'state-empty', offline: 'state-offline', error: 'state-error' };
    const retryBtn = retryId
      ? `<button class="btn btn-outline btn-sm retry-btn" id="${retryId}"><i class="fa-solid fa-rotate" aria-hidden="true"></i> Retry</button>`
      : '';
    return `<div class="state-panel ${cls[kind]}" role="status">
      <i class="fa-solid ${icon || icons[kind]} state-icon" aria-hidden="true"></i>
      <h4>${escapeHtml(title)}</h4>
      <p>${escapeHtml(message)}</p>
      ${retryBtn}
    </div>`;
  }

  function withRetry(container, kind, opts, retryFn) {
    const retryId = `retry-${Math.random().toString(36).slice(2, 9)}`;
    container.innerHTML = stateHTML(kind, Object.assign({}, opts, { retryId }));
    const btn = document.getElementById(retryId);
    if (btn) {
      btn.addEventListener('click', () => {
        btn.setAttribute('data-retrying', 'true');
        Promise.resolve(retryFn()).finally(() => btn.removeAttribute && btn.removeAttribute('data-retrying'));
      });
    }
  }

  function formatStage(stage) {
    if (!stage) return '';
    return stage.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function fmtPct(v, digits = 2) {
    return (v === null || v === undefined) ? '—' : `${Number(v).toFixed(digits)}%`;
  }
  function fmtNum(v) {
    return (v === null || v === undefined) ? '—' : Number(v).toLocaleString();
  }

  function animateCount(el, endValue, isPercent) {
    if (!el) return;
    if (endValue === null || endValue === undefined || isNaN(Number(endValue))) {
      el.textContent = '—';
      return;
    }
    const end = Number(endValue);
    if (!hasAnime) {
      el.textContent = isPercent ? fmtPct(end) : fmtNum(end);
      return;
    }
    const obj = { v: 0 };
    anime({
      targets: obj, v: end, round: isPercent ? 100 : 1, duration: 900, easing: 'easeOutExpo',
      update: () => { el.textContent = isPercent ? `${obj.v.toFixed(2)}%` : Math.round(obj.v).toLocaleString(); },
    });
  }

  // ---------------------------------------------------------------------
  // Risk badge (never color-alone: icon + text + border style)
  // ---------------------------------------------------------------------
  function riskBadgeHTML(level) {
    const map = {
      LOW: { cls: 'risk-low', icon: 'fa-shield-check', label: 'LOW RISK' },
      MEDIUM: { cls: 'risk-medium', icon: 'fa-shield-halved', label: 'MEDIUM RISK' },
      HIGH: { cls: 'risk-high', icon: 'fa-shield-virus', label: 'HIGH RISK' },
    };
    const m = map[level] || map.MEDIUM;
    return `<span class="risk-badge ${m.cls}"><i class="fa-solid ${m.icon}" aria-hidden="true"></i> ${m.label}</span>`;
  }

  function jobChipHTML(status) {
    const map = {
      queued: { icon: 'fa-clock', label: 'Queued' },
      running: { icon: 'fa-spinner', label: 'Running' },
      completed: { icon: 'fa-check', label: 'Completed' },
      failed: { icon: 'fa-xmark', label: 'Failed' },
    };
    const m = map[status] || { icon: 'fa-question', label: status || 'Unknown' };
    return `<span class="job-chip job-${status}"><i class="fa-solid ${m.icon}" aria-hidden="true"></i> ${m.label}</span>`;
  }

  // ---------------------------------------------------------------------
  // Tab navigation (full keyboard support per ARIA tablist pattern)
  // ---------------------------------------------------------------------
  const loadedTabs = new Set();
  const tabLoaders = {}; // tabName -> async function

  function activateTab(tabName, { focus = false } = {}) {
    document.querySelectorAll('.nav-item').forEach((item) => {
      const active = item.dataset.tab === tabName;
      item.classList.toggle('active', active);
      item.setAttribute('aria-selected', active ? 'true' : 'false');
      item.tabIndex = active ? 0 : -1;
      if (active && focus) item.focus();
    });
    document.querySelectorAll('.tab-section').forEach((sec) => {
      sec.classList.toggle('active', sec.id === `sec-${tabName}`);
    });
    if (!loadedTabs.has(tabName) && tabLoaders[tabName]) {
      loadedTabs.add(tabName);
      tabLoaders[tabName]();
    }
  }

  function setupNav() {
    const navItems = Array.from(document.querySelectorAll('.nav-item'));
    navItems.forEach((item, idx) => {
      item.addEventListener('click', () => activateTab(item.dataset.tab));
      item.addEventListener('keydown', (e) => {
        let target = null;
        if (e.key === 'ArrowDown' || e.key === 'ArrowRight') target = navItems[(idx + 1) % navItems.length];
        else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') target = navItems[(idx - 1 + navItems.length) % navItems.length];
        else if (e.key === 'Home') target = navItems[0];
        else if (e.key === 'End') target = navItems[navItems.length - 1];
        else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activateTab(item.dataset.tab); return; }
        if (target) { e.preventDefault(); activateTab(target.dataset.tab, { focus: true }); }
      });
    });
    document.querySelectorAll('[data-tab].flow-step, .flow-step[data-tab]').forEach((el) => {
      el.addEventListener('click', () => activateTab(el.dataset.tab));
      el.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activateTab(el.dataset.tab); } });
    });
  }

  // ---------------------------------------------------------------------
  // Header badges: live status of data-source mode + RPC
  // ---------------------------------------------------------------------
  async function refreshHeaderBadges() {
    const container = document.getElementById('header-badges');
    try {
      const [health, monitor] = await Promise.all([api('/health'), api('/monitor/status')]);
      const d = monitor.data;
      let modeBadge;
      if (d.mode === 'live') {
        const ok = d.provider_status === 'connected';
        modeBadge = `<span class="status-badge ${ok ? 'badge-live' : 'badge-error'}"><span class="dot"></span> ${d.mode_label} — ${d.provider_status}</span>`;
      } else {
        modeBadge = `<span class="status-badge badge-offline"><span class="dot"></span> ${d.mode_label}</span>`;
      }
      const healthBadge = `<span class="status-badge ${health.data.status === 'ok' ? 'badge-live' : 'badge-error'}"><span class="dot"></span> API ${health.data.status}</span>`;
      container.innerHTML = modeBadge + healthBadge;
    } catch (e) {
      container.innerHTML = `<span class="status-badge badge-error"><span class="dot"></span> Status unavailable</span>`;
    }
  }

  // ---------------------------------------------------------------------
  // 1. OVERVIEW
  // ---------------------------------------------------------------------
  async function loadOverview() {
    try {
      const [analyzeRes, statusRes, resultsRes] = await Promise.all([
        api('/analyze').catch(() => null),
        api('/monitor/status'),
        api('/results').catch(() => ({ data: { classical: null, quantum: null } })),
      ]);

      if (analyzeRes) {
        const d = analyzeRes.data;
        animateCount(document.getElementById('ov-total-tx'), d.total_transactions, false);
        animateCount(document.getElementById('ov-fraud-cases'), d.fraud_cases, false);
        animateCount(document.getElementById('ov-normal-cases'), d.normal_cases, false);
        document.getElementById('ov-fraud-rate').textContent = fmtPct(d.fraud_rate);
      }

      document.getElementById('ov-source-mode').textContent = statusRes.data.mode_label;
      document.getElementById('ov-rpc-configured').textContent = statusRes.data.rpc_configured ? 'Yes' : 'No';

      // /results reflects the actual in-memory trained model (whether it was
      // trained at startup, via the async job queue, or via /predict's
      // bootstrap fallback) — not just job-queue history.
      const cls = resultsRes.data.classical;
      const q = resultsRes.data.quantum;
      document.getElementById('ov-classical-status').textContent = cls ? `Trained (${fmtPct(cls.accuracy)} acc.)` : 'Not trained yet';
      document.getElementById('ov-quantum-status').textContent = q ? `Trained (${fmtPct(q.accuracy)} acc.)` : 'Not trained yet';
    } catch (e) {
      toast('Could not load overview: ' + e.message, 'error');
    }
  }

  // ---------------------------------------------------------------------
  // 2. LIVE MONITOR
  // ---------------------------------------------------------------------
  let monitorPollHandle = null;
  // This UI watches ONE wallet at a time — simpler than a multi-wallet
  // list: type an address, click Start, its score appears below on its
  // own once ready. Synced from the server's monitored_wallets on load,
  // so a page reload picks the still-running wallet back up.
  let activeMonitoredWallet = null;
  let monitorScoreInFlight = false;

  function isLikelyEthAddress(addr) {
    return /^0x[a-fA-F0-9]{40}$/.test(addr);
  }

  function renderMonitorStatus(status) {
    const grid = document.getElementById('monitor-status-grid');
    const providerOk = status.provider_status === 'connected';
    const iconCls = providerOk ? 'green' : (status.provider_status === 'error' ? 'red' : 'blue');
    grid.innerHTML = `
      <div class="metric-card"><div class="metric-icon ${iconCls}"><i class="fa-solid fa-signal" aria-hidden="true"></i></div>
        <div class="metric-info"><span class="metric-label">Provider Status</span><h3 class="metric-value" style="font-size:16px;">${status.provider_status}</h3></div></div>
      <div class="metric-card"><div class="metric-icon blue"><i class="fa-solid fa-cube" aria-hidden="true"></i></div>
        <div class="metric-info"><span class="metric-label">Latest Observed Block</span><h3 class="metric-value">${status.latest_observed_block ?? '—'}</h3></div></div>
      <div class="metric-card"><div class="metric-icon purple"><i class="fa-solid fa-stopwatch" aria-hidden="true"></i></div>
        <div class="metric-info"><span class="metric-label">Ingestion Lag</span><h3 class="metric-value">${status.ingestion_lag_seconds !== null ? status.ingestion_lag_seconds + 's' : '—'}</h3></div></div>
      <div class="metric-card"><div class="metric-icon ${status.active_rpc_endpoint === 'fallback' ? 'amber' : 'green'}"><i class="fa-solid fa-plug" aria-hidden="true"></i></div>
        <div class="metric-info"><span class="metric-label">Active RPC Endpoint</span><h3 class="metric-value" style="font-size:16px;">${status.active_rpc_endpoint ? escapeHtml(status.active_rpc_endpoint) : '—'}</h3></div></div>`;

    const banner = document.getElementById('monitor-mode-banner');
    if (status.mode === 'live') {
      banner.innerHTML = status.last_error
        ? `<div class="status-badge badge-error"><span class="dot"></span> Live Monitoring Mode — ${escapeHtml(status.last_error)}</div>`
        : `<div class="status-badge badge-live"><span class="dot"></span> Live Monitoring Mode (${escapeHtml(status.transport || 'connecting')})</div>`;
    } else {
      banner.innerHTML = `<div class="status-badge badge-offline"><span class="dot"></span> Offline Historical Replay — set ETHEREUM_RPC_URL to enable live monitoring</div>`;
    }

    // Sync the Start/Stop toggle + input lock state from what the server
    // actually reports — covers a page reload while a wallet is already
    // being watched, or the wallet having been removed some other way.
    const startBtn = document.getElementById('btn-monitor-start');
    const stopBtn = document.getElementById('btn-monitor-stop');
    const input = document.getElementById('inp-monitor-wallet');
    if (!activeMonitoredWallet && status.monitored_wallets.length) {
      activeMonitoredWallet = status.monitored_wallets[0];
      input.value = activeMonitoredWallet;
    } else if (activeMonitoredWallet && !status.monitored_wallets.includes(activeMonitoredWallet)) {
      activeMonitoredWallet = null;
    }
    startBtn.classList.toggle('hidden', !!activeMonitoredWallet);
    stopBtn.classList.toggle('hidden', !activeMonitoredWallet);
    input.disabled = !!activeMonitoredWallet;
  }

  async function refreshActiveWalletScore() {
    if (monitorScoreInFlight || !activeMonitoredWallet) return;
    monitorScoreInFlight = true;
    const address = activeMonitoredWallet;
    const box = document.getElementById('live-score-output');
    try {
      const res = await api(`/monitor/wallets/${encodeURIComponent(address)}/score`, { method: 'POST' });
      if (activeMonitoredWallet === address) renderTrace(res.data, 'live-score-output');
    } catch (e) {
      if (activeMonitoredWallet !== address) { monitorScoreInFlight = false; return; }
      if (e.status === 409) {
        // Genuinely not ready yet (no activity window scanned yet) — a
        // pending state, not a failure, so it's shown as "waiting", not
        // an error the user has to dismiss or retry themselves.
        box.innerHTML = stateHTML('loading', { title: 'Waiting for enough blocks', message: e.message });
      } else {
        box.innerHTML = stateHTML('error', { title: 'Could not score wallet', message: e.message });
      }
    } finally {
      monitorScoreInFlight = false;
    }
  }

  function renderMonitorEvents(events) {
    const log = document.getElementById('monitor-event-log');
    if (!events.length) {
      log.innerHTML = `<li class="na-chip" style="background:none;"><i class="fa-solid fa-circle-info" aria-hidden="true"></i> No events yet — start monitoring to see real transitions here.</li>`;
      return;
    }
    log.innerHTML = events.slice().reverse().map((ev) => `
      <li><span class="ev-time">${new Date(ev.timestamp).toLocaleTimeString()}</span>
        <span>${escapeHtml(formatStage(ev.event))}${ev.detail ? ' — ' + escapeHtml(Object.entries(ev.detail).map(([k, v]) => `${k}: ${v}`).join(', ')) : ''}</span></li>`).join('');
  }

  async function loadMonitor() {
    try {
      const [statusRes, eventsRes] = await Promise.all([api('/monitor/status'), api('/monitor/events?limit=40')]);
      renderMonitorStatus(statusRes.data);
      renderMonitorEvents(eventsRes.data);
      if (activeMonitoredWallet) await refreshActiveWalletScore();
    } catch (e) {
      document.getElementById('monitor-status-grid').innerHTML = '';
      withRetry(document.getElementById('monitor-mode-banner'), 'error', { title: 'Could not load monitor status', message: e.message }, loadMonitor);
    }
  }

  function startMonitorPolling() {
    if (monitorPollHandle) return;
    monitorPollHandle = setInterval(() => { if (loadedTabs.has('monitor')) loadMonitor(); refreshHeaderBadges(); }, 8000);
  }

  // ---------------------------------------------------------------------
  // 3. DATASET & PROVENANCE
  // ---------------------------------------------------------------------
  let fraudPieChart = null;

  async function loadDataset() {
    const provBox = document.getElementById('dataset-provenance');
    try {
      const meta = await api('/dataset/metadata');
      const d = meta.data;
      provBox.innerHTML = `
        <div class="kv-item"><span>Rows</span>${fmtNum(d.rows)}</div>
        <div class="kv-item"><span>Source Mode</span>${d.source_mode}</div>
        <div class="kv-item"><span>Feature Schema</span>v${d.feature_schema_version}</div>
        <div class="kv-item" style="grid-column:1/-1;"><span>SHA-256</span><code style="font-size:11px;">${d.dataset_sha256}</code></div>`;
    } catch (e) {
      withRetry(provBox, 'error', { title: 'Could not load dataset metadata', message: e.message }, loadDataset);
    }

    try {
      const replay = await api('/replay/status');
      document.getElementById('replay-status-box').innerHTML = `
        <div class="status-badge badge-offline"><span class="dot"></span> ${replay.data.mode_label}</div>
        <p style="font-size:12px;color:var(--text-muted);margin-top:8px;">${replay.data.note}</p>`;
    } catch (e) {
      document.getElementById('replay-status-box').innerHTML = stateHTML('error', { title: 'Replay status unavailable', message: e.message });
    }

    await runAnalyze(false);
  }

  async function runAnalyze(showToast = true) {
    const wrapper = document.getElementById('correlation-wrapper');
    wrapper.innerHTML = stateHTML('loading', { title: 'Analyzing dataset', message: 'Computing statistics and correlations from the active dataset…' });
    try {
      const res = await api('/analyze');
      const d = res.data;
      wrapper.innerHTML = `<img src="${d.graphs.correlation_heatmap}?t=${Date.now()}" alt="Feature correlation heatmap computed from the active dataset">`;

      const ctx = document.getElementById('chart-fraud-pie').getContext('2d');
      if (fraudPieChart) fraudPieChart.destroy();
      fraudPieChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
          labels: ['Normal', 'Fraud'],
          datasets: [{ data: [d.normal_cases, d.fraud_cases], backgroundColor: ['#22c55e', '#ef4444'], borderColor: '#0a0b0f', borderWidth: 3 }],
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { color: '#f4f5f7' } } } },
      });
      if (showToast) toast('Analysis complete', 'success');
    } catch (e) {
      withRetry(wrapper, 'error', { title: 'Analysis failed', message: e.message }, () => runAnalyze(true));
    }
  }

  // ---------------------------------------------------------------------
  // 4. FEATURE ENGINEERING
  // ---------------------------------------------------------------------
  async function loadFeatures() {
    const tbody = document.querySelector('#table-feature-catalog tbody');
    tbody.innerHTML = `<tr><td colspan="5"><div class="skeleton" style="height:16px;"></div></td></tr>`;
    try {
      const res = await api('/features/catalog');
      const rows = res.data.catalog.map((f) => `
        <tr>
          <td><code>${f.name}</code></td>
          <td style="max-width:360px;">${f.description}</td>
          <td>${f.offline_available ? '<span style="color:var(--risk-low)">✓ Available</span>' : '<span style="color:var(--text-muted)">✗ Not available</span>'}</td>
          <td>${f.live_available ? '<span style="color:var(--accent-quantum)">✓ Planned</span>' : '<span style="color:var(--text-muted)">✗</span>'}</td>
          <td>${f.dtype}</td>
        </tr>`).join('');
      tbody.innerHTML = rows;
    } catch (e) {
      tbody.innerHTML = `<tr><td colspan="5">${stateHTML('error', { title: 'Could not load feature catalog', message: e.message })}</td></tr>`;
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    const btn = document.getElementById('btn-run-preprocess');
    if (btn) btn.addEventListener('click', runPreprocessPreview);
  });

  async function runPreprocessPreview() {
    const metricsGrid = document.getElementById('preprocess-metrics');
    const pcaWrapper = document.getElementById('pca-preview-wrapper');
    metricsGrid.innerHTML = '';
    pcaWrapper.innerHTML = stateHTML('loading', { title: 'Running preprocessing preview', message: 'Cleaning, scaling, and reducing the whole dataset for visualization only…' });
    try {
      const res = await api('/preprocess', { method: 'POST' });
      const d = res.data;
      metricsGrid.innerHTML = `
        <div class="metric-card"><div class="metric-icon blue"><i class="fa-solid fa-database" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">Rows Before</span><h3 class="metric-value">${fmtNum(d.rows_before)}</h3></div></div>
        <div class="metric-card"><div class="metric-icon green"><i class="fa-solid fa-broom" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">Rows After</span><h3 class="metric-value">${fmtNum(d.rows_after)}</h3></div></div>
        <div class="metric-card"><div class="metric-icon purple"><i class="fa-solid fa-cubes" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">Features</span><h3 class="metric-value">${d.features_selected.length}</h3></div></div>
        <div class="metric-card"><div class="metric-icon amber"><i class="fa-solid fa-chart-line" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">PCA Variance Retained</span><h3 class="metric-value">${fmtPct(d.pca_variance_ratio)}</h3></div></div>`;
      pcaWrapper.innerHTML = `<img src="${d.graph_url}?t=${Date.now()}" alt="PCA scatter plot of the whole dataset">`;
      toast('Preprocessing preview complete', 'success');
    } catch (e) {
      withRetry(pcaWrapper, 'error', { title: 'Preprocessing failed', message: e.message }, runPreprocessPreview);
    }
  }

  // ---------------------------------------------------------------------
  // Background job polling (real states only: queued/running/completed/failed)
  // ---------------------------------------------------------------------
  function pollRun(runId, statusContainer, onDone) {
    statusContainer.innerHTML = jobChipHTML('queued') + `<div class="stage-trail">Waiting to start…</div>`;
    const poll = async () => {
      try {
        const res = await api(`/runs/${runId}/status`);
        const d = res.data;
        statusContainer.innerHTML = jobChipHTML(d.status) + (d.current_stage ? `<div class="stage-trail">${escapeHtml(formatStage(d.current_stage))}</div>` : '');
        if (d.status === 'completed') { onDone(null, d); return; }
        if (d.status === 'failed') { statusContainer.innerHTML += `<div class="stage-trail" style="color:var(--risk-high)">${escapeHtml(d.error)}</div>`; onDone(new Error(d.error), d); return; }
        setTimeout(poll, 900);
      } catch (e) {
        statusContainer.innerHTML = stateHTML('error', { title: 'Lost track of job', message: e.message });
        onDone(e, null);
      }
    };
    poll();
  }

  // ---------------------------------------------------------------------
  // 5. CLASSICAL BASELINE
  // ---------------------------------------------------------------------
  async function loadClassical() {
    try {
      const runs = await api('/runs?stage=train_classical&limit=1');
      const latest = runs.data[0];
      if (latest && latest.status === 'completed') {
        const full = await api(`/runs/${latest.run_id}`);
        renderClassicalResults(full.data.metrics);
      } else {
        document.getElementById('classical-metrics').innerHTML = stateHTML('empty', { title: 'No classical run yet', message: 'Click "Train Random Forest" to run the leakage-safe classical pipeline.' });
      }
    } catch (e) {
      document.getElementById('classical-metrics').innerHTML = stateHTML('error', { title: 'Could not load classical results', message: e.message });
    }
  }

  function renderClassicalResults(m) {
    document.getElementById('classical-metrics').innerHTML = `
      <div class="metric-card"><div class="metric-icon green"><i class="fa-solid fa-bullseye" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">Accuracy</span><h3 class="metric-value">${fmtPct(m.accuracy)}</h3></div></div>
      <div class="metric-card"><div class="metric-icon blue"><i class="fa-solid fa-crosshairs" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">Precision</span><h3 class="metric-value">${fmtPct(m.precision)}</h3></div></div>
      <div class="metric-card"><div class="metric-icon purple"><i class="fa-solid fa-rotate-right" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">Recall</span><h3 class="metric-value">${fmtPct(m.recall)}</h3></div></div>
      <div class="metric-card"><div class="metric-icon amber"><i class="fa-solid fa-award" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">F1 Score</span><h3 class="metric-value">${fmtPct(m.f1)}</h3></div></div>
      <div class="metric-card"><div class="metric-icon blue"><i class="fa-solid fa-chart-line" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">ROC-AUC</span><h3 class="metric-value">${m.roc_auc ?? '—'}</h3></div></div>
      <div class="metric-card"><div class="metric-icon purple"><i class="fa-solid fa-chart-area" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">PR-AUC</span><h3 class="metric-value">${m.pr_auc ?? '—'}</h3></div></div>
      <div class="metric-card"><div class="metric-icon green"><i class="fa-solid fa-stopwatch" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">Training Duration</span><h3 class="metric-value">${m.training_duration_seconds}s</h3></div></div>
      <div class="metric-card"><div class="metric-icon amber"><i class="fa-solid fa-database" aria-hidden="true"></i></div><div class="metric-info"><span class="metric-label">Test Rows</span><h3 class="metric-value">${fmtNum(m.dataset_size.test_rows)}</h3></div></div>`;
    document.getElementById('cls-cm-wrapper').innerHTML = `<img src="${m.cm_graph_url}?t=${Date.now()}" alt="Classical model confusion matrix">`;
    document.getElementById('cls-fi-wrapper').innerHTML = `<img src="${m.fi_graph_url}?t=${Date.now()}" alt="Classical model global feature importance">`;
    const rocWrapper = document.getElementById('cls-roc-wrapper');
    const prWrapper = document.getElementById('cls-pr-wrapper');
    if (m.roc_auc !== null) {
      rocWrapper.innerHTML = `<img src="/artifacts/${m.run_id}/plots/roc_curve.png?t=${Date.now()}" alt="ROC curve">`;
      prWrapper.innerHTML = `<img src="/artifacts/${m.run_id}/plots/pr_curve.png?t=${Date.now()}" alt="Precision-recall curve">`;
    } else {
      rocWrapper.innerHTML = stateHTML('empty', { title: 'Not available', message: 'ROC-AUC requires both classes present in the test fold.' });
      prWrapper.innerHTML = stateHTML('empty', { title: 'Not available', message: 'PR-AUC requires both classes present in the test fold.' });
    }
  }

  function setupClassicalTraining() {
    document.getElementById('btn-train-classical').addEventListener('click', async (e) => {
      const btn = e.currentTarget;
      const statusBox = document.getElementById('classical-job-status');
      btn.disabled = true;
      try {
        const res = await api('/train/classical', { method: 'POST' });
        pollRun(res.data.run_id, statusBox, async (err) => {
          btn.disabled = false;
          if (!err) { toast('Classical training complete', 'success'); await loadClassical(); await loadOverview(); }
          else toast('Classical training failed: ' + err.message, 'error');
        });
      } catch (e) { btn.disabled = false; toast(e.message, 'error'); }
    });
  }

  // ---------------------------------------------------------------------
  // 6. QUANTUM KERNEL MODEL
  // ---------------------------------------------------------------------
  async function loadQuantum() {
    try {
      const runs = await api('/runs?stage=train_quantum&limit=1');
      const latest = runs.data[0];
      if (latest && latest.status === 'completed') {
        const full = await api(`/runs/${latest.run_id}`);
        renderQuantumResults(full.data.metrics, full.data.metadata);
      } else {
        document.getElementById('quantum-mini-metrics').innerHTML = '';
        document.getElementById('quantum-acc-value').textContent = '—';
      }
    } catch (e) {
      toast('Could not load quantum results: ' + e.message, 'error');
    }
  }

  function renderQuantumResults(m, meta) {
    document.getElementById('quantum-acc-value').textContent = fmtPct(m.accuracy);
    document.getElementById('quantum-mini-metrics').innerHTML = `
      <span>Precision: <strong>${fmtPct(m.precision)}</strong></span>
      <span>Recall: <strong>${fmtPct(m.recall)}</strong></span>
      <span>F1: <strong>${fmtPct(m.f1)}</strong></span>`;
    document.getElementById('quantum-decision-note').innerHTML = `<i class="fa-solid fa-circle-info" aria-hidden="true"></i> ${m.decision_score_note}`;
    document.getElementById('quantum-circuit-display').textContent = m.circuit_diagram;
    if (meta && meta.quantum_config) {
      const q = meta.quantum_config;
      document.getElementById('quantum-circuit-meta').innerHTML = `
        <span><i class="fa-solid fa-microchip" aria-hidden="true"></i> Device: ${q.device}</span>
        <span><i class="fa-solid fa-code" aria-hidden="true"></i> Qubits: ${q.qubit_count}</span>
        <span><i class="fa-solid fa-wave-square" aria-hidden="true"></i> Shots: ${q.shots === null ? 'None (exact simulation)' : q.shots}</span>`;
    }
    document.getElementById('model-comparison-wrapper').innerHTML = `<img src="${m.comparison_graph_url}?t=${Date.now()}" alt="Classical versus quantum kernel accuracy comparison">`;
  }

  function setupQuantumTraining() {
    document.getElementById('btn-train-quantum').addEventListener('click', async (e) => {
      const btn = e.currentTarget;
      const statusBox = document.getElementById('quantum-job-status');
      btn.disabled = true;
      try {
        const res = await api('/train/quantum', { method: 'POST' });
        pollRun(res.data.run_id, statusBox, async (err) => {
          btn.disabled = false;
          if (!err) { toast('Quantum Kernel Experiment complete', 'success'); await loadQuantum(); await loadOverview(); }
          else toast('Quantum experiment failed: ' + err.message, 'error');
        });
      } catch (e) { btn.disabled = false; toast(e.message, 'error'); }
    });
  }

  // ---------------------------------------------------------------------
  // 7. WALLET RISK CLASSIFIER
  // ---------------------------------------------------------------------
  function collectPredictPayload() {
    return {
      val_in: parseFloat(document.getElementById('inp-val-in').value),
      val_out: parseFloat(document.getElementById('inp-val-out').value),
      sent_tnx: parseFloat(document.getElementById('inp-sent-tnx').value),
      received_tnx: parseFloat(document.getElementById('inp-received-tnx').value),
      'avg val sent': parseFloat(document.getElementById('inp-avg-val-sent').value),
      'avg val received': parseFloat(document.getElementById('inp-avg-val-rec').value),
    };
  }

  function setupPredictForm() {
    document.getElementById('form-predict').addEventListener('submit', async (e) => {
      e.preventDefault();
      const btn = document.getElementById('btn-predict');
      btn.disabled = true;
      try {
        const res = await api('/predict', { method: 'POST', body: JSON.stringify(collectPredictPayload()) });
        renderPredictResult(res.data);
      } catch (err) {
        toast(err.message, 'error');
      } finally {
        btn.disabled = false;
      }
    });
  }

  function renderPredictResult(res) {
    document.getElementById('pred-placeholder').classList.add('hidden');
    const card = document.getElementById('pred-result-card');
    card.classList.remove('hidden');
    const fraud = res.prediction === 1;
    const badge = document.getElementById('pred-badge');
    badge.style.background = fraud ? 'var(--risk-high-bg)' : 'var(--risk-low-bg)';
    badge.style.color = fraud ? 'var(--risk-high)' : 'var(--risk-low)';
    document.getElementById('pred-icon').className = `fa-solid ${fraud ? 'fa-triangle-exclamation' : 'fa-circle-check'}`;
    document.getElementById('pred-label').textContent = res.label;
    document.getElementById('pred-confidence').textContent = fmtPct(res.confidence);
    document.getElementById('prob-normal').textContent = fmtPct(res.prob_normal);
    document.getElementById('prob-fraud').textContent = fmtPct(res.prob_fraud);

    const exp = res.local_explanation;
    const box = document.getElementById('pred-local-explanation');
    if (exp && exp.available) {
      box.innerHTML = `<div class="evidence-block"><h5>Local explanation (TreeSHAP) <span class="info-icon tip" data-tip="Specific to this wallet's input values — not the model's global feature importance.">&#9432;</span></h5>` +
        exp.contributions.slice(0, 5).map((c) => `<div class="kv-item" style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;"><span>${escapeHtml(c.feature)}</span><strong style="color:${c.shap_value >= 0 ? 'var(--risk-high)' : 'var(--risk-low)'}">${c.shap_value >= 0 ? '+' : ''}${c.shap_value.toFixed(3)}</strong></div>`).join('') +
        `</div>`;
    } else {
      box.innerHTML = `<span class="na-chip"><i class="fa-solid fa-circle-info" aria-hidden="true"></i> ${escapeHtml(exp ? exp.reason : 'Local explanation unavailable.')}</span>`;
    }
    if (hasAnime) anime({ targets: card, opacity: [0, 1], translateY: [10, 0], duration: 380, easing: 'easeOutCubic' });
  }

  // ---------------------------------------------------------------------
  // 8. TRACE & VERIFICATION
  // ---------------------------------------------------------------------
  function evidenceRow(label, value, note) {
    if (value === null || value === undefined) {
      return `<div class="kv-item"><span>${escapeHtml(label)}</span><span class="na-chip">Not available${note ? ': ' + escapeHtml(note) : ''}</span></div>`;
    }
    const safeValue = typeof value === 'number' ? value : escapeHtml(value);
    return `<div class="kv-item"><span>${escapeHtml(label)}</span>${safeValue}</div>`;
  }

  function renderTrace(trace, containerId = 'trace-output') {
    const out = document.getElementById(containerId);
    const fr = trace.final_result;
    const re = trace.raw_evidence;
    const fe = trace.feature_evidence;
    const ce = trace.classical_evidence;
    const qe = trace.quantum_evidence;

    let html = `<div class="card glass-card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
        <div>${riskBadgeHTML(fr.risk_level)} <span style="margin-left:10px;color:var(--text-secondary);font-size:12.5px;">${trace.wallet_address ? 'Wallet: ' + escapeHtml(trace.wallet_address) : 'Manually provided features'}</span></div>
        <span class="na-chip">${trace.processing_duration_seconds}s total</span>
      </div>
      <p style="margin-top:14px;">${escapeHtml(fr.explanation)}</p>
      <div class="legend-row">
        <span class="legend-item"><i class="fa-solid fa-shield-check" style="color:var(--risk-low)" aria-hidden="true"></i> Low</span>
        <span class="legend-item"><i class="fa-solid fa-shield-halved" style="color:var(--risk-medium)" aria-hidden="true"></i> Medium</span>
        <span class="legend-item"><i class="fa-solid fa-shield-virus" style="color:var(--risk-high)" aria-hidden="true"></i> High</span>
        <span class="legend-item">Thresholds: &lt;${fr.risk_level_thresholds.low_below_percent}% low, &lt;${fr.risk_level_thresholds.medium_below_percent}% medium</span>
      </div>
    </div>`;

    html += `<div class="charts-grid-2 margin-top">
      <div class="card glass-card"><h3><i class="fa-solid fa-receipt" aria-hidden="true"></i> Raw Evidence</h3>
        <div class="kv-grid">
          ${evidenceRow('Source', re.source)}
          ${evidenceRow('Sent / Received Tx', re.transaction_count ? `${re.transaction_count.sent ?? '—'} / ${re.transaction_count.received ?? '—'}` : null, 'no wallet resolved')}
          ${evidenceRow('Incoming Flow (ETH)', re.total_incoming_flow)}
          ${evidenceRow('Outgoing Flow (ETH)', re.total_outgoing_flow)}
          ${evidenceRow('Contract Interactions', re.contract_interaction_count, re.contract_interaction_count_note)}
          ${evidenceRow('Gas Fee Values', re.gas_fee_values, re.gas_fee_note)}
        </div>
        ${re.transaction_hashes && re.transaction_hashes.length === 0 ? `<p class="na-chip" style="margin-top:10px;"><i class="fa-solid fa-circle-info" aria-hidden="true"></i> ${escapeHtml(re.transaction_hashes_note || re.note)}</p>` : ''}
      </div>
      <div class="card glass-card"><h3><i class="fa-solid fa-sliders" aria-hidden="true"></i> Feature Evidence</h3>
        <div class="kv-grid">
          ${Object.entries(fe.raw_feature_values).map(([k, v]) => `<div class="kv-item"><span>${escapeHtml(k)}</span>${Number(v).toFixed(4)}</div>`).join('')}
        </div>
        <p style="font-size:11.5px;color:var(--text-muted);margin-top:10px;">Preprocessing took ${fe.preprocessing_duration_seconds}s</p>
        ${fe.warnings.length ? fe.warnings.map((w) => `<span class="warning-chip"><i class="fa-solid fa-triangle-exclamation" aria-hidden="true"></i> ${escapeHtml(w)}</span>`).join('') : ''}
      </div>
    </div>`;

    html += `<div class="charts-grid-2 margin-top">
      <div class="card glass-card"><h3><i class="fa-solid fa-tree" aria-hidden="true"></i> Classical Evidence</h3>
        <div class="kv-grid">
          ${evidenceRow('Predicted', ce.predicted_label)}
          ${evidenceRow('Fraud Probability', fmtPct(ce.raw_output_probabilities.fraud * 100))}
          ${evidenceRow('Decision Threshold', ce.decision_threshold)}
          ${evidenceRow('Duration', ce.processing_duration_seconds + 's')}
        </div>
        ${ce.local_feature_contributions.available ? `<div class="evidence-block margin-top"><h5>Top local contributions</h5>` +
          ce.local_feature_contributions.contributions.slice(0, 3).map((c) => `<div class="kv-item" style="display:flex;justify-content:space-between;font-size:12px;"><span>${escapeHtml(c.feature)}</span><strong>${c.shap_value.toFixed(3)}</strong></div>`).join('') + `</div>` : ''}
      </div>
      <div class="card glass-card"><h3><i class="fa-solid fa-atom" aria-hidden="true"></i> Quantum Evidence <span class="simulator-tag" style="margin-left:8px;">PennyLane Local Simulator</span></h3>
        ${qe.available ? `
        <div class="kv-grid">
          ${evidenceRow('Predicted', qe.label)}
          ${evidenceRow('Decision Score', qe.decision_score)}
          ${evidenceRow('Device', qe.device ? qe.device.name : null)}
          ${evidenceRow('Duration', (qe.timing.kernel_computation_seconds + qe.timing.inference_seconds).toFixed(4) + 's')}
        </div>
        <p class="disclaimer-note"><i class="fa-solid fa-circle-info" aria-hidden="true"></i> ${escapeHtml(qe.decision_score_note)}</p>
        <div class="circuit-box margin-top"><pre>${escapeHtml(qe.circuit_diagram)}</pre></div>
        ` : `${stateHTML('empty', { title: 'Quantum evidence not available', message: qe.reason })}`}
      </div>
    </div>`;

    html += `<div class="card glass-card margin-top"><h3><i class="fa-solid fa-timeline" aria-hidden="true"></i> Timeline — real backend events only</h3>
      <ul class="trace-timeline">
        ${trace.timeline.map((t) => `<li><div><div class="tl-event">${escapeHtml(formatStage(t.event))}</div><div class="tl-meta">${new Date(t.timestamp).toLocaleTimeString()} · +${t.elapsed_seconds}s</div></div></li>`).join('')}
      </ul>
    </div>`;

    out.innerHTML = html;
    if (hasAnime) anime({ targets: `#${containerId} .card`, opacity: [0, 1], translateY: [12, 0], delay: anime.stagger(60), duration: 400, easing: 'easeOutCubic' });
  }

  function setupTraceForm() {
    document.getElementById('form-trace').addEventListener('submit', async (e) => {
      e.preventDefault();
      const address = document.getElementById('inp-trace-address').value.trim();
      const out = document.getElementById('trace-output');
      if (!address) {
        // No silent fallback here — an empty address used to quietly
        // re-send whatever was left in the Wallet Risk Classifier form,
        // which looked like "every trace comes back the same" if that
        // form's defaults were never touched. Require an explicit choice.
        toast('Enter a wallet address, or click "Use Risk Classifier values instead" to trace the Wallet Risk Classifier tab\'s current values.', 'error');
        return;
      }
      out.innerHTML = stateHTML('loading', { title: 'Running trace', message: 'Collecting raw, feature, classical, and quantum evidence…' });
      try {
        const res = await api('/predict/trace', { method: 'POST', body: JSON.stringify({ wallet_address: address }) });
        renderTrace(res.data);
      } catch (err) {
        withRetry(out, 'error', { title: 'Trace failed', message: err.message }, () => document.getElementById('form-trace').requestSubmit());
      }
    });
    document.getElementById('btn-trace-use-predict-form').addEventListener('click', async () => {
      const out = document.getElementById('trace-output');
      document.getElementById('inp-trace-address').value = '';
      const values = collectPredictPayload();
      out.innerHTML = stateHTML('loading', {
        title: 'Running trace',
        message: `Using the Wallet Risk Classifier tab's current values (val_in=${values.val_in}, val_out=${values.val_out}, sent_tnx=${values.sent_tnx}, received_tnx=${values.received_tnx}, avg val sent=${values['avg val sent']}, avg val received=${values['avg val received']}) — edit them on that tab for a different result.`,
      });
      try {
        const res = await api('/predict/trace', { method: 'POST', body: JSON.stringify(values) });
        renderTrace(res.data);
      } catch (err) {
        withRetry(out, 'error', { title: 'Trace failed', message: err.message }, () => {});
      }
    });
  }

  // ---------------------------------------------------------------------
  // 9. ALERTS & RUN HISTORY
  // ---------------------------------------------------------------------
  async function loadAlertsAndRuns() {
    const runsBody = document.querySelector('#table-runs tbody');
    try {
      const runs = await api('/runs?limit=25');
      runsBody.innerHTML = runs.data.length ? runs.data.map((r) => `
        <tr><td><code style="font-size:11px;">${escapeHtml(r.run_id)}</code></td><td>${escapeHtml(r.stage)}</td><td>${jobChipHTML(r.status)}</td>
        <td>${r.current_stage ? escapeHtml(formatStage(r.current_stage)) : '—'}</td><td>${new Date(r.created_at.replace(' ', 'T') + 'Z').toLocaleString()}</td></tr>`).join('')
        : `<tr><td colspan="5">${stateHTML('empty', { title: 'No runs yet', message: 'Train the classical or quantum model to see run history here.' })}</td></tr>`;
    } catch (e) {
      runsBody.innerHTML = `<tr><td colspan="5">${stateHTML('error', { title: 'Could not load run history', message: e.message })}</td></tr>`;
    }

    const alertsBox = document.getElementById('alerts-list');
    try {
      const alerts = await api('/alerts?limit=25');
      alertsBox.innerHTML = alerts.data.length ? alerts.data.map((a) => `
        <div class="evidence-block"><h5>${escapeHtml(a.severity.toUpperCase())} · ${new Date(a.created_at.replace(' ', 'T') + 'Z').toLocaleString()}</h5><p style="margin:0;font-size:13px;">${escapeHtml(a.message)}</p></div>`).join('')
        : stateHTML('empty', { title: 'No alerts', message: 'Alerts appear here only when a real detection (a batch flag or live monitor trigger) raises one — nothing is pre-populated.' });
    } catch (e) {
      alertsBox.innerHTML = stateHTML('error', { title: 'Could not load alerts', message: e.message });
    }
  }

  // ---------------------------------------------------------------------
  // 10. ASSISTANT & DOCS
  // ---------------------------------------------------------------------
  function appendChatMessage(rawText, who) {
    // Escape FIRST (so no HTML/script can be injected via a user message
    // or a reflected value in the assistant's response), THEN turn
    // newlines into <br> for readability.
    const safeHtml = escapeHtml(rawText).replace(/\n/g, '<br>');
    const messages = document.getElementById('chat-messages');
    const el = document.createElement('div');
    el.className = `chat-msg ${who}`;
    el.innerHTML = `<div class="msg-avatar"><i class="fa-solid ${who === 'user' ? 'fa-user' : 'fa-robot'}" aria-hidden="true"></i></div><div class="msg-bubble">${safeHtml}</div>`;
    messages.appendChild(el);
    messages.scrollTop = messages.scrollHeight;
    if (hasAnime) anime({ targets: el, opacity: [0, 1], translateY: [8, 0], duration: 240, easing: 'easeOutCubic' });
  }

  function setupChat() {
    document.getElementById('form-chat').addEventListener('submit', async (e) => {
      e.preventDefault();
      const input = document.getElementById('chat-input');
      const text = input.value.trim();
      if (!text) return;
      appendChatMessage(text, 'user');
      input.value = '';
      try {
        const res = await api('/chat', { method: 'POST', body: JSON.stringify({ message: text }) });
        appendChatMessage(res.data.response, 'bot');
      } catch (err) {
        appendChatMessage(`Sorry, I couldn't process that: ${err.message}`, 'bot');
      }
    });
    document.querySelectorAll('.prompt-chip').forEach((chip) => {
      const fire = () => {
        document.getElementById('chat-input').value = chip.dataset.query;
        document.getElementById('form-chat').requestSubmit();
      };
      chip.addEventListener('click', fire);
      chip.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fire(); } });
    });
  }

  // ---------------------------------------------------------------------
  // Wiring
  // ---------------------------------------------------------------------
  // Polls /monitor/status until provider_status leaves `pendingStatus`
  // (e.g. 'connecting' after Start, 'stopping' after Stop) or a timeout
  // is hit — so the button's toast reflects what actually happened
  // server-side instead of firing the instant the HTTP call returns.
  async function pollMonitorUntilSettled(pendingStatus, { timeoutMs = 10000, intervalMs = 500 } = {}) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const res = await api('/monitor/status');
      if (res.data.provider_status !== pendingStatus) return res.data;
      await new Promise((r) => setTimeout(r, intervalMs));
    }
    return api('/monitor/status').then((r) => r.data);
  }

  function setupMonitorControls() {
    const startBtn = document.getElementById('btn-monitor-start');
    const stopBtn = document.getElementById('btn-monitor-stop');
    const input = document.getElementById('inp-monitor-wallet');
    const box = document.getElementById('live-score-output');

    document.getElementById('form-monitor-wallet').addEventListener('submit', async (e) => {
      e.preventDefault();
      const addr = input.value.trim();
      if (!addr) { toast('Enter a wallet address first', 'error'); return; }
      if (!isLikelyEthAddress(addr)) { toast("That doesn't look like a valid 0x wallet address (0x + 40 hex characters)", 'error'); return; }

      startBtn.disabled = true;
      box.innerHTML = stateHTML('loading', {
        title: 'Starting',
        message: 'Connecting to the live Ethereum feed and beginning to watch this wallet…',
      });
      try {
        const statusRes = await api('/monitor/status');
        if (statusRes.data.mode !== 'live') {
          throw new Error('Live Monitoring Mode is disabled — set ETHEREUM_RPC_URL to enable it.');
        }
        if (statusRes.data.provider_status !== 'connected' && statusRes.data.provider_status !== 'connecting') {
          await api('/monitor/start', { method: 'POST' });
          await pollMonitorUntilSettled('connecting');
        }
        if (activeMonitoredWallet && activeMonitoredWallet !== addr) {
          await api(`/monitor/wallets/${encodeURIComponent(activeMonitoredWallet)}`, { method: 'DELETE' });
        }
        await api('/monitor/wallets', { method: 'POST', body: JSON.stringify({ wallet_address: addr }) });
        activeMonitoredWallet = addr;
        await loadMonitor();
      } catch (e) {
        box.innerHTML = stateHTML('error', { title: 'Could not start monitoring', message: e.message });
      } finally {
        startBtn.disabled = false;
      }
    });

    stopBtn.addEventListener('click', async () => {
      if (!activeMonitoredWallet) return;
      stopBtn.disabled = true;
      try {
        await api(`/monitor/wallets/${encodeURIComponent(activeMonitoredWallet)}`, { method: 'DELETE' });
        activeMonitoredWallet = null;
        box.innerHTML = '';
        await loadMonitor();
      } catch (e) {
        toast(e.message, 'error');
      } finally {
        stopBtn.disabled = false;
      }
    });
  }

  function setupDatasetControls() {
    document.getElementById('btn-run-analyze').addEventListener('click', () => runAnalyze(true));
    document.getElementById('csv-file-input').addEventListener('change', async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const statusEl = document.getElementById('upload-status-msg');
      statusEl.textContent = 'Uploading…';
      const formData = new FormData();
      formData.append('file', file);
      try {
        const res = await fetch('/upload', { method: 'POST', body: formData });
        const body = await res.json();
        if (!res.ok || !body.success) throw new Error(body.error || 'Upload failed');
        statusEl.textContent = body.data.message;
        toast('Dataset uploaded', 'success');
        loadedTabs.delete('dataset');
        activateTab('dataset');
      } catch (err) {
        statusEl.textContent = '';
        toast(err.message, 'error');
      }
    });
    document.getElementById('form-replay-row').addEventListener('submit', async (e) => {
      e.preventDefault();
      const idx = document.getElementById('inp-replay-index').value;
      const box = document.getElementById('replay-result-box');
      box.innerHTML = stateHTML('loading', { title: 'Replaying row', message: `Replaying row ${idx} through the live analysis pipeline…` });
      try {
        const res = await api('/replay/row', { method: 'POST', body: JSON.stringify({ row_index: Number(idx) }) });
        const t = res.data;
        box.innerHTML = `<div class="evidence-block"><h5>${escapeHtml(t.replay_mode)}</h5>
          ${riskBadgeHTML(t.final_result.risk_level)}
          <p style="margin-top:8px;font-size:12.5px;">${escapeHtml(t.final_result.explanation)}</p></div>`;
      } catch (err) {
        withRetry(box, 'error', { title: 'Replay failed', message: err.message }, () => document.getElementById('form-replay-row').requestSubmit());
      }
    });
  }

  // ---------------------------------------------------------------------
  // System Activity Log (bottom panel) — polls real backend events
  // (Ethereum RPC connects/fallbacks, Groq assistant calls, training job
  // stages) so the user can see what's actually happening server-side.
  // Never a fabricated/simulated entry — only what utils.activity_log
  // recorded when the real event occurred.
  // ---------------------------------------------------------------------
  let systemLogLastId = 0;
  let systemLogEntries = [];
  const SYSTEM_LOG_MAX_ENTRIES = 200;

  function formatSystemLogDetail(detail) {
    if (!detail) return '';
    return Object.entries(detail).map(([k, v]) => `${k}=${v}`).join(', ');
  }

  function renderSystemLog() {
    const list = document.getElementById('system-log-list');
    const count = document.getElementById('system-log-count');
    count.textContent = `${systemLogEntries.length} event${systemLogEntries.length === 1 ? '' : 's'}`;
    if (!systemLogEntries.length) {
      list.innerHTML = `<li><span class="sl-msg">No backend activity observed yet.</span></li>`;
      return;
    }
    list.innerHTML = systemLogEntries.map((ev) => `
      <li class="level-${escapeHtml(ev.level || 'info')}">
        <span class="sl-time">${new Date(ev.timestamp).toLocaleTimeString()}</span>
        <span class="sl-component">${escapeHtml(ev.component)}</span>
        <span class="sl-msg">${escapeHtml(formatStage(ev.event))}${ev.detail ? ' — ' + escapeHtml(formatSystemLogDetail(ev.detail)) : ''}</span>
      </li>`).join('');
  }

  async function pollSystemLog() {
    try {
      const res = await api(`/system/activity?since_id=${systemLogLastId}&limit=100`);
      const events = res.data || [];
      if (!events.length) return;
      systemLogLastId = events[events.length - 1].id;
      systemLogEntries = systemLogEntries.concat(events).slice(-SYSTEM_LOG_MAX_ENTRIES);
      renderSystemLog();
    } catch (e) {
      // Silent — the log panel is a diagnostic aid, not a critical path;
      // a failed poll just tries again on the next interval.
    }
  }

  function setupSystemLog() {
    const panel = document.getElementById('system-log-panel');
    const toggle = document.getElementById('system-log-toggle');
    const body = document.getElementById('system-log-body');
    toggle.addEventListener('click', () => {
      const open = panel.classList.toggle('open');
      toggle.setAttribute('aria-expanded', String(open));
      body.hidden = !open;
    });
    pollSystemLog();
    setInterval(pollSystemLog, 4000);
  }

  document.addEventListener('DOMContentLoaded', () => {
    setupNav();
    setupMonitorControls();
    setupDatasetControls();
    setupClassicalTraining();
    setupQuantumTraining();
    setupPredictForm();
    setupTraceForm();
    setupChat();
    setupSystemLog();

    tabLoaders.overview = loadOverview;
    tabLoaders.monitor = loadMonitor;
    tabLoaders.dataset = loadDataset;
    tabLoaders.features = loadFeatures;
    tabLoaders.classical = loadClassical;
    tabLoaders.quantum = loadQuantum;
    tabLoaders.alerts = loadAlertsAndRuns;

    refreshHeaderBadges();
    setInterval(refreshHeaderBadges, 15000);
    startMonitorPolling();
    loadOverview();
    loadedTabs.add('overview');
  });
})();
