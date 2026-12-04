const state = { items: [], query: '', coverage: 'all', signalFilter: 'all', minProbability: 0 };
const elements = {
  total: document.getElementById('total'),
  minuteCoverage: document.getElementById('minute-coverage'),
  latest: document.getElementById('latest'),
  scanCount: document.getElementById('scan-count'),
  scanMeta: document.getElementById('scan-meta'),
  models: document.getElementById('models'),
  rows: document.getElementById('rows'),
  empty: document.getElementById('empty'),
  visibleCount: document.getElementById('visible-count'),
  search: document.getElementById('search'),
  coverage: document.getElementById('coverage'),
  signalFilter: document.getElementById('signal-filter'),
  minProbability: document.getElementById('min-probability'),
};

function escapeHtml(value) {
  return String(value == null ? '' : value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#039;');
}

function renderModels(models) {
  const group = { first: '一类', second: '二类', third: '三类' };
  const side = { buy: '买', sell: '卖' };
  const quality = { usable: '可用', weak: '弱', experimental: '实验', error: '异常' };
  elements.models.innerHTML = models.map(model => {
    const auc = Number.isFinite(model.testAuc) ? model.testAuc.toFixed(3) : '--';
    const csAuc = Number.isFinite(model.dailyCsAuc) ? model.dailyCsAuc.toFixed(3) : null;
    const ap = Number.isFinite(model.averagePrecision) ? model.averagePrecision.toFixed(3) : '--';
    const csHtml = csAuc ? `<span>CS <strong>${csAuc}</strong></span>` : '';
    return `<div class="model"><div class="model-head"><strong>${escapeHtml(group[model.labelGroup] || model.labelGroup)}${escapeHtml(side[model.signalSide] || model.signalSide)}</strong><span class="quality ${escapeHtml(model.qualityStatus)}">${escapeHtml(quality[model.qualityStatus] || model.qualityStatus)}</span></div><div class="metrics"><span>AUC <strong>${auc}</strong></span>${csHtml}<span>AP <strong>${ap}</strong></span></div></div>`;
  }).join('');
}

function visibleItems() {
  const query = state.query.toLowerCase();
  return state.items.filter(item => {
    const matchesText = !query || item.code.toLowerCase().includes(query) || item.name.toLowerCase().includes(query);
    const matchesCoverage = state.coverage === 'all' || (state.coverage === 'minute' && item.minuteBars > 0) || (state.coverage === 'missing' && item.minuteBars === 0);
    const signals = Object.values(item.scanSignals || {});
    const matchingSignals = signals.filter(signal => {
      if (state.signalFilter === 'valid') return signal.hitMinProbability;
      if (['buy', 'sell'].includes(state.signalFilter)) return signal.signalSide === state.signalFilter;
      return true;
    });
    const matchesSignal = state.signalFilter === 'all' || matchingSignals.length > 0;
    const matchesProbability = state.minProbability === 0 || matchingSignals.some(signal => signal.probability >= state.minProbability);
    return matchesText && matchesCoverage && matchesSignal && matchesProbability;
  });
}

function renderScanSignal(signal, groupLabel) {
  if (!signal) return '<span class="muted">--</span>';
  const sideLabel = signal.signalSide === 'buy' ? '买' : '卖';
  const statusClass = signal.hitMinProbability ? 'hit' : 'candidate';
  const qualityPart = Number.isFinite(signal.qualityProbability) ? ` · 质${(signal.qualityProbability * 100).toFixed(0)}%` : '';
  const title = signal.hitMinProbability ? '达到本批次最低概率阈值' : '候选信号，未达到本批次最低概率阈值';
  return `<span title="${title}"><span class="scan-signal ${statusClass} ${escapeHtml(signal.signalSide)}"><strong>${groupLabel}${sideLabel}</strong><span class="scan-probability">${(signal.probability * 100).toFixed(1)}%${qualityPart}</span></span><span class="scan-time">${escapeHtml(signal.signalTime || '--')}</span></span>`;
}

function renderRows() {
  const items = visibleItems();
  elements.visibleCount.textContent = `(${items.length})`;
  elements.empty.style.display = items.length ? 'none' : 'block';
  elements.rows.innerHTML = items.map(item => `<tr><td><strong>${escapeHtml(item.name)}</strong></td><td class="code">${escapeHtml(item.code)}</td><td>${renderScanSignal(item.scanSignals && item.scanSignals.first, '一')}</td><td>${renderScanSignal(item.scanSignals && item.scanSignals.second, '二')}</td><td>${renderScanSignal(item.scanSignals && item.scanSignals.third, '三')}</td><td><span class="coverage"><span class="dot ${item.dayBars ? 'on' : ''}"></span>${item.dayBars.toLocaleString()}</span></td><td><span class="coverage"><span class="dot ${item.minuteBars ? 'on' : ''}"></span>${item.minuteBars.toLocaleString()}</span></td><td class="muted">${escapeHtml(item.latestTime || '--')}</td><td>${item.latestClose == null ? '--' : item.latestClose.toLocaleString(undefined, { maximumFractionDigits: 3 })}</td><td><a class="action" href="${escapeHtml(item.chartUrl)}">查看结构 →</a></td></tr>`).join('');
}

async function loadDashboard() {
  const response = await fetch('/api/indices');
  if (!response.ok) throw new Error(`加载失败 HTTP ${response.status}`);
  const payload = await response.json();
  state.items = payload.items || [];
  elements.total.textContent = payload.count.toLocaleString();
  elements.minuteCoverage.textContent = `${payload.summary.minuteCovered} / ${payload.count}`;
  elements.latest.textContent = payload.summary.latestData || '--';
  const validSignalCount = state.items.filter(item => Object.values(item.scanSignals || {}).some(signal => signal.hitMinProbability)).length;
  elements.scanCount.textContent = validSignalCount.toLocaleString();
  const groupNames = { first: '一类', second: '二类', third: '三类' };
  const runLabels = Object.entries(payload.scanRuns || {}).map(([group, run]) => `${groupNames[group] || group}#${run.runId} ${run.filteredCount}/${run.candidateCount}`);
  elements.scanMeta.textContent = runLabels.length ? `扫描 ${runLabels.join(' · ')}` : '尚无指数扫描批次';
  renderModels(payload.stabilityModels || []);
  renderRows();
}

elements.search.addEventListener('input', event => { state.query = event.target.value.trim(); renderRows(); });
elements.coverage.addEventListener('change', event => { state.coverage = event.target.value; renderRows(); });
elements.signalFilter.addEventListener('change', event => { state.signalFilter = event.target.value; renderRows(); });
elements.minProbability.addEventListener('change', event => { state.minProbability = Number(event.target.value); renderRows(); });
loadDashboard().catch(error => { elements.empty.style.display = 'block'; elements.empty.textContent = error.message; });
