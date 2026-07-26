const state = { items: [], query: '', coverage: 'all' };
const elements = {
  total: document.getElementById('total'),
  minuteCoverage: document.getElementById('minute-coverage'),
  latest: document.getElementById('latest'),
  models: document.getElementById('models'),
  rows: document.getElementById('rows'),
  empty: document.getElementById('empty'),
  visibleCount: document.getElementById('visible-count'),
  search: document.getElementById('search'),
  coverage: document.getElementById('coverage'),
};

function escapeHtml(value) {
  return String(value == null ? '' : value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#039;');
}

function renderModels(models) {
  const group = { first: '一类', second: '二类' };
  const side = { buy: '买', sell: '卖' };
  const quality = { usable: '可用', weak: '弱', experimental: '实验', error: '异常' };
  elements.models.innerHTML = models.map(model => {
    const auc = Number.isFinite(model.testAuc) ? model.testAuc.toFixed(3) : '--';
    const ap = Number.isFinite(model.averagePrecision) ? model.averagePrecision.toFixed(3) : '--';
    return `<div class="model"><div class="model-head"><strong>${escapeHtml(group[model.labelGroup] || model.labelGroup)}${escapeHtml(side[model.signalSide] || model.signalSide)}</strong><span class="quality ${escapeHtml(model.qualityStatus)}">${escapeHtml(quality[model.qualityStatus] || model.qualityStatus)}</span></div><div class="metrics"><span>AUC <strong>${auc}</strong></span><span>AP <strong>${ap}</strong></span></div></div>`;
  }).join('');
}

function visibleItems() {
  const query = state.query.toLowerCase();
  return state.items.filter(item => {
    const matchesText = !query || item.code.toLowerCase().includes(query) || item.name.toLowerCase().includes(query);
    const matchesCoverage = state.coverage === 'all' || (state.coverage === 'minute' && item.minuteBars > 0) || (state.coverage === 'missing' && item.minuteBars === 0);
    return matchesText && matchesCoverage;
  });
}

function renderRows() {
  const items = visibleItems();
  elements.visibleCount.textContent = `(${items.length})`;
  elements.empty.style.display = items.length ? 'none' : 'block';
  elements.rows.innerHTML = items.map(item => `<tr><td><strong>${escapeHtml(item.name)}</strong></td><td class="code">${escapeHtml(item.code)}</td><td><span class="coverage"><span class="dot ${item.dayBars ? 'on' : ''}"></span>${item.dayBars.toLocaleString()}</span></td><td><span class="coverage"><span class="dot ${item.minuteBars ? 'on' : ''}"></span>${item.minuteBars.toLocaleString()}</span></td><td class="muted">${escapeHtml(item.latestTime || '--')}</td><td>${item.latestClose == null ? '--' : item.latestClose.toLocaleString(undefined, { maximumFractionDigits: 3 })}</td><td><a class="action" href="${escapeHtml(item.chartUrl)}">查看结构 →</a></td></tr>`).join('');
}

async function loadDashboard() {
  const response = await fetch('/api/indices');
  if (!response.ok) throw new Error(`加载失败 HTTP ${response.status}`);
  const payload = await response.json();
  state.items = payload.items || [];
  elements.total.textContent = payload.count.toLocaleString();
  elements.minuteCoverage.textContent = `${payload.summary.minuteCovered} / ${payload.count}`;
  elements.latest.textContent = payload.summary.latestData || '--';
  renderModels(payload.stabilityModels || []);
  renderRows();
}

elements.search.addEventListener('input', event => { state.query = event.target.value.trim(); renderRows(); });
elements.coverage.addEventListener('change', event => { state.coverage = event.target.value; renderRows(); });
loadDashboard().catch(error => { elements.empty.style.display = 'block'; elements.empty.textContent = error.message; });
