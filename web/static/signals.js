const regimeBannerElement = document.getElementById('regime-banner');
const messageElement = document.getElementById('message');
const filtersElement = document.getElementById('filters');
const summaryElement = document.getElementById('summary');
const distributionTitleElement = document.getElementById('distribution-title');
const distributionElement = document.getElementById('distribution');
const presetTop300FirstTop5Button = document.getElementById('preset-top300-first-top5');
const presetSecondBuyButton = document.getElementById('preset-second-buy');
const presetFirstQualityButton = document.getElementById('preset-first-quality');
const presetThirdBuyButton = document.getElementById('preset-third-buy');
const sideStatsTitleElement = document.getElementById('side-stats-title');
const sideStatsElement = document.getElementById('side-stats');
const industryStatsTitleElement = document.getElementById('industry-stats-title');
const industryStatsElement = document.getElementById('industry-stats');
const conceptStatsTitleElement = document.getElementById('concept-stats-title');
const conceptStatsElement = document.getElementById('concept-stats');
const signalsBodyElement = document.getElementById('signals-body');
const signalCountElement = document.getElementById('signal-count');

let runs = [];
let dashboardData = null;
let selectedBucketIndex = null;
let industries = [];
let concepts = [];

function showMessage(text, isError = false) {
  messageElement.style.display = text ? 'block' : 'none';
  messageElement.style.borderColor = isError ? '#fecaca' : '#fed7aa';
  messageElement.style.background = isError ? '#fef2f2' : '#fff7ed';
  messageElement.style.color = isError ? '#991b1b' : '#9a3412';
  messageElement.textContent = text || '';
}

function formatNumber(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '-';
  return Number(value).toLocaleString('zh-CN', { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function metricLabel(metricName) {
  if (metricName === 'quality') return '盈利质量';
  if (metricName === 'composite') return '综合分';
  return '稳定概率';
}

function formatDeltaPct(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '';
  const pct = Number(value) * 100;
  return `${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%`;
}

function renderAttributions(signal, sortBy) {
  const attrs = signal.attributions;
  const fallbackText = signal.top_reasons || '';
  if (!attrs || typeof attrs !== 'object') {
    if (!fallbackText) return '-';
    return `<span title="${escapeHtml(fallbackText)}">${escapeHtml(fallbackText)}</span>`;
  }
  const preferQuality = sortBy === 'quality' || (signal.target_group === 'first' && (attrs.quality_positive || attrs.quality_negative));
  const posList = (preferQuality && attrs.quality_positive && attrs.quality_positive.length)
    ? attrs.quality_positive
    : (attrs.positive || []);
  const negList = (preferQuality && attrs.quality_negative && attrs.quality_negative.length)
    ? attrs.quality_negative
    : (attrs.negative || []);
  const prefix = preferQuality && ((attrs.quality_positive && attrs.quality_positive.length) || (attrs.quality_negative && attrs.quality_negative.length)) ? '质' : '稳';

  const tags = [];
  for (const item of posList.slice(0, 2)) {
    const tip = `${prefix}加分 | ${item.feature}: 当前=${item.value ?? '-'} / 基准=${item.baseline ?? '-'} (${formatDeltaPct(item.deltaProb)})`;
    tags.push(`<span class="attr-tag pos" title="${escapeHtml(tip)}">${escapeHtml(item.feature)} ${formatDeltaPct(item.deltaProb)}</span>`);
  }
  for (const item of negList.slice(0, 2)) {
    const tip = `${prefix}扣分 | ${item.feature}: 当前=${item.value ?? '-'} / 基准=${item.baseline ?? '-'} (${formatDeltaPct(item.deltaProb)})`;
    tags.push(`<span class="attr-tag neg" title="${escapeHtml(tip)}">${escapeHtml(item.feature)} ${formatDeltaPct(item.deltaProb)}</span>`);
  }
  if (!tags.length) {
    return fallbackText ? `<span title="${escapeHtml(fallbackText)}">${escapeHtml(fallbackText)}</span>` : '-';
  }
  return `<div class="attr-tags" title="${escapeHtml(fallbackText)}">${tags.join('')}</div>`;
}

function formatPct(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '-';
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function metric(label, value) {
  return `<div class="metric"><div class="metric-label">${label}</div><div class="metric-value">${value}</div></div>`;
}

function parseOptionalNumber(value) {
  if (value === null || value === undefined || value === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function scoreRangeLabel(filters) {
  const scoreMin = parseOptionalNumber(filters && filters.score_min);
  const scoreMax = parseOptionalNumber(filters && filters.score_max);
  if (scoreMin === null && scoreMax === null) return '全部';
  const left = scoreMin === null ? '0.0%' : formatPct(scoreMin);
  const right = scoreMax === null ? '100.0%' : formatPct(scoreMax);
  return `${left}-${right}`;
}

function targetGroupLabel(value) {
  if (value === 'first') return '一类';
  if (value === 'second') return '二类';
  if (value === 'third') return '三类';
  return value || '-';
}

function targetTypesLabel(value) {
  if (Array.isArray(value)) return value.join('/');
  if (typeof value === 'string') {
    const clean = value.trim();
    if (!clean) return '-';
    try {
      const parsed = JSON.parse(clean);
      if (Array.isArray(parsed)) return parsed.join('/');
    } catch (_) {
      return clean;
    }
    return clean;
  }
  return '-';
}

function renderRunOptions(selectedRunId) {
  const select = filtersElement.run_id;
  select.innerHTML = runs.map(run => {
    const modelLabel = [run.model_name, targetGroupLabel(run.target_group), targetTypesLabel(run.target_bsp_types)]
      .filter(Boolean)
      .join(' ');
    const label = `#${run.id} ${modelLabel} ${run.created_at || run.finished_at || ''} 候选${run.candidate_count}`;
    const selected = String(run.id) === String(selectedRunId) ? 'selected' : '';
    return `<option value="${run.id}" ${selected}>${label}</option>`;
  }).join('');
}

function renderIndustryOptions(selectedIndustry) {
  const select = filtersElement.industry;
  const options = [{ industry: 'all', label: '全部', code_count: null }, ...industries.map(item => ({
    industry: item.industry,
    label: item.industry,
    code_count: item.code_count,
  }))];
  select.innerHTML = options.map(item => {
    const selected = String(item.industry) === String(selectedIndustry || 'all') ? 'selected' : '';
    const suffix = item.code_count == null ? '' : ` (${item.code_count})`;
    return `<option value="${item.industry}" ${selected}>${item.label}${suffix}</option>`;
  }).join('');
}

function renderConceptOptions(selectedConcept) {
  const select = filtersElement.concept;
  const options = [{ concept_code: 'all', concept_name: '全部', code_count: null }, ...concepts];
  select.innerHTML = options.map(item => {
    const selected = String(item.concept_code) === String(selectedConcept || 'all') ? 'selected' : '';
    const suffix = item.code_count == null ? '' : ` (${item.code_count})`;
    return `<option value="${item.concept_code}" ${selected}>${item.concept_name}${suffix}</option>`;
  }).join('');
}

function renderMarketRegime(regime) {
  if (!regimeBannerElement) return;
  if (!regime || !regime.available) {
    regimeBannerElement.style.display = 'none';
    regimeBannerElement.innerHTML = '';
    return;
  }
  const cls = regime.allow_open ? 'allow' : 'defensive';
  regimeBannerElement.className = cls;
  regimeBannerElement.style.display = 'flex';
  const distText = regime.dist_pct != null ? formatDeltaPct(regime.dist_pct) : '-';
  const breadthParts = [];
  if (regime.hot_ratio != null) breadthParts.push(`热点 ${formatPct(regime.hot_ratio)}`);
  if (regime.ice_ratio != null) breadthParts.push(`冰点 ${formatPct(regime.ice_ratio)}`);
  const breadthHtml = breadthParts.length
    ? `<span>宽度(${escapeHtml(regime.breadth_date || '')}): <strong>${breadthParts.join(' / ')}</strong></span>`
    : '';
  regimeBannerElement.innerHTML = `
    <div class="regime-main">
      <span class="regime-pill ${cls}">${escapeHtml(regime.label || '')}</span>
      <div class="regime-metrics">
        <span>${escapeHtml(regime.benchmark_name || '沪深300')} ${escapeHtml(regime.kl_type || '30M')}: <strong>${formatNumber(regime.latest_close, 2)}</strong> vs MA${regime.ma_bars || 40} <strong>${formatNumber(regime.ma_value, 2)}</strong> (${distText})</span>
        ${breadthHtml}
        <span>时间: ${escapeHtml(regime.latest_time || '-')}</span>
      </div>
    </div>
    <div class="regime-advice">${escapeHtml(regime.advice || '')}</div>
  `;
}

function renderSummary(data) {
  const summary = data.summary || {};
  const run = data.selected_run || {};
  const filters = data.filters || {};
  const qualityTag = summary.quality_model_tag ? ` · ${summary.quality_model_tag}` : '';
  const modelText = `${summary.model_name || run.model_name || '-'} / ${targetGroupLabel(summary.target_group || run.target_group)}${qualityTag}`;
  const poolLabel = filters.liquidity_pool === 'top300'
    ? 'Top300大盘'
    : (filters.liquidity_pool === 'top800' ? 'Top800中大盘' : '全A');
  const topPctVal = Number(filters.quality_top_pct || 0);
  const topPctLabel = topPctVal > 0
    ? `Top${Math.round(topPctVal * 100)}%${filters.quality_top_pct_cutoff != null ? ` (>=${formatPct(filters.quality_top_pct_cutoff)})` : ''}`
    : '关闭';
  summaryElement.innerHTML = [
    metric('模型 / 类型', modelText),
    metric('扫描股票', formatNumber(summary.scan_code_count ?? run.scan_code_count)),
    metric('成功 / 失败', `${formatNumber(summary.success_code_count ?? run.success_code_count)} / ${formatNumber(summary.failure_code_count ?? run.failure_code_count)}`),
    metric('候选总数', formatNumber(summary.candidate_count ?? run.candidate_count)),
    metric('过滤后', formatNumber(summary.filtered_count ?? run.filtered_count)),
    metric('买 / 卖候选', `${formatNumber(summary.buy_candidate_count ?? run.buy_candidate_count)} / ${formatNumber(summary.sell_candidate_count ?? run.sell_candidate_count)}`),
    metric('均盈利质量', formatPct(summary.avg_quality)),
    metric('均综合分', formatPct(summary.avg_composite)),
    metric('流动性池 / 分位', `${poolLabel} / ${topPctLabel}`),
    metric('最小稳定 / 质量', `${formatPct(filters.min_prob ?? summary.min_prob)} / ${formatPct(filters.min_quality ?? 0)}`),
    metric('分数区间', scoreRangeLabel(filters)),
    metric('运行ID', `#${run.id || '-'}`),
  ].join('');
}

function renderDistribution(items) {
  const totalCount = items.reduce((sum, item) => sum + Number(item.count || 0), 0);
  distributionElement.innerHTML = items.map((item, index) => {
    const count = Number(item.count || 0);
    const share = totalCount > 0 ? count / totalCount : 0;
    const widthPct = Math.round(share * 1000) / 10;
    const bucketStart = Number(String(item.bucket).split('-')[0]);
    const tone = bucketStart >= 0.7 ? 'high' : (bucketStart >= 0.4 ? 'mid' : 'low');
    const fillWidth = count > 0 ? Math.max(widthPct, 1) : 0;
    const selectedClass = index === selectedBucketIndex ? ' is-selected' : '';
    return `<div class="bar-line${selectedClass}" data-bucket-index="${index}" data-score-min="${item.score_min}" data-score-max="${item.score_max}" title="筛选 ${item.bucket} 分数段的信号">
      <span>${item.bucket}</span>
      <span class="bar-track"><span class="bar-fill ${tone}" style="width:${fillWidth}%"></span></span>
      <span>${count}</span>
      <span class="bar-pct">${widthPct.toFixed(1)}%</span>
    </div>`;
  }).join('');
}

function renderSideStats(items, title) {
  sideStatsTitleElement.textContent = title;
  sideStatsElement.innerHTML = (items || []).map(item => (
    `<tr><td>${item.signal_side === 'buy' ? '买' : '卖'}</td><td>候选 ${item.candidate_count}</td><td>高分 ${item.high_score_count}</td><td>均值 ${formatPct(item.avg_probability)}</td></tr>`
  )).join('');
}

function renderIndustryStats(items, title) {
  industryStatsTitleElement.textContent = title;
  industryStatsElement.innerHTML = (items || []).map(item => (
    `<tr>
      <td><button class="stat-link" type="button" data-industry="${item.industry}" data-side="both">${item.industry}</button></td>
      <td>${item.candidate_count}</td>
      <td><button class="stat-link" type="button" data-industry="${item.industry}" data-side="buy">买 ${item.buy_count}</button></td>
      <td><button class="stat-link" type="button" data-industry="${item.industry}" data-side="sell">卖 ${item.sell_count}</button></td>
      <td>均值 ${formatPct(item.avg_probability)}</td>
    </tr>`
  )).join('');
}

function renderConceptStats(items, title) {
  conceptStatsTitleElement.textContent = title;
  conceptStatsElement.innerHTML = (items || []).map(item => (
    `<tr>
      <td><button class="stat-link" type="button" data-concept="${item.concept_code}" data-side="both">${item.concept_name}</button></td>
      <td>${item.candidate_count}</td>
      <td><button class="stat-link" type="button" data-concept="${item.concept_code}" data-side="buy">买 ${item.buy_count}</button></td>
      <td><button class="stat-link" type="button" data-concept="${item.concept_code}" data-side="sell">卖 ${item.sell_count}</button></td>
      <td>均值 ${formatPct(item.avg_probability)}</td>
    </tr>`
  )).join('');
}

function renderStats(data) {
  const stats = data.stats || {};
  const distribution = stats.probability_distribution || [];
  if (distributionTitleElement) {
    distributionTitleElement.textContent = `分数分布（${metricLabel(data.score_metric || 'probability')}）`;
  }
  renderDistribution(distribution);
  if (selectedBucketIndex !== null && distribution[selectedBucketIndex]) {
    const bucket = distribution[selectedBucketIndex];
    renderSideStats(bucket.side_stats || [], `方向对比（${bucket.bucket}）`);
    renderIndustryStats(bucket.industry_stats || [], `行业统计（${bucket.bucket}）`);
    renderConceptStats(bucket.concept_stats || [], `概念统计（${bucket.bucket}）`);
  } else {
    renderSideStats(stats.side_stats || [], '方向对比（全部）');
    renderIndustryStats(stats.industry_stats || [], '行业统计（全部）');
    renderConceptStats(stats.concept_stats || [], '概念统计（全部）');
  }
}

function renderLiquidityCell(signal) {
  const rank = signal.liquidity_rank;
  const amtYi = signal.avg_daily_amount_yi;
  if (rank == null && amtYi == null) return '-';
  const rankHtml = rank != null
    ? `<span class="rank-pill${rank <= 300 ? ' liq' : ''}">#${rank}</span>`
    : '';
  const amtHtml = amtYi != null ? `<span class="liq-sub">${formatNumber(amtYi, 1)}亿</span>` : '';
  return `${rankHtml}${amtHtml}`;
}

function renderQualityCell(signal) {
  const base = formatPct(signal.quality_probability);
  const topRank = signal.quality_top_pct_rank;
  if (topRank == null || signal.quality_probability == null) return base;
  const pctNum = Math.max(1, Math.round(Number(topRank) * 100));
  const pillClass = pctNum <= 10 ? 'rank-pill top' : 'rank-pill';
  return `${base}<span class="${pillClass}" title="同批截面分位 Top ${pctNum}%">T${pctNum}%</span>`;
}

function renderAtrWeightCell(signal) {
  const wt = signal.suggested_weight_pct;
  const atr = signal.atr_14_pct;
  if (wt == null && atr == null) return '-';
  const wtText = wt != null ? `<strong>${formatPct(wt)}</strong>` : '-';
  const atrText = atr != null ? `<span class="liq-sub">ATR ${formatPct(atr)}</span>` : '';
  return `<span title="因果30M ATR14倒数加权建议单票仓位（基准10%，范围3%~15%）">${wtText}${atrText}</span>`;
}

function renderSignals(signals) {
  const sortBy = (dashboardData && dashboardData.filters && dashboardData.filters.sort_by) || 'probability';
  signalCountElement.textContent = `${signals.length} 条`;
  signalsBodyElement.innerHTML = signals.map(signal => {
    const sideClass = signal.signal_side === 'buy' ? 'buy' : 'sell';
    const sideText = signal.signal_side === 'buy' ? '买' : '卖';
    const modelText = `${targetGroupLabel(signal.target_group)} ${signal.target_bsp_types || ''}`.trim();
    const signalTime = signal.signal_time || signal.open_time || '-';
    return `<tr>
      <td><a class="chart-link stock-name" href="${signal.chart_url}" target="_blank" rel="noopener"><span>${escapeHtml(signal.name || signal.code)}</span><span class="stock-code">${escapeHtml(signal.code)}</span></a></td>
      <td>${escapeHtml(signal.industry || '-')}</td>
      <td><span class="side ${sideClass}">${sideText}</span></td>
      <td><span class="model-tag" title="${escapeHtml(signal.model_name || '')}">${escapeHtml(modelText || '-')}</span></td>
      <td title="signal: ${escapeHtml(signalTime)}">${escapeHtml(signalTime)}</td>
      <td class="prob">${formatPct(signal.probability)}</td>
      <td class="quality-prob">${renderQualityCell(signal)}</td>
      <td class="composite-score">${formatPct(signal.composite_score)}</td>
      <td>${renderLiquidityCell(signal)}</td>
      <td>${renderAtrWeightCell(signal)}</td>
      <td class="attr-cell">${renderAttributions(signal, sortBy)}</td>
      <td>${formatNumber(signal.price, 2)}</td>
      <td>${signal.bi_idx}</td>
      <td>${formatNumber(signal.candidate_divergence_rate, 3)}</td>
      <td>${formatPct(signal.entry_close_pos)}</td>
      <td>${formatPct(signal.child_close_pos)}</td>
      <td>${formatPct(signal.ma_dist_10)}</td>
      <td><a class="chart-link" href="${signal.chart_url}" target="_blank" rel="noopener">复盘</a></td>
    </tr>`;
  }).join('');
}

async function fetchJson(url) {
  const response = await fetch(url);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
  return data;
}

function paramsFromForm() {
  const params = new URLSearchParams();
  if (filtersElement.run_id.value) params.set('run_id', filtersElement.run_id.value);
  params.set('side', filtersElement.side.value || 'both');
  params.set('industry', filtersElement.industry.value || 'all');
  params.set('concept', filtersElement.concept.value || 'all');
  if (filtersElement.start_date.value) params.set('start_date', filtersElement.start_date.value);
  if (filtersElement.end_date.value) params.set('end_date', filtersElement.end_date.value);
  params.set('min_prob', filtersElement.min_prob.value !== '' ? filtersElement.min_prob.value : '0.6');
  params.set('min_quality', filtersElement.min_quality.value !== '' ? filtersElement.min_quality.value : '0');
  if (filtersElement.liquidity_pool) params.set('liquidity_pool', filtersElement.liquidity_pool.value || 'all');
  if (filtersElement.quality_top_pct) params.set('quality_top_pct', filtersElement.quality_top_pct.value || '0');
  if (filtersElement.max_per_industry) params.set('max_per_industry', filtersElement.max_per_industry.value || '0');
  params.set('sort_by', filtersElement.sort_by.value || 'probability');
  if (filtersElement.score_min.value) params.set('score_min', filtersElement.score_min.value);
  if (filtersElement.score_max.value) params.set('score_max', filtersElement.score_max.value);
  params.set('limit', filtersElement.limit.value || '200');
  return params;
}

function applyFiltersAndReload() {
  return loadDashboard().catch(error => {
    console.error(error);
    showMessage(error && error.message ? error.message : String(error), true);
  });
}

function syncSelectedBucketFromFilters(data) {
  const distribution = data.stats && data.stats.probability_distribution ? data.stats.probability_distribution : [];
  const scoreMin = parseOptionalNumber(data.filters && data.filters.score_min);
  const scoreMax = parseOptionalNumber(data.filters && data.filters.score_max);
  filtersElement.score_min.value = scoreMin === null ? '' : String(scoreMin);
  filtersElement.score_max.value = scoreMax === null ? '' : String(scoreMax);
  if (scoreMin === null && scoreMax === null) {
    selectedBucketIndex = null;
    return;
  }
  selectedBucketIndex = distribution.findIndex(item => {
    const itemMin = parseOptionalNumber(item.score_min);
    const itemMax = parseOptionalNumber(item.score_max);
    return Math.abs((itemMin ?? -1) - (scoreMin ?? -1)) < 0.000001
      && Math.abs((itemMax ?? -1) - (scoreMax ?? -1)) < 0.000001;
  });
  if (selectedBucketIndex < 0) selectedBucketIndex = null;
}

async function loadDashboard() {
  showMessage('', false);
  const params = paramsFromForm();
  const data = await fetchJson(`/api/signals/latest?${params.toString()}`);
  dashboardData = data;
  if (!data.available) {
    showMessage(data.message || '暂无扫描结果', false);
    summaryElement.innerHTML = '';
    signalsBodyElement.innerHTML = '';
    signalCountElement.textContent = '';
    return;
  }
  runs = data.runs || runs;
  industries = data.industry_options || industries;
  concepts = data.concept_options || concepts;
  syncSelectedBucketFromFilters(data);
  renderRunOptions(data.filters && data.filters.run_id);
  renderIndustryOptions(data.filters && data.filters.industry);
  renderConceptOptions(data.filters && data.filters.concept);
  renderMarketRegime(data.market_regime);
  renderSummary(data);
  renderStats(data);
  renderSignals(data.signals || []);
}

distributionElement.addEventListener('click', event => {
  const row = event.target.closest('[data-bucket-index]');
  if (!row || !dashboardData) return;
  const nextIndex = Number(row.getAttribute('data-bucket-index'));
  if (selectedBucketIndex === nextIndex) {
    filtersElement.score_min.value = '';
    filtersElement.score_max.value = '';
    selectedBucketIndex = null;
  } else {
    filtersElement.score_min.value = row.getAttribute('data-score-min') || '';
    filtersElement.score_max.value = row.getAttribute('data-score-max') || '';
    selectedBucketIndex = nextIndex;
  }
  void applyFiltersAndReload();
});

industryStatsElement.addEventListener('click', event => {
  const button = event.target.closest('[data-industry]');
  if (!button) return;
  filtersElement.industry.value = button.getAttribute('data-industry') || 'all';
  filtersElement.concept.value = 'all';
  filtersElement.side.value = button.getAttribute('data-side') || 'both';
  void applyFiltersAndReload();
});

conceptStatsElement.addEventListener('click', event => {
  const button = event.target.closest('[data-concept]');
  if (!button) return;
  filtersElement.concept.value = button.getAttribute('data-concept') || 'all';
  filtersElement.industry.value = 'all';
  filtersElement.side.value = button.getAttribute('data-side') || 'both';
  void applyFiltersAndReload();
});

filtersElement.industry.addEventListener('change', () => {
  filtersElement.concept.value = 'all';
  void applyFiltersAndReload();
});

filtersElement.concept.addEventListener('change', () => {
  filtersElement.industry.value = 'all';
  void applyFiltersAndReload();
});

filtersElement.side.addEventListener('change', () => {
  void applyFiltersAndReload();
});

if (filtersElement.liquidity_pool) {
  filtersElement.liquidity_pool.addEventListener('change', () => {
    void applyFiltersAndReload();
  });
}

if (filtersElement.quality_top_pct) {
  filtersElement.quality_top_pct.addEventListener('change', () => {
    void applyFiltersAndReload();
  });
}

if (filtersElement.max_per_industry) {
  filtersElement.max_per_industry.addEventListener('change', () => {
    void applyFiltersAndReload();
  });
}

filtersElement.sort_by.addEventListener('change', () => {
  filtersElement.score_min.value = '';
  filtersElement.score_max.value = '';
  selectedBucketIndex = null;
  void applyFiltersAndReload();
});

filtersElement.run_id.addEventListener('change', () => {
  filtersElement.score_min.value = '';
  filtersElement.score_max.value = '';
  selectedBucketIndex = null;
  void applyFiltersAndReload();
});

if (presetTop300FirstTop5Button) {
  presetTop300FirstTop5Button.addEventListener('click', () => {
    const firstRun = runs.find(r => r.target_group === 'first');
    if (firstRun) filtersElement.run_id.value = String(firstRun.id);
    filtersElement.side.value = 'buy';
    filtersElement.min_prob.value = '0.00';
    filtersElement.min_quality.value = '0.00';
    if (filtersElement.liquidity_pool) filtersElement.liquidity_pool.value = 'top300';
    if (filtersElement.quality_top_pct) filtersElement.quality_top_pct.value = '0.05';
    if (filtersElement.max_per_industry) filtersElement.max_per_industry.value = '2';
    filtersElement.sort_by.value = 'quality';
    filtersElement.score_min.value = '';
    filtersElement.score_max.value = '';
    selectedBucketIndex = null;
    void applyFiltersAndReload();
  });
}

if (presetSecondBuyButton) {
  presetSecondBuyButton.addEventListener('click', () => {
    const secondRun = runs.find(r => r.target_group === 'second');
    if (secondRun) filtersElement.run_id.value = String(secondRun.id);
    filtersElement.side.value = 'buy';
    filtersElement.min_prob.value = '0.85';
    filtersElement.min_quality.value = '0.40';
    if (filtersElement.liquidity_pool) filtersElement.liquidity_pool.value = 'all';
    if (filtersElement.quality_top_pct) filtersElement.quality_top_pct.value = '0';
    filtersElement.sort_by.value = 'composite';
    filtersElement.score_min.value = '';
    filtersElement.score_max.value = '';
    selectedBucketIndex = null;
    void applyFiltersAndReload();
  });
}

if (presetFirstQualityButton) {
  presetFirstQualityButton.addEventListener('click', () => {
    const firstRun = runs.find(r => r.target_group === 'first');
    if (firstRun) filtersElement.run_id.value = String(firstRun.id);
    filtersElement.side.value = 'buy';
    filtersElement.min_prob.value = '0.00';
    filtersElement.min_quality.value = '0.58';
    if (filtersElement.liquidity_pool) filtersElement.liquidity_pool.value = 'all';
    if (filtersElement.quality_top_pct) filtersElement.quality_top_pct.value = '0';
    filtersElement.sort_by.value = 'quality';
    filtersElement.score_min.value = '';
    filtersElement.score_max.value = '';
    selectedBucketIndex = null;
    void applyFiltersAndReload();
  });
}

if (presetThirdBuyButton) {
  presetThirdBuyButton.addEventListener('click', () => {
    const thirdRun = runs.find(r => r.target_group === 'third');
    if (thirdRun) filtersElement.run_id.value = String(thirdRun.id);
    filtersElement.side.value = 'buy';
    filtersElement.min_prob.value = '0.60';
    filtersElement.min_quality.value = '0.30';
    if (filtersElement.liquidity_pool) filtersElement.liquidity_pool.value = 'all';
    if (filtersElement.quality_top_pct) filtersElement.quality_top_pct.value = '0';
    filtersElement.sort_by.value = 'composite';
    filtersElement.score_min.value = '';
    filtersElement.score_max.value = '';
    selectedBucketIndex = null;
    void applyFiltersAndReload();
  });
}

async function init() {
  const runData = await fetchJson('/api/signals/runs?limit=20');
  runs = runData.runs || [];
  renderRunOptions(runs[0] && runs[0].id);
  await loadDashboard();
}

filtersElement.addEventListener('submit', event => {
  event.preventDefault();
  loadDashboard().catch(error => {
    console.error(error);
    showMessage(error && error.message ? error.message : String(error), true);
  });
});

init().catch(error => {
  console.error(error);
  showMessage(error && error.message ? error.message : String(error), true);
});
