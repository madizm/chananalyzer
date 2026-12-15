const trackSwitcherEl = document.getElementById('track-switcher');
const viewAwEl = document.getElementById('view-aw');
const viewEtfEl = document.getElementById('view-etf');
const viewStockEl = document.getElementById('view-stock');

// All-Weather view elements
const awAccountTabsEl = document.getElementById('aw-account-tabs');
const awAccountDescEl = document.getElementById('aw-account-desc');
const awKpiGridEl = document.getElementById('aw-kpi-grid');
const awNavLegendEl = document.getElementById('aw-nav-legend');
const awNavChartEl = document.getElementById('aw-nav-chart');
const awLtMetaEl = document.getElementById('aw-lt-meta');
const awLtBodyEl = document.getElementById('aw-lt-body');
const awBreadthPanelEl = document.getElementById('aw-breadth-panel');
const awBreadthMetaEl = document.getElementById('aw-breadth-meta');
const awBreadthGridEl = document.getElementById('aw-breadth-grid');
const awLeftSectorsEl = document.getElementById('aw-left-sectors');
const awPlanMetaEl = document.getElementById('aw-plan-meta');
const awPlanBodyEl = document.getElementById('aw-plan-body');
const awRebMetaEl = document.getElementById('aw-reb-meta');
const awRebBodyEl = document.getElementById('aw-reb-body');
const btnAwStepEl = document.getElementById('btn-aw-step');
const btnAwRefreshEl = document.getElementById('btn-aw-refresh');

// ETF view elements
const etfAccountTabsEl = document.getElementById('etf-account-tabs');
const etfAccountDescEl = document.getElementById('etf-account-desc');
const etfKpiGridEl = document.getElementById('etf-kpi-grid');
const etfNavLegendEl = document.getElementById('etf-nav-legend');
const etfNavChartEl = document.getElementById('etf-nav-chart');
const etfPlanMetaEl = document.getElementById('etf-plan-meta');
const etfPlanBodyEl = document.getElementById('etf-plan-body');
const etfHoldingsMetaEl = document.getElementById('etf-holdings-meta');
const etfHoldingsBodyEl = document.getElementById('etf-holdings-body');
const etfTranchesMetaEl = document.getElementById('etf-tranches-meta');
const etfTranchesGridEl = document.getElementById('etf-tranches-grid');
const etfRankingMetaEl = document.getElementById('etf-ranking-meta');
const etfRankingBodyEl = document.getElementById('etf-ranking-body');
const etfRebMetaEl = document.getElementById('etf-reb-meta');
const etfRebBodyEl = document.getElementById('etf-reb-body');
const btnEtfStepEl = document.getElementById('btn-etf-step');
const btnEtfRefreshEl = document.getElementById('btn-etf-refresh');

// Stock 30M view elements
const regimeBannerEl = document.getElementById('regime-banner');
const retrainAlertEl = document.getElementById('retrain-alert');
const messageEl = document.getElementById('message');
const accountTabsEl = document.getElementById('account-tabs');
const accountDescEl = document.getElementById('account-desc');
const kpiGridEl = document.getElementById('kpi-grid');
const navLegendEl = document.getElementById('nav-legend');
const navChartEl = document.getElementById('nav-chart');
const pendingCountEl = document.getElementById('pending-count');
const pendingBodyEl = document.getElementById('pending-body');
const positionsCountEl = document.getElementById('positions-count');
const positionsBodyEl = document.getElementById('positions-body');
const tradesCountEl = document.getElementById('trades-count');
const tradesBodyEl = document.getElementById('trades-body');
const recentOrdersCountEl = document.getElementById('recent-orders-count');
const recentOrdersBodyEl = document.getElementById('recent-orders-body');
const btnStepEl = document.getElementById('btn-step');
const btnRefreshEl = document.getElementById('btn-refresh');

const initParams = new URLSearchParams(window.location.search);
let currentAccountId = initParams.get('account_id') || '';
let currentEtfAccountId = initParams.get('etf_account_id') || '';
let currentAwAccountId = initParams.get('aw_account_id') || '';
const STOCK_IDS = new Set(['top300_ind2_atr12', 'top300_ind3_ma40', 'second_ma40_watch', 'manual_live']);
let currentTrack = initParams.get('tab') || (STOCK_IDS.has(currentAccountId) ? 'stock' : (currentEtfAccountId ? 'etf' : 'aw'));

function esc(v) {
  return String(v ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function fmtNum(v, d = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
  return Number(v).toLocaleString('zh-CN', { minimumFractionDigits: d, maximumFractionDigits: d });
}

function fmtPct(v, signed = false) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
  const pct = Number(v) * 100;
  const sign = signed && pct > 0 ? '+' : '';
  return `${sign}${pct.toFixed(2)}%`;
}

function toneClass(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '';
  return Number(v) > 0 ? 'pos-num' : (Number(v) < 0 ? 'neg-num' : '');
}

function showMsg(text, isError = false) {
  messageEl.style.display = text ? 'block' : 'none';
  messageEl.style.borderColor = isError ? '#fecaca' : '#fed7aa';
  messageEl.style.background = isError ? '#fef2f2' : '#fff7ed';
  messageEl.style.color = isError ? '#991b1b' : '#9a3412';
  messageEl.textContent = text || '';
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
  return data;
}

function renderRegime(regime) {
  if (!regime || !regime.available) {
    regimeBannerEl.style.display = 'none';
    return;
  }
  const allow = Boolean(regime.allow_open);
  const cls = allow ? 'allow' : 'defensive';
  const dist = regime.dist_pct != null ? fmtPct(regime.dist_pct, true) : '-';
  regimeBannerEl.className = cls;
  regimeBannerEl.style.display = 'flex';
  regimeBannerEl.innerHTML = `
    <div class="regime-main">
      <span class="regime-pill ${cls}">${esc(regime.label || '')}</span>
      <span>${esc(regime.benchmark_name || '沪深300')} 30M: <strong>${fmtNum(regime.latest_close, 2)}</strong> vs MA${regime.ma_bars || 40} <strong>${fmtNum(regime.ma_value, 2)}</strong> (${dist})</span>
      <span>最新时间: ${esc(regime.latest_time || '-')}</span>
    </div>
    <div style="font-size:12px;">${esc(regime.advice || '')}</div>
  `;
}

function renderAccountTabs(accounts, selectedId) {
  accountTabsEl.innerHTML = (accounts || []).map(acc => {
    const active = acc.id === selectedId ? ' active' : '';
    const modeLabel = acc.mode === 'manual' ? '人工校对' : '自动影子';
    const modeCls = acc.mode === 'manual' ? 'manual' : 'auto';
    return `
      <button type="button" class="acc-tab${active}" data-account-id="${esc(acc.id)}">
        <div class="acc-tab-title">
          <span>${esc(acc.name)}</span>
          <span class="mode-badge ${modeCls}">${modeLabel}</span>
        </div>
        <div class="acc-tab-sub">
          净值 ${fmtNum(acc.equity, 0)} (<span class="${toneClass(acc.total_return)}">${fmtPct(acc.total_return, true)}</span>) · 持仓 ${acc.open_positions} · 挂单 ${acc.pending_orders}
        </div>
      </button>
    `;
  }).join('');
}

function renderKpis(sel) {
  const k = sel.kpis || {};
  accountDescEl.innerHTML = `
    <strong>${esc(sel.name)}</strong>（${esc(sel.id)}） — ${esc(sel.description || '')}
    <span style="margin-left:10px;color:#64748b;">最后推进: ${esc(sel.last_processed_bar || '尚未推进')} · 已摄入扫描批次: #${sel.last_ingested_run_id || '-'}</span>
  `;

  if (k.retrain_alert) {
    retrainAlertEl.style.display = 'block';
    retrainAlertEl.textContent = `⚠ 模型监控预警：${k.retrain_alert}`;
  } else {
    retrainAlertEl.style.display = 'none';
  }

  const cards = [
    ['总权益', fmtNum(k.equity, 0), `现金 ${fmtNum(k.cash, 0)} / 市值 ${fmtNum(k.market_value, 0)}`, ''],
    ['累计收益', fmtPct(k.total_return, true), `基准沪深300: ${fmtPct(k.benchmark_return, true)}`, toneClass(k.total_return)],
    ['相对超额', fmtPct(k.excess_return, true), `Sharpe: ${fmtNum(k.sharpe_ratio, 2)}`, toneClass(k.excess_return)],
    ['最大回撤', fmtPct(k.max_drawdown), `仓位: ${fmtPct(k.exposure)} (${k.open_positions_count}/${k.max_positions})`, 'neg-num'],
    ['单行业最大暴露', `${k.cur_max_industry_positions || 0} 只 (${fmtPct(k.cur_max_industry_weight)})`, `平仓笔数: ${k.trade_count || 0} / PF: ${k.profit_factor ?? '-'}`, ''],
    ['胜率 / 漂移 / 滑点', `${k.win_rate != null ? fmtPct(k.win_rate) : '-'}`, `保留率: ${k.signal_retention_rate != null ? fmtPct(k.signal_retention_rate) : '待审计'}(n=${k.drift_audited_count || 0}) · 滑点: ${k.avg_slippage_bps != null ? `${k.avg_slippage_bps}bp` : '-'}`, ''],
  ];
  kpiGridEl.innerHTML = cards.map(([label, val, sub, cls]) => `
    <div class="kpi">
      <div class="kpi-label">${label}</div>
      <div class="kpi-value ${cls}">${val}</div>
      <div class="kpi-sub">${sub}</div>
    </div>
  `).join('');
}

function renderNavChart(navList) {
  if (!navList || navList.length === 0) {
    navLegendEl.textContent = '暂无每日净值记录';
    navChartEl.innerHTML = '<div style="color:#94a3b8;font-size:13px;padding:18px;text-align:center;">尚无每日净值数据，完成每日收盘推进后自动绘制。</div>';
    return;
  }
  const latest = navList[navList.length - 1];
  navLegendEl.textContent = `${navList[0].date} ~ ${latest.date}（共 ${navList.length} 交易日） | 蓝线: 模拟盘净值 (${fmtNum(latest.nav, 4)}) · 灰虚线: 沪深300 (${latest.benchmark_nav ? fmtNum(latest.benchmark_nav, 4) : '-'})`;

  const W = 960, H = 200, padL = 52, padR = 16, padT = 16, padB = 26;
  const navVals = navList.map(p => Number(p.nav || 1.0));
  const benchVals = navList.map(p => (p.benchmark_nav != null ? Number(p.benchmark_nav) : null));
  const allVals = [...navVals, ...benchVals.filter(v => v !== null), 1.0];
  let minY = Math.min(...allVals), maxY = Math.max(...allVals);
  if (maxY - minY < 0.01) { minY -= 0.01; maxY += 0.01; }
  const margin = (maxY - minY) * 0.1;
  minY -= margin; maxY += margin;

  const xAt = i => padL + (navList.length === 1 ? (W - padL - padR) / 2 : (i / (navList.length - 1)) * (W - padL - padR));
  const yAt = v => padT + ((maxY - v) / (maxY - minY)) * (H - padT - padB);

  const navPts = navVals.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
  const benchPts = benchVals.map((v, i) => v == null ? null : `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).filter(Boolean).join(' ');
  const baseY = yAt(1.0).toFixed(1);

  navChartEl.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:200px;display:block;">
      <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="#cbd5e1" stroke-dasharray="4 4" />
      <text x="6" y="${yAt(maxY) + 4}" font-size="11" fill="#64748b">${maxY.toFixed(3)}</text>
      <text x="6" y="${Number(baseY) + 4}" font-size="11" fill="#64748b">1.000</text>
      <text x="6" y="${yAt(minY) + 4}" font-size="11" fill="#64748b">${minY.toFixed(3)}</text>
      ${benchPts ? `<polyline fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="5 3" points="${benchPts}" />` : ''}
      ${navList.length > 1
        ? `<polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="${navPts}" />`
        : `<circle cx="${xAt(0)}" cy="${yAt(navVals[0])}" r="4.5" fill="#2563eb" />`}
      <text x="${padL}" y="${H - 6}" font-size="11" fill="#64748b">${esc(navList[0].date)}</text>
      <text x="${W - padR - 66}" y="${H - 6}" font-size="11" fill="#64748b">${esc(latest.date)}</text>
    </svg>
  `;
}

function renderPendingOrders(orders) {
  pendingCountEl.textContent = `${orders.length} 条待执行`;
  if (!orders.length) {
    pendingBodyEl.innerHTML = '<tr><td colspan="11" class="empty-row">当前无待执行挂单（可能处于 MA40 防御门控、无新增 Top5% 信号或已全部撮合）。</td></tr>';
    return;
  }
  pendingBodyEl.innerHTML = orders.map(o => `
    <tr>
      <td>#${o.id}</td>
      <td><a class="chart-link stock-name" href="${esc(o.chart_url)}" target="_blank"><span>${esc(o.name || o.code)}</span><span class="stock-code">${esc(o.code)}</span></a></td>
      <td>${esc(o.industry || '-')}</td>
      <td>${esc(o.signal_time)}</td>
      <td>${fmtNum(o.signal_price, 2)}</td>
      <td style="font-weight:700;color:#b45309;">${fmtPct(o.quality_prob)}</td>
      <td>${fmtPct(o.stability_prob)}</td>
      <td>${o.atr_14_pct != null ? fmtPct(o.atr_14_pct) : '-'} / <strong>${fmtPct(o.target_weight)}</strong></td>
      <td>${fmtNum(o.target_shares, 0)}</td>
      <td class="reason-cell" title="${esc(o.top_reasons || '')}">${esc(o.top_reasons || '-')}</td>
      <td>
        <button type="button" class="btn sm" data-fill-order="${o.id}" data-default-price="${o.signal_price}" data-default-shares="${o.target_shares || 0}">录入成交</button>
        <button type="button" class="btn secondary sm" data-skip-order="${o.id}">跳过</button>
      </td>
    </tr>
  `).join('');
}

function driftBadge(val) {
  if (val === 1) return '<span class="pill ok">保留</span>';
  if (val === 0) return '<span class="pill bad">已漂移</span>';
  return '<span class="pill muted">待审计(&lt;3日)</span>';
}

function renderOpenPositions(positions) {
  positionsCountEl.textContent = `${positions.length} 只持仓`;
  if (!positions.length) {
    positionsBodyEl.innerHTML = '<tr><td colspan="11" class="empty-row">当前空仓。</td></tr>';
    return;
  }
  positionsBodyEl.innerHTML = positions.map(p => {
    const t1Html = p.t1_sellable ? '<span class="pill ok">可卖</span>' : '<span class="pill warn">T+1锁仓</span>';
    const trailText = p.trailing_active && p.trailing_stop_price != null
      ? `<span class="pill ok">移动 ${fmtNum(p.trailing_stop_price, 2)}</span>`
      : '<span class="pill muted">未激活</span>';
    return `
      <tr>
        <td><a class="chart-link stock-name" href="${esc(p.chart_url)}" target="_blank"><span>${esc(p.name || p.code)}</span><span class="stock-code">${esc(p.code)}</span></a></td>
        <td>${esc(p.industry || '-')}</td>
        <td>${esc(p.entry_time)}</td>
        <td>${fmtNum(p.entry_price, 2)} / <strong>${fmtNum(p.last_price, 2)}</strong></td>
        <td>${fmtNum(p.shares, 0)} / ${fmtNum(p.market_value, 0)}</td>
        <td class="${toneClass(p.unrealized_pnl)}" style="font-weight:700;">${fmtNum(p.unrealized_pnl, 0)} (${fmtPct(p.unrealized_return, true)})</td>
        <td>${t1Html}</td>
        <td>SL ${fmtNum(p.sl_price, 2)} / ${trailText} / TP ${fmtNum(p.tp_price, 2)}</td>
        <td>${p.bars_held} / ${p.horizon_bars}</td>
        <td>${driftBadge(p.signal_retained)}</td>
        <td>
          <button type="button" class="btn danger sm" data-close-pos="${p.id}" data-default-price="${p.last_price}">手动平仓</button>
        </td>
      </tr>
    `;
  }).join('');
}

function renderTrades(trades) {
  tradesCountEl.textContent = `${trades.length} 笔历史成交`;
  if (!trades.length) {
    tradesBodyEl.innerHTML = '<tr><td colspan="11" class="empty-row">暂无已平仓交易记录。</td></tr>';
    return;
  }
  tradesBodyEl.innerHTML = trades.map(t => `
    <tr>
      <td><a class="chart-link stock-name" href="${esc(t.chart_url)}" target="_blank"><span>${esc(t.name || t.code)}</span><span class="stock-code">${esc(t.code)}</span></a></td>
      <td>${esc(t.industry || '-')}</td>
      <td>${esc(t.entry_time)} → ${esc(t.exit_time)}</td>
      <td>${fmtNum(t.entry_price, 2)} → ${fmtNum(t.exit_price, 2)}</td>
      <td>${fmtNum(t.shares, 0)}</td>
      <td class="${toneClass(t.net_pnl)}" style="font-weight:700;">${fmtNum(t.net_pnl, 0)} (${fmtPct(t.net_return, true)})</td>
      <td>${fmtNum(t.fees, 1)}</td>
      <td>${t.slippage_bps != null ? `${Number(t.slippage_bps).toFixed(1)} bp` : '-'}</td>
      <td>${t.holding_bars}</td>
      <td><span class="pill muted">${esc(t.exit_reason)}</span></td>
      <td>${driftBadge(t.signal_retained)}</td>
    </tr>
  `).join('');
}

function statusBadge(st) {
  if (st === 'filled') return '<span class="pill ok">已成交</span>';
  if (st === 'skipped') return '<span class="pill muted">已跳过</span>';
  if (String(st).startsWith('rejected_')) return `<span class="pill warn">${esc(st)}</span>`;
  return `<span class="pill muted">${esc(st)}</span>`;
}

function renderRecentOrders(orders) {
  recentOrdersCountEl.textContent = `${orders.length} 条记录`;
  if (!orders.length) {
    recentOrdersBodyEl.innerHTML = '<tr><td colspan="8" class="empty-row">暂无历史订单日志。</td></tr>';
    return;
  }
  recentOrdersBodyEl.innerHTML = orders.map(o => {
    const detail = o.status === 'filled'
      ? `成交 ${esc(o.fill_time || '')} @ ${fmtNum(o.fill_price, 2)} × ${fmtNum(o.filled_shares, 0)}股`
      : esc(o.reject_reason || '-');
    return `
      <tr>
        <td>#${o.id}</td>
        <td><a class="chart-link" href="${esc(o.chart_url)}" target="_blank">${esc(o.name || o.code)} (${esc(o.code)})</a></td>
        <td>${esc(o.industry || '-')}</td>
        <td>${esc(o.signal_time)}</td>
        <td>${fmtPct(o.quality_prob)}</td>
        <td>${statusBadge(o.status)}</td>
        <td>${detail}</td>
        <td>${o.slippage_bps != null ? `${Number(o.slippage_bps).toFixed(1)} bp` : '-'}</td>
      </tr>
    `;
  }).join('');
}

async function loadDashboard() {
  showMsg('');
  const qs = currentAccountId ? `?account_id=${encodeURIComponent(currentAccountId)}` : '';
  const data = await apiJson(`/api/paper/dashboard${qs}`);
  if (!data.available) {
    showMsg(data.message || '模拟盘暂不可用');
    return;
  }
  currentAccountId = data.selected_account.id;
  renderRegime(data.market_regime);
  renderAccountTabs(data.accounts, currentAccountId);
  renderKpis(data.selected_account);
  renderNavChart(data.daily_nav);
  renderPendingOrders(data.pending_orders || []);
  renderOpenPositions(data.open_positions || []);
  renderTrades(data.trades || []);
  renderRecentOrders(data.recent_orders || []);
}

accountTabsEl.addEventListener('click', ev => {
  const btn = ev.target.closest('[data-account-id]');
  if (!btn) return;
  currentAccountId = btn.getAttribute('data-account-id');
  const url = new URL(window.location.href);
  url.searchParams.set('account_id', currentAccountId);
  window.history.replaceState({}, '', url);
  loadDashboard().catch(e => showMsg(e.message, true));
});

btnRefreshEl.addEventListener('click', () => {
  loadDashboard().catch(e => showMsg(e.message, true));
});

btnStepEl.addEventListener('click', async () => {
  btnStepEl.disabled = true;
  try {
    const res = await apiJson('/api/paper/step', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ account_id: null, ingest_signals: true }),
    });
    const summary = (res.results || []).map(r => `${r.account_id}: 推进${r.bars_processed}bar/成交${r.fills}/平仓${r.exits}/新挂单${r.ingested_orders}`).join('；');
    await loadDashboard();
    showMsg(`推进完成：${summary}`);
  } catch (e) {
    showMsg(e.message, true);
  } finally {
    btnStepEl.disabled = false;
  }
});

pendingBodyEl.addEventListener('click', async ev => {
  const fillBtn = ev.target.closest('[data-fill-order]');
  if (fillBtn) {
    const orderId = Number(fillBtn.getAttribute('data-fill-order'));
    const defPx = fillBtn.getAttribute('data-default-price') || '';
    const defShares = fillBtn.getAttribute('data-default-shares') || '';
    const pxStr = window.prompt(`确认订单 #${orderId} 真实成交价（元）：`, defPx);
    if (pxStr === null) return;
    const shStr = window.prompt(`确认订单 #${orderId} 成交股数（100股整数倍，留空用建议值 ${defShares}）：`, defShares);
    if (shStr === null) return;
    try {
      const res = await apiJson(`/api/paper/orders/${orderId}/fill`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ fill_price: Number(pxStr), shares: shStr.trim() ? Number(shStr) : null }),
      });
      await loadDashboard();
      showMsg(`已录入成交：${res.code} @ ${res.fill_price} × ${res.shares}股（滑点 ${res.slippage_bps ?? '-'} bp）`);
    } catch (e) {
      showMsg(e.message, true);
    }
    return;
  }
  const skipBtn = ev.target.closest('[data-skip-order]');
  if (skipBtn) {
    const orderId = Number(skipBtn.getAttribute('data-skip-order'));
    if (!window.confirm(`确定跳过挂单 #${orderId}？`)) return;
    try {
      await apiJson(`/api/paper/orders/${orderId}/skip`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: '人工跳过' }),
      });
      await loadDashboard();
      showMsg(`已跳过挂单 #${orderId}`);
    } catch (e) {
      showMsg(e.message, true);
    }
  }
});

positionsBodyEl.addEventListener('click', async ev => {
  const closeBtn = ev.target.closest('[data-close-pos]');
  if (!closeBtn) return;
  const posId = Number(closeBtn.getAttribute('data-close-pos'));
  const defPx = closeBtn.getAttribute('data-default-price') || '';
  const pxStr = window.prompt(`手动平仓持仓 #${posId}，请输入真实成交价（元）：`, defPx);
  if (pxStr === null) return;
  try {
    const res = await apiJson(`/api/paper/positions/${posId}/close`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ exit_price: Number(pxStr), exit_reason: 'manual_close' }),
    });
    await loadDashboard();
    showMsg(`已平仓 ${res.code} @ ${res.exit_price}，净盈亏 ${fmtNum(res.net_pnl, 2)} (${fmtPct(res.net_return, true)})`);
  } catch (e) {
    showMsg(e.message, true);
  }
});

// ==================== ETF 5-Tranche Rotation Track ====================

function renderEtfAccountTabs(accounts, selectedId) {
  etfAccountTabsEl.innerHTML = (accounts || []).map(acc => {
    const active = acc.id === selectedId ? ' active' : '';
    return `
      <button type="button" class="acc-tab${active}" data-etf-account-id="${esc(acc.id)}">
        <div class="acc-tab-title">
          <span>${esc(acc.name)}</span>
          <span class="mode-badge etf">5-Tranche</span>
        </div>
        <div class="acc-tab-sub">
          净值 ${fmtNum(acc.equity, 0)} (<span class="${toneClass(acc.total_return)}">${fmtPct(acc.total_return, true)}</span>) · 持仓板块 ${acc.unique_holdings} · 调仓 ${acc.rebalance_count}笔
        </div>
      </button>
    `;
  }).join('');
}

function renderEtfKpis(sel) {
  const k = sel.kpis || {};
  etfAccountDescEl.innerHTML = `
    <strong>${esc(sel.name)}</strong>（${esc(sel.id)}） — ${esc(sel.description || '')}
    <span style="margin-left:10px;color:#64748b;">运行区间: ${esc(sel.start_date || '待初始化')} ~ ${esc(sel.last_processed_date || '-')}（共 ${k.trading_days || 0} 交易日）</span>
  `;

  const cards = [
    ['总权益', fmtNum(k.equity, 0), `现金 ${fmtNum(k.cash, 0)} / 市值 ${fmtNum(k.market_value, 0)}`, ''],
    ['累计收益', fmtPct(k.total_return, true), `26行业等权: ${fmtPct(k.ew_return, true)} · 沪深300: ${fmtPct(k.benchmark_return, true)}`, toneClass(k.total_return)],
    ['超额等权 / 沪深300', fmtPct(k.excess_vs_ew, true), `vs 沪深300: ${fmtPct(k.excess_vs_csi300, true)} · Sharpe: ${fmtNum(k.sharpe_ratio, 2)}`, toneClass(k.excess_vs_ew)],
    ['最大回撤 / 权益仓位', fmtPct(k.max_drawdown), `当前仓位: ${fmtPct(k.exposure)} (${k.unique_holdings_count || 0} 个板块)`, 'neg-num'],
    ['累计调仓 / 费用', `${k.rebalance_count || 0} 笔`, `累计佣金: ¥${fmtNum(k.total_fees, 1)}（免印花税）`, ''],
    ['次日开盘活跃子仓', k.pending_tranche_id != null ? `Tranche #${k.pending_tranche_id}` : '待生成', `待执行买卖动作: ${k.pending_actions_count || 0} 条`, ''],
  ];
  etfKpiGridEl.innerHTML = cards.map(([label, val, sub, cls]) => `
    <div class="kpi">
      <div class="kpi-label">${label}</div>
      <div class="kpi-value ${cls}">${val}</div>
      <div class="kpi-sub">${sub}</div>
    </div>
  `).join('');
}

function renderEtfNavChart(navList) {
  if (!navList || navList.length === 0) {
    etfNavLegendEl.textContent = '暂无每日净值记录';
    etfNavChartEl.innerHTML = '<div style="color:#94a3b8;font-size:13px;padding:18px;text-align:center;">尚无净值记录，请点击右上角「推进至最新日线」初始化 5 份子仓。</div>';
    return;
  }
  const latest = navList[navList.length - 1];
  etfNavLegendEl.textContent = `${navList[0].date} ~ ${latest.date}（${navList.length} 日） | 蓝实线: ETF轮动 (${fmtNum(latest.nav, 4)}) · 橙虚线: 26行业等权 (${latest.ew_nav ? fmtNum(latest.ew_nav, 4) : '-'}) · 灰虚线: 沪深300 (${latest.benchmark_nav ? fmtNum(latest.benchmark_nav, 4) : '-'})`;

  const W = 960, H = 200, padL = 52, padR = 16, padT = 16, padB = 26;
  const navVals = navList.map(p => Number(p.nav || 1.0));
  const ewVals = navList.map(p => (p.ew_nav != null ? Number(p.ew_nav) : null));
  const benchVals = navList.map(p => (p.benchmark_nav != null ? Number(p.benchmark_nav) : null));
  const allVals = [...navVals, ...ewVals.filter(v => v !== null), ...benchVals.filter(v => v !== null), 1.0];
  let minY = Math.min(...allVals), maxY = Math.max(...allVals);
  if (maxY - minY < 0.01) { minY -= 0.01; maxY += 0.01; }
  const margin = (maxY - minY) * 0.1;
  minY -= margin; maxY += margin;

  const xAt = i => padL + (navList.length === 1 ? (W - padL - padR) / 2 : (i / (navList.length - 1)) * (W - padL - padR));
  const yAt = v => padT + ((maxY - v) / (maxY - minY)) * (H - padT - padB);

  const navPts = navVals.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
  const ewPts = ewVals.map((v, i) => v == null ? null : `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).filter(Boolean).join(' ');
  const benchPts = benchVals.map((v, i) => v == null ? null : `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).filter(Boolean).join(' ');
  const baseY = yAt(1.0).toFixed(1);

  etfNavChartEl.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:200px;display:block;">
      <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="#cbd5e1" stroke-dasharray="4 4" />
      <text x="6" y="${yAt(maxY) + 4}" font-size="11" fill="#64748b">${maxY.toFixed(3)}</text>
      <text x="6" y="${Number(baseY) + 4}" font-size="11" fill="#64748b">1.000</text>
      <text x="6" y="${yAt(minY) + 4}" font-size="11" fill="#64748b">${minY.toFixed(3)}</text>
      ${benchPts ? `<polyline fill="none" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5 3" points="${benchPts}" />` : ''}
      ${ewPts ? `<polyline fill="none" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="4 3" points="${ewPts}" />` : ''}
      ${navList.length > 1
        ? `<polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="${navPts}" />`
        : `<circle cx="${xAt(0)}" cy="${yAt(navVals[0])}" r="4.5" fill="#2563eb" />`}
      <text x="${padL}" y="${H - 6}" font-size="11" fill="#64748b">${esc(navList[0].date)}</text>
      <text x="${W - padR - 66}" y="${H - 6}" font-size="11" fill="#64748b">${esc(latest.date)}</text>
    </svg>
  `;
}

function renderEtfPendingPlan(plan) {
  if (!plan) {
    etfPlanMetaEl.textContent = '尚未生成';
    etfPlanBodyEl.innerHTML = '<tr><td colspan="8" class="empty-row">请点击「推进至最新日线」生成次日开盘调仓计划。</td></tr>';
    return;
  }
  const actions = plan.actions || [];
  etfPlanMetaEl.textContent = `信号日 ${plan.signal_date} 收盘 → 次日开盘执行 Tranche #${plan.tranche_id}（子仓权益 ¥${fmtNum(plan.tranche_equity, 0)}）`;
  if (!actions.length) {
    etfPlanBodyEl.innerHTML = '<tr><td colspan="8" class="empty-row">当前无满足 MA20 绝对趋势过滤的标的，该子仓次日开盘保持 100% 现金防御。</td></tr>';
    return;
  }
  etfPlanBodyEl.innerHTML = actions.map(a => {
    const sidePill = a.side === 'buy'
      ? '<span class="pill ok">买入/增配</span>'
      : (a.side === 'sell' ? '<span class="pill bad">卖出/减配</span>' : '<span class="pill muted">续持</span>');
    return `
      <tr>
        <td>${sidePill}</td>
        <td><a class="chart-link stock-name" href="${esc(a.chart_url || '#')}" target="_blank"><span>${esc(a.name)}</span><span class="stock-code">${esc(a.code)}</span></a></td>
        <td>${a.etf_code ? `<span class="etf-tag">${esc(a.etf_code)} ${esc(a.etf_name)}</span>` : '-'}</td>
        <td>${fmtNum(a.close_price, 2)}</td>
        <td>${fmtPct(a.current_weight)} → <strong>${fmtPct(a.target_weight)}</strong></td>
        <td class="${toneClass(a.delta_weight)}" style="font-weight:700;">${fmtPct(a.delta_weight, true)} (¥${fmtNum(a.est_notional, 0)})</td>
        <td>${a.score != null ? Number(a.score).toFixed(3) : '-'}</td>
        <td>${a.vol20 != null ? fmtPct(a.vol20) : '-'}</td>
      </tr>
    `;
  }).join('');
}

function renderEtfHoldings(holdings, kpis) {
  etfHoldingsMetaEl.textContent = `共持有 ${holdings.length} 个行业板块 | 权益仓位 ${fmtPct(kpis.exposure)} · 现金 ${fmtPct(1 - (kpis.exposure || 0))}`;
  if (!holdings.length) {
    etfHoldingsBodyEl.innerHTML = '<tr><td colspan="6" class="empty-row">当前空仓（全部持有现金）。</td></tr>';
    return;
  }
  etfHoldingsBodyEl.innerHTML = holdings.map(h => {
    const trBadges = (h.tranches || []).map(t => `<span class="pill muted" style="margin-right:3px;">#${t}</span>`).join('');
    return `
      <tr>
        <td><a class="chart-link stock-name" href="${esc(h.chart_url)}" target="_blank"><span>${esc(h.name)}</span><span class="stock-code">${esc(h.code)}</span></a></td>
        <td>${h.etf_code ? `<span class="etf-tag">${esc(h.etf_code)} ${esc(h.etf_name)}</span>` : '-'}</td>
        <td style="font-weight:700;">${fmtPct(h.weight)}</td>
        <td>¥${fmtNum(h.market_value, 0)}</td>
        <td>${fmtNum(h.last_price, 2)}</td>
        <td>${trBadges}</td>
      </tr>
    `;
  }).join('');
}

function renderEtfTranches(tranches, pendingTid) {
  etfTranchesMetaEl.textContent = pendingTid != null ? `蓝框标识 Tranche #${pendingTid} 为次日开盘即将轮动调仓的子仓` : '';
  if (!tranches || !tranches.length) {
    etfTranchesGridEl.innerHTML = '<div style="color:#94a3b8;font-size:12px;">暂无子仓信息</div>';
    return;
  }
  etfTranchesGridEl.innerHTML = tranches.map(t => {
    const isNext = pendingTid != null && Number(t.tranche_id) === Number(pendingTid);
    const itemsHtml = (t.holdings || []).length
      ? t.holdings.map(h => `
          <div class="tranche-item">
            <span>${esc(h.name)} <span style="color:#64748b;">${esc(h.etf_code)}</span></span>
            <strong>${fmtPct(h.weight)}</strong>
          </div>`).join('')
      : '<div class="tranche-item" style="color:#94a3b8;"><span>100% 现金防御</span><strong>0%</strong></div>';
    return `
      <div class="tranche-card${isNext ? ' next-active' : ''}">
        <div class="tranche-head">
          <span>Tranche #${t.tranche_id}${isNext ? '（次日调仓）' : ''}</span>
          <span>¥${fmtNum(t.equity, 0)}</span>
        </div>
        <div style="color:#64748b;margin-bottom:6px;font-size:11px;">
          仓位 ${fmtPct(t.exposure)} · 上次调仓 ${esc(t.last_rebalance_date || '待建仓')}
        </div>
        ${itemsHtml}
      </div>
    `;
  }).join('');
}

function renderEtfRanking(rows, rankingDate) {
  etfRankingMetaEl.textContent = rankingDate ? `截至 ${rankingDate} 收盘（共 ${rows.length} 个正交行业；Top3 建仓区 / Top4-5 保留缓冲区）` : '';
  if (!rows || !rows.length) {
    etfRankingBodyEl.innerHTML = '<tr><td colspan="10" class="empty-row">暂无行业动量截面数据。</td></tr>';
    return;
  }
  etfRankingBodyEl.innerHTML = rows.map(r => {
    const maBadge = r.above_ma20 ? '<span class="pill ok">站上MA20</span>' : '<span class="pill muted">弱于MA20</span>';
    const chanBadge = r.chan_vetoed ? '<span class="pill bad">缠论卖点否决</span>' : '<span class="pill muted">通过</span>';
    let zoneBadge = '<span class="pill muted">观察</span>';
    if (r.zone === 'top3_buy') zoneBadge = '<span class="pill ok">Top3 目标区</span>';
    else if (r.zone === 'top5_hold') zoneBadge = '<span class="pill warn">Top5 保留区</span>';
    else if (r.zone === 'chan_veto') zoneBadge = '<span class="pill bad">缠论否决</span>';
    else if (r.zone === 'cash_filter') zoneBadge = '<span class="pill muted">趋势过滤</span>';
    return `
      <tr>
        <td style="font-weight:700;">#${r.rank}</td>
        <td><a class="chart-link stock-name" href="${esc(r.chart_url)}" target="_blank"><span>${esc(r.name)}</span><span class="stock-code">${esc(r.code)}</span></a></td>
        <td>${r.etf_code ? `<span class="etf-tag">${esc(r.etf_code)} ${esc(r.etf_name)}</span>` : '-'}</td>
        <td class="${toneClass(r.multi_mom)}" style="font-weight:700;">${r.multi_mom != null ? Number(r.multi_mom).toFixed(3) : '-'}</td>
        <td class="${toneClass(r.sharpe_mom20)}">${r.sharpe_mom20 != null ? Number(r.sharpe_mom20).toFixed(3) : '-'}</td>
        <td>${r.vol20_ann != null ? fmtPct(r.vol20_ann) : '-'}</td>
        <td>${maBadge}</td>
        <td>${chanBadge}</td>
        <td>${r.current_weight > 0 ? `<strong>${fmtPct(r.current_weight)}</strong>` : '-'}</td>
        <td>${zoneBadge}</td>
      </tr>
    `;
  }).join('');
}

function renderEtfRebalances(rows) {
  etfRebMetaEl.textContent = `最近 ${rows.length} 笔调仓记录`;
  if (!rows || !rows.length) {
    etfRebBodyEl.innerHTML = '<tr><td colspan="11" class="empty-row">暂无调仓记录。</td></tr>';
    return;
  }
  etfRebBodyEl.innerHTML = rows.map(r => {
    const sideBadge = r.side === 'buy'
      ? '<span class="pill ok">买入</span>'
      : '<span class="pill bad">卖出</span>';
    return `
      <tr>
        <td>${esc(r.exec_date)}</td>
        <td>${esc(r.signal_date)}</td>
        <td><span class="pill muted">#${r.tranche_id}</span></td>
        <td>${sideBadge}</td>
        <td><a class="chart-link" href="${esc(r.chart_url)}" target="_blank">${esc(r.name)} (${esc(r.code)})</a></td>
        <td>${r.etf_code ? `<span class="etf-tag">${esc(r.etf_code)} ${esc(r.etf_name)}</span>` : '-'}</td>
        <td>${fmtNum(r.exec_price, 2)}</td>
        <td>¥${fmtNum(r.notional, 0)}</td>
        <td>¥${fmtNum(r.fee, 1)}</td>
        <td>${fmtPct(r.target_weight)}</td>
        <td class="reason-cell">${esc(r.reason || '-')}</td>
      </tr>
    `;
  }).join('');
}

async function loadEtfDashboard() {
  showMsg('');
  const qs = currentEtfAccountId ? `?account_id=${encodeURIComponent(currentEtfAccountId)}` : '';
  const data = await apiJson(`/api/etf-paper/dashboard${qs}`);
  if (!data.available) {
    showMsg(data.message || 'ETF 模拟盘暂不可用');
    return;
  }
  currentEtfAccountId = data.selected_account.id;
  renderEtfAccountTabs(data.accounts, currentEtfAccountId);
  renderEtfKpis(data.selected_account);
  renderEtfNavChart(data.daily_nav || []);
  renderEtfPendingPlan(data.pending_plan);
  renderEtfHoldings(data.aggregated_holdings || [], data.selected_account.kpis || {});
  renderEtfTranches(data.tranches || [], data.pending_plan ? data.pending_plan.tranche_id : null);
  renderEtfRanking(data.sector_ranking_26 || [], data.ranking_date || '');
  renderEtfRebalances(data.recent_rebalances || []);
}

// ==================== Cross-Asset All-Weather Track ====================

function renderAwAccountTabs(accounts, selectedId) {
  awAccountTabsEl.innerHTML = (accounts || []).map(acc => {
    const active = acc.id === selectedId ? ' active' : '';
    const isChan = String(acc.id || '').includes('_chan_');
    const badge = isChan
      ? '<span class="mode-badge etf">缠论终极</span>'
      : '<span class="mode-badge aw">全天候</span>';
    return `
      <button type="button" class="acc-tab${active}" data-aw-account-id="${esc(acc.id)}">
        <div class="acc-tab-title">
          <span>${esc(acc.name)}</span>
          ${badge}
        </div>
        <div class="acc-tab-sub">
          净值 ${fmtNum(acc.equity, 0)} (<span class="${toneClass(acc.total_return)}">${fmtPct(acc.total_return, true)}</span>) · 再平衡 ${acc.rebalance_count}笔 · 截至 ${esc(acc.last_processed_date || '-')}
        </div>
      </button>
    `;
  }).join('');
}

function renderAwKpis(sel) {
  const k = sel.kpis || {};
  awAccountDescEl.innerHTML = `
    <strong>${esc(sel.name)}</strong>（${esc(sel.id)}） — ${esc(sel.description || '')}
    <span style="margin-left:10px;color:#64748b;">运行区间: ${esc(sel.start_date || '待初始化')} ~ ${esc(sel.last_processed_date || '-')}（共 ${k.trading_days || 0} 交易日）</span>
  `;

  const rebSub = k.will_execute_next_open
    ? '次日开盘将触发再平衡'
    : `距下次定期再平衡 ${k.days_until_rebalance ?? '-'} 日 · 当前偏离 ${fmtPct(k.l1_drift)}`;
  const cards = [
    ['总权益', fmtNum(k.equity, 0), `初始资金 ${fmtNum(k.initial_capital, 0)}`, ''],
    ['累计收益', fmtPct(k.total_return, true), `纯A股轮动: ${fmtPct(k.a_sector_return, true)} · 沪深300: ${fmtPct(k.csi300_return, true)}`, toneClass(k.total_return)],
    ['夏普 / 超额夏普', fmtNum(k.sharpe_ratio, 2), `扣银华日利超额夏普: ${fmtNum(k.excess_sharpe_ratio, 2)}`, ''],
    ['最大回撤', fmtPct(k.max_drawdown), `相对沪深300超额: ${fmtPct(k.excess_vs_csi300, true)}`, 'neg-num'],
    ['累计再平衡 / 费用', `${k.rebalance_count || 0} 笔`, `累计费用: ¥${fmtNum(k.total_fees, 1)}（免印花税）`, ''],
    ['再平衡状态', k.will_execute_next_open ? '次日执行' : `${k.days_until_rebalance ?? '-'} 交易日后`, rebSub, ''],
  ];
  awKpiGridEl.innerHTML = cards.map(([label, val, sub, cls]) => `
    <div class="kpi">
      <div class="kpi-label">${label}</div>
      <div class="kpi-value ${cls}">${val}</div>
      <div class="kpi-sub">${sub}</div>
    </div>
  `).join('');
}

function renderAwNavChart(navList) {
  if (!navList || navList.length === 0) {
    awNavLegendEl.textContent = '暂无每日净值记录';
    awNavChartEl.innerHTML = '<div style="color:#94a3b8;font-size:13px;padding:18px;text-align:center;">尚无净值记录，请点击右上角「一键推进全天候 & 行业轮动」初始化。</div>';
    return;
  }
  const latest = navList[navList.length - 1];
  awNavLegendEl.textContent = `${navList[0].date} ~ ${latest.date}（${navList.length} 日） | 蓝实线: 跨资产全天候 (${fmtNum(latest.nav, 4)}) · 橙虚线: 纯A股行业轮动 (${latest.a_sector_nav ? fmtNum(latest.a_sector_nav, 4) : '-'}) · 灰虚线: 沪深300 (${latest.csi300_nav ? fmtNum(latest.csi300_nav, 4) : '-'})`;

  const W = 960, H = 200, padL = 52, padR = 16, padT = 16, padB = 26;
  const navVals = navList.map(p => Number(p.nav || 1.0));
  const aVals = navList.map(p => (p.a_sector_nav != null ? Number(p.a_sector_nav) : null));
  const csiVals = navList.map(p => (p.csi300_nav != null ? Number(p.csi300_nav) : null));
  const allVals = [...navVals, ...aVals.filter(v => v !== null), ...csiVals.filter(v => v !== null), 1.0];
  let minY = Math.min(...allVals), maxY = Math.max(...allVals);
  if (maxY - minY < 0.01) { minY -= 0.01; maxY += 0.01; }
  const margin = (maxY - minY) * 0.1;
  minY -= margin; maxY += margin;

  const xAt = i => padL + (navList.length === 1 ? (W - padL - padR) / 2 : (i / (navList.length - 1)) * (W - padL - padR));
  const yAt = v => padT + ((maxY - v) / (maxY - minY)) * (H - padT - padB);

  const navPts = navVals.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
  const aPts = aVals.map((v, i) => v == null ? null : `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).filter(Boolean).join(' ');
  const csiPts = csiVals.map((v, i) => v == null ? null : `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).filter(Boolean).join(' ');
  const baseY = yAt(1.0).toFixed(1);

  awNavChartEl.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:200px;display:block;">
      <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="#cbd5e1" stroke-dasharray="4 4" />
      <text x="6" y="${yAt(maxY) + 4}" font-size="11" fill="#64748b">${maxY.toFixed(3)}</text>
      <text x="6" y="${Number(baseY) + 4}" font-size="11" fill="#64748b">1.000</text>
      <text x="6" y="${yAt(minY) + 4}" font-size="11" fill="#64748b">${minY.toFixed(3)}</text>
      ${csiPts ? `<polyline fill="none" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5 3" points="${csiPts}" />` : ''}
      ${aPts ? `<polyline fill="none" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="4 3" points="${aPts}" />` : ''}
      ${navList.length > 1
        ? `<polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="${navPts}" />`
        : `<circle cx="${xAt(0)}" cy="${yAt(navVals[0])}" r="4.5" fill="#2563eb" />`}
      <text x="${padL}" y="${H - 6}" font-size="11" fill="#64748b">${esc(navList[0].date)}</text>
      <text x="${W - padR - 66}" y="${H - 6}" font-size="11" fill="#64748b">${esc(latest.date)}</text>
    </svg>
  `;
}

function renderAwLookthrough(rows, equity) {
  awLtMetaEl.textContent = `共 ${rows.length} 只实盘场内 ETF（自动穿透 A 股 5-Tranche / 自适应双擎成分），合计权益 ¥${fmtNum(equity, 0)}`;
  if (!rows || !rows.length) {
    awLtBodyEl.innerHTML = '<tr><td colspan="5" class="empty-row">请先推进模拟盘以生成穿透清单。</td></tr>';
    return;
  }
  awLtBodyEl.innerHTML = rows.map(r => {
    const cat = String(r.category || '');
    const isLeft = cat.includes('左侧') || cat.includes('B2共振') || cat.includes('纯缠论');
    const isRight = r.sleeve === 'A_Sector_5T' || ((r.sleeve === 'A_Dual_5T' || r.sleeve === 'A_Adapt_5T' || r.sleeve === 'A_Hybrid_v3') && !isLeft && !cat.includes('空仓') && !cat.includes('停泊'));
    const pillCls = isLeft ? 'warn' : (isRight ? 'ok' : 'muted');
    const catPill = `<span class="pill ${pillCls}">${esc(r.category)}</span>`;
    return `
      <tr>
        <td>${catPill}</td>
        <td><a class="chart-link" href="${esc(r.chart_url)}" target="_blank"><span class="etf-tag">${esc(r.etf_code)} ${esc(r.etf_name)}</span></a></td>
        <td style="color:#475569;">${esc(r.underlying_name)}</td>
        <td style="font-weight:700;">${fmtPct(r.weight)}</td>
        <td>¥${fmtNum(r.notional, 0)}</td>
      </tr>
    `;
  }).join('');
}

function renderAwBreadth(cb, plan) {
  if (!awBreadthPanelEl) return;
  if (!cb) {
    awBreadthPanelEl.style.display = 'none';
    return;
  }
  awBreadthPanelEl.style.display = 'block';
  const shieldState = (cb.top_breadth_triggered || cb.zs_below_triggered)
    ? '⚡ 已触发宽度切债护盾'
    : '✅ 宽度正常（未触发切债护盾）';
  awBreadthMetaEl.textContent = `截至 ${cb.date || '-'} 收盘 | 统计行业数 ${cb.n_sectors || 26} | ${shieldState}`;
  const cards = [
    ['周底背离宽度 → 动态左翼', fmtPct(cb.pct_wk_bot_div), `自适应左翼目标权重: ${fmtPct(cb.adaptive_left_weight)}（1.5×上限40%）`, ''],
    ['周顶背离宽度 (阈值20%)', fmtPct(cb.pct_wk_top_div), cb.top_breadth_triggered ? '⚡ >=20% 触发A股减权40%切债' : '低于20%过热阈值', cb.top_breadth_triggered ? 'neg-num' : ''],
    ['破周中枢下沿宽度 (阈值50%)', fmtPct(cb.pct_wk_below_zd), cb.zs_below_triggered ? '⚡ >=50% 触发系统熊市减权35%切债' : '低于50%破位阈值', cb.zs_below_triggered ? 'neg-num' : ''],
    ['周中枢净宽度 (ZG - ZD)', fmtPct(cb.net_wk_zs_breadth, true), `站上ZG ${fmtPct(cb.pct_wk_above_zg)} · 跌破ZD ${fmtPct(cb.pct_wk_below_zd)}`, toneClass(cb.net_wk_zs_breadth)],
  ];
  awBreadthGridEl.innerHTML = cards.map(([label, val, sub, cls]) => `
    <div class="kpi">
      <div class="kpi-label">${label}</div>
      <div class="kpi-value ${cls}">${val}</div>
      <div class="kpi-sub">${sub}</div>
    </div>
  `).join('');

  if (awLeftSectorsEl) {
    const leftList = (plan && plan.dual_left_holdings) ? plan.dual_left_holdings : [];
    const ce = (plan && plan.chan_event) ? plan.chan_event : null;
    const tw = (plan && plan.target_weights) ? plan.target_weights : {};
    const aW = Number(tw.A_Hybrid_v3 ?? tw.A_Adapt_5T ?? tw.A_Dual_5T ?? tw.A_PureChan_S6 ?? tw.A_PureChan_B2R ?? 0);
    const note = aW <= 1e-4 ? '（当前 A 股弱于 MA60 暂为 0% 观望，站上 MA60 后自动按左翼权重介入）' : '';
    const parts = [];
    if (plan && plan.dual_left_holdings !== undefined) {
      const header = `<span style="font-weight:700;color:#475569;">当前周底背离候选行业${note}：</span>`;
      if (!leftList.length) {
        parts.push(`${header}<span style="color:#64748b;">暂无满足周线底背离 >= 0.35 的行业（左翼预算停泊 511880.SH 银华日利）</span>`);
      } else {
        const items = leftList.map(h => {
          const divTxt = Number(h.wk_bot_div_deg || 0).toFixed(3);
          const wTxt = fmtPct(h.weight);
          return `<a class="chart-link" href="${esc(h.chart_url || '#')}" target="_blank" style="text-decoration:none;">
            <span class="pill warn" style="font-weight:600;">${esc(h.etf_code)} ${esc(h.etf_name)} · ${esc(h.name)} (${esc(h.code)}) | 左翼 ${wTxt} · 周底背离 ${divTxt}</span>
          </a>`;
        }).join('');
        parts.push(header + items);
      }
    }
    if (ce) {
      const cePos = ce.positions || [];
      const ceNew = ce.new_entries || [];
      const ceHead = `<div style="width:100%;margin-top:6px;display:flex;flex-wrap:wrap;gap:6px;align-items:center;"><span style="font-weight:700;color:#475569;">周×日事件持仓 & 精确结构止损位（${esc(ce.latest_date || '-')}）：</span>`;
      const posHtml = cePos.length
        ? cePos.map(p => {
            const act = p.next_action && p.next_action !== 'HOLD' ? ` · ⚡${esc(p.next_action)}` : '';
            return `<a class="chart-link" href="${esc(p.chart_url || '#')}" target="_blank" style="text-decoration:none;">
              <span class="pill ok" style="font-weight:600;">[${esc(p.entry_tag)}] ${esc(p.etf_code)} ${esc(p.etf_name)} (${fmtPct(p.weight)}) | 现价 ${p.close} · 止损 ${p.stop_price} · 持${p.hold_days}日${act}</span>
            </a>`;
          }).join('')
        : '<span style="color:#64748b;">当前事件槽位空仓（闲置资金自动停泊 511260.SH 10年国债）</span>';
      const newHtml = ceNew.length
        ? ceNew.map(p => `<a class="chart-link" href="${esc(p.chart_url || '#')}" target="_blank" style="text-decoration:none;">
            <span class="pill warn" style="font-weight:600;">🆕次日开盘买[${esc(p.entry_tag)}] ${esc(p.etf_code)} ${esc(p.etf_name)} (${fmtPct(p.target_weight)}) · 止损 ${p.stop_price}</span>
          </a>`).join('')
        : '';
      parts.push(`${ceHead}${posHtml}${newHtml}</div>`);
    }
    awLeftSectorsEl.innerHTML = parts.join('');
  }
}

function renderAwPlan(plan) {
  if (!plan) {
    awPlanMetaEl.textContent = '尚未生成';
    awPlanBodyEl.innerHTML = '<tr><td colspan="7" class="empty-row">请点击「一键推进全天候 & 行业轮动」生成风险平价目标权重。</td></tr>';
    return;
  }
  const execText = plan.will_execute_next_open
    ? '⚡ 次日开盘执行再平衡'
    : `距下次定期再平衡 ${plan.days_until_rebalance} 交易日`;
  awPlanMetaEl.textContent = `截至 ${plan.signal_date} 收盘 | L1 总偏离 ${fmtPct(plan.l1_drift)} | ${execText}`;
  const actions = plan.actions || [];
  awPlanBodyEl.innerHTML = actions.map(a => {
    const sidePill = a.side === 'buy'
      ? '<span class="pill ok">增配</span>'
      : (a.side === 'sell' ? '<span class="pill bad">减配</span>' : '<span class="pill muted">平衡</span>');
    const maPill = a.above_ma60 ? '<span class="pill ok">站上MA60</span>' : '<span class="pill warn">弱于MA60</span>';
    let divPill = '';
    if (a.wk_top_triggered) {
      divPill = ` <span class="pill bad">⚡周顶背离切债 ${Number(a.wk_top_div_deg || 0).toFixed(2)}</span>`;
    } else if (a.wk_top_div_deg != null && Number(a.wk_top_div_deg) > 0) {
      divPill = ` <span class="pill muted">周顶背离 ${Number(a.wk_top_div_deg).toFixed(2)}</span>`;
    }
    return `
      <tr>
        <td style="font-weight:700;">${esc(a.sleeve)}</td>
        <td><a class="chart-link" href="${esc(a.chart_url || '#')}" target="_blank"><span class="etf-tag">${esc(a.etf_code)} ${esc(a.etf_name)}</span></a></td>
        <td>${sidePill}</td>
        <td>${fmtPct(a.current_weight)} → <strong>${fmtPct(a.target_weight)}</strong></td>
        <td class="${toneClass(a.delta_weight)}" style="font-weight:700;">${fmtPct(a.delta_weight, true)} (¥${fmtNum(a.est_notional, 0)})</td>
        <td>${a.vol60_ann != null ? fmtPct(a.vol60_ann) : '-'}</td>
        <td>${maPill}${divPill}</td>
      </tr>
    `;
  }).join('');
}

function renderAwRebalances(rows) {
  awRebMetaEl.textContent = `最近 ${rows.length} 笔再平衡记录`;
  if (!rows || !rows.length) {
    awRebBodyEl.innerHTML = '<tr><td colspan="9" class="empty-row">暂无再平衡记录。</td></tr>';
    return;
  }
  awRebBodyEl.innerHTML = rows.map(r => {
    const sidePill = r.side === 'buy' ? '<span class="pill ok">买入</span>' : '<span class="pill bad">卖出</span>';
    return `
      <tr>
        <td>${esc(r.exec_date)}</td>
        <td>${esc(r.signal_date)}</td>
        <td>${sidePill}</td>
        <td>${esc(r.sleeve)}</td>
        <td><a class="chart-link" href="${esc(r.chart_url || '#')}" target="_blank"><span class="etf-tag">${esc(r.etf_code)} ${esc(r.etf_name)}</span></a></td>
        <td>${fmtPct(r.prev_weight)} → <strong>${fmtPct(r.target_weight)}</strong> (${fmtPct(r.delta_weight, true)})</td>
        <td>¥${fmtNum(r.notional, 0)}</td>
        <td>¥${fmtNum(r.fee, 1)}</td>
        <td class="reason-cell">${esc(r.reason || '-')}</td>
      </tr>
    `;
  }).join('');
}

async function loadAwDashboard() {
  showMsg('');
  const qs = currentAwAccountId ? `?account_id=${encodeURIComponent(currentAwAccountId)}` : '';
  const data = await apiJson(`/api/allweather-paper/dashboard${qs}`);
  if (!data.available) {
    showMsg(data.message || '全天候模拟盘暂不可用');
    return;
  }
  currentAwAccountId = data.selected_account.id;
  renderAwAccountTabs(data.accounts, currentAwAccountId);
  renderAwKpis(data.selected_account);
  renderAwNavChart(data.daily_nav || []);
  renderAwLookthrough(data.lookthrough_etfs || [], (data.selected_account.kpis || {}).equity || 0);
  renderAwBreadth(data.chan_breadth || null, data.pending_plan || null);
  renderAwPlan(data.pending_plan);
  renderAwRebalances(data.recent_rebalances || []);
}

function switchTrack(track) {
  currentTrack = (track === 'stock' || track === 'etf') ? track : 'aw';
  trackSwitcherEl.querySelectorAll('.track-btn').forEach(b => {
    b.classList.toggle('active', b.getAttribute('data-track') === currentTrack);
  });
  viewAwEl.style.display = currentTrack === 'aw' ? 'block' : 'none';
  viewEtfEl.style.display = currentTrack === 'etf' ? 'block' : 'none';
  viewStockEl.style.display = currentTrack === 'stock' ? 'block' : 'none';
  const url = new URL(window.location.href);
  url.searchParams.set('tab', currentTrack);
  window.history.replaceState({}, '', url);
  if (currentTrack === 'aw') {
    loadAwDashboard().catch(e => showMsg(e.message, true));
  } else if (currentTrack === 'etf') {
    loadEtfDashboard().catch(e => showMsg(e.message, true));
  } else {
    loadDashboard().catch(e => showMsg(e.message, true));
  }
}

trackSwitcherEl.addEventListener('click', ev => {
  const btn = ev.target.closest('[data-track]');
  if (!btn) return;
  switchTrack(btn.getAttribute('data-track'));
});

awAccountTabsEl.addEventListener('click', ev => {
  const btn = ev.target.closest('[data-aw-account-id]');
  if (!btn) return;
  currentAwAccountId = btn.getAttribute('data-aw-account-id');
  const url = new URL(window.location.href);
  url.searchParams.set('aw_account_id', currentAwAccountId);
  window.history.replaceState({}, '', url);
  loadAwDashboard().catch(e => showMsg(e.message, true));
});

btnAwRefreshEl.addEventListener('click', () => {
  loadAwDashboard().catch(e => showMsg(e.message, true));
});

btnAwStepEl.addEventListener('click', async () => {
  btnAwStepEl.disabled = true;
  try {
    const res = await apiJson('/api/allweather-paper/step', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ account_id: null }),
    });
    const summary = (res.results || []).map(r => `${r.account_id}: 推进${r.days_processed}日/再平衡${r.rebalances_executed}笔`).join('；');
    await loadAwDashboard();
    showMsg(`全天候模拟盘推进完成：${summary}`);
  } catch (e) {
    showMsg(e.message, true);
  } finally {
    btnAwStepEl.disabled = false;
  }
});

etfAccountTabsEl.addEventListener('click', ev => {
  const btn = ev.target.closest('[data-etf-account-id]');
  if (!btn) return;
  currentEtfAccountId = btn.getAttribute('data-etf-account-id');
  const url = new URL(window.location.href);
  url.searchParams.set('etf_account_id', currentEtfAccountId);
  window.history.replaceState({}, '', url);
  loadEtfDashboard().catch(e => showMsg(e.message, true));
});

btnEtfRefreshEl.addEventListener('click', () => {
  loadEtfDashboard().catch(e => showMsg(e.message, true));
});

btnEtfStepEl.addEventListener('click', async () => {
  btnEtfStepEl.disabled = true;
  try {
    const res = await apiJson('/api/etf-paper/step', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ account_id: null }),
    });
    const summary = (res.results || []).map(r => `${r.account_id}: 推进${r.days_processed}日/调仓${r.rebalances_executed}笔`).join('；');
    await loadEtfDashboard();
    showMsg(`ETF 模拟盘推进完成：${summary}`);
  } catch (e) {
    showMsg(e.message, true);
  } finally {
    btnEtfStepEl.disabled = false;
  }
});

switchTrack(currentTrack);
