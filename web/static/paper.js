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

let currentAccountId = new URLSearchParams(window.location.search).get('account_id') || '';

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

loadDashboard().catch(e => showMsg(e.message, true));
