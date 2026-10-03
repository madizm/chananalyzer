/* 行业轮动回放页：价格宽度 / 量能宽度 / 成交占比
 * 数据:
 *   GET /api/breadth/rotation?source=etf|industry&metric=price|volume
 *   GET /api/breadth/amount-share?source=etf|industry   （成交占比，现算）
 * 视图: 折线图(TopN + 悬停聚焦) / 热力图(行业×日期)
 * 指标: 价格宽度（站上均线占比）/ 量能宽度（放量占比）/ 成交占比（画超配倍数）
 * 排行表「量价状态」: 价格短线 × 量能短线方向组合（共振/顶背离/底部放量/放量回落/量缩）
 * 交互: 指标切换 / 线型切换 / 窗口切换 / 日期滑块 / 自动回放 / 悬停高亮 / 点击锁定
 */
(function () {
  "use strict";

  var PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6",
    "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9a6324", "#ff7f7f", "#aaffc3", "#808000",
    "#ffd8b1", "#7a9af9", "#a9a9a9", "#e6beff", "#7cb9e8", "#ff7f50", "#20b2aa", "#da70d6",
    "#32cd32", "#ba55d3", "#cd5c5c", "#00fa9a", "#eedd82", "#6a5acd", "#ff69b4", "#8fbc8f",
    "#b8860b", "#5f9ea0", "#d2691e", "#6495ed", "#dc143c", "#00ced1", "#bdb76b", "#7fff00",
  ];
  var REF_LINES_BREADTH = [
    { y: 75, label: "过热", color: "#ef4444" },
    { y: 50, label: "中枢", color: "#b89b00" },
    { y: 25, label: "冰点", color: "#22c55e" },
    { y: 10, label: "极冰", color: "#6b8e23" },
  ];
  var REF_LINES_SHARE = [
    { y: 1.5, label: "超配", color: "#ef4444" },
    { y: 1.0, label: "中性", color: "#b89b00" },
    { y: 0.67, label: "低配", color: "#22c55e" },
  ];
  var LINE_NAME = {
    price: { short: "短线均占(N=5)", mid: "中线均占(N=13)", long: "长线均占(N=55)" },
    volume: { short: "短线量宽(N=5)", mid: "中线量宽(N=13)", long: "长线量宽(N=55)" },
  };
  var METRIC_TITLE = { price: "价格宽度", volume: "量能宽度", share: "成交占比" };
  var PAIR_LABEL = { "short-mid": "短中", "short-long": "短长", "mid-long": "中长" };
  var VP_LABEL = {
    resonance: { t: "量价共振", c: "vp-resonance" },
    topdiv: { t: "顶背离", c: "vp-topdiv" },
    bottomvol: { t: "底部放量", c: "vp-bottomvol" },
    volfall: { t: "放量回落", c: "vp-volfall" },
    shrink: { t: "量缩价弱", c: "vp-shrink" },
  };
  var LABEL_GAP = 20;
  var CROSS_LOOKBACK = 5;  // 表格「交叉」列的回看窗口（交易日）
  var SLOPE_WINDOW = 5;    // 斜率/排名变化窗口（交易日）
  var ROCKET_RANK_CHG = 5; // 排名上升 >= N 名时标签加 🚀（穿越多个行业 = 领头行业）

  var state = {
    source: "etf",
    metric: "price",     // price | volume | share
    line: "short",
    window: 60,
    topN: 15,
    view: "lines",
    sortBy: "value",
    idx: 0,
    playing: false,
    timer: null,
    dm: { price: null, volume: null, share: null },  // 各指标数据集
    loadSeq: 0,          // 加载序号，丢弃过期响应
    highlight: null,     // 悬停高亮的行业名
    pinned: null,        // 点击锁定的行业名
    labelHits: [],       // 折线图右端标签的命中区域 [{name,x0,y0,x1,y1}]
    heatHits: null,      // 热力图网格信息
  };

  var canvas = document.getElementById("chart");
  var tip = document.getElementById("hover-tip");
  var slider = document.getElementById("date-slider");
  var dateLabel = document.getElementById("date-label");
  var playBtn = document.getElementById("play-btn");

  function activeData() { return state.dm[state.metric]; }

  // 当前指标下某行业某日的值（share 模式画超配倍数）
  function valueOf(s, i) {
    if (state.metric === "share") return s.over_weight[i];
    return s[state.line][i];
  }

  function zoneOf(v) {
    if (v >= 75) return { t: "过热", c: "zone-hot" };
    if (v >= 50) return { t: "中枢上", c: "zone-up" };
    if (v >= 25) return { t: "中枢下", c: "zone-mid" };
    if (v >= 10) return { t: "冰点", c: "zone-cold" };
    return { t: "极冰", c: "zone-ice" };
  }

  function shareZoneOf(v) {
    if (v >= 1.5) return { t: "超配", c: "zone-hot" };
    if (v >= 1.0) return { t: "偏高", c: "zone-up" };
    if (v >= 0.67) return { t: "中性", c: "zone-mid" };
    return { t: "低配", c: "zone-ice" };
  }

  // 调色板顺序固定在 price 数据集上，保证同一行业跨指标同色
  function paletteSectors() {
    return (state.dm.price && state.dm.price.sectors) || (activeData() ? activeData().sectors : []);
  }

  function colorOf(name) {
    var arr = paletteSectors();
    var i = arr.findIndex(function (s) { return s.name === name; });
    return PALETTE[(i < 0 ? 0 : i) % PALETTE.length];
  }

  // 当前日期下的可见行业集合（TopN 过滤 + 高亮行业始终保留）
  function visibleSectors() {
    var end = state.idx;
    var arr = activeData().sectors.slice();
    if (state.topN > 0 && arr.length > state.topN) {
      arr.sort(function (a, b) { return nv(b, end) - nv(a, end); });
      var keep = arr.slice(0, state.topN);
      var hl = state.pinned || state.highlight;
      if (hl && !keep.some(function (s) { return s.name === hl; })) {
        var extra = arr.find(function (s) { return s.name === hl; });
        if (extra) keep.push(extra);
      }
      return keep;
    }
    return arr;
  }

  function nv(s, i) { var v = valueOf(s, i); return v == null ? -1e9 : v; }

  function setLoading(text) {
    document.querySelector("#rank-table tbody").innerHTML =
      '<tr><td colspan="14" class="loading">' + text + "</td></tr>";
  }

  function load(source) {
    stopPlay();
    state.pinned = state.highlight = null;
    state.dm = { price: null, volume: null, share: null };
    var seq = ++state.loadSeq;
    setLoading("加载中...");
    Promise.all([
      fetch("/api/breadth/rotation?source=" + source + "&metric=price").then(function (r) { return r.json(); }),
      fetch("/api/breadth/rotation?source=" + source + "&metric=volume").then(function (r) { return r.json(); }),
    ]).then(function (rs) {
      if (seq !== state.loadSeq) return null;
      state.dm.price = rs[0];
      state.dm.volume = rs[1];
      if (state.metric === "share") return ensureShare();  // 当前停留在占比视图时一并加载
      return null;
    }).then(function () {
      if (seq !== state.loadSeq) return;
      var d = activeData();
      if (!d || !d.dates.length) { setLoading("无数据"); return; }
      state.idx = Math.max(0, d.dates.length - 1);
      slider.max = String(Math.max(0, d.dates.length - 1));
      slider.value = String(state.idx);
      render();
    }).catch(function (e) {
      if (seq !== state.loadSeq) return;
      setLoading("加载失败: " + e);
    });
  }

  // share 数据集按需加载（服务端现算，较慢）
  function ensureShare() {
    if (state.dm.share) return Promise.resolve();
    var seq = state.loadSeq;
    setLoading("成交占比现算中（约几秒）...");
    return fetch("/api/breadth/amount-share?source=" + state.source)
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (seq !== state.loadSeq) throw new Error("stale");
        state.dm.share = d;
      });
  }

  function setMetric(m) {
    if (state.metric === m) return;
    var cur = activeData();
    var curDate = cur && cur.dates.length ? cur.dates[state.idx] : null;
    state.metric = m;
    document.getElementById("metric-price").classList.toggle("active", m === "price");
    document.getElementById("metric-volume").classList.toggle("active", m === "volume");
    document.getElementById("metric-share").classList.toggle("active", m === "share");
    document.getElementById("line-wrap").style.display = m === "share" ? "none" : "";
    var ready = m === "share" ? ensureShare() : Promise.resolve();
    ready.then(function () {
      var d = activeData();
      if (!d || !d.dates.length) { setLoading("无数据"); return; }
      var ni = curDate ? d.dates.indexOf(curDate) : -1;
      state.idx = ni >= 0 ? ni : d.dates.length - 1;
      slider.max = String(Math.max(0, d.dates.length - 1));
      slider.value = String(state.idx);
      render();
    }).catch(function (e) {
      if (e && e.message === "stale") return;
      setLoading("加载失败: " + e);
    });
  }

  function render() {
    var d = activeData();
    if (!d || !d.dates.length) return;
    dateLabel.textContent = d.dates[state.idx];
    if (state.view === "lines") drawLines();
    else drawHeatmap();
    renderTable();
  }

  function setupCanvas(height) {
    var dpr = window.devicePixelRatio || 1;
    var W = canvas.clientWidth || canvas.parentElement.clientWidth;
    canvas.width = W * dpr;
    canvas.height = height * dpr;
    canvas.style.height = height + "px";
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, height);
    return { ctx: ctx, W: W, H: height };
  }

  function viewRange() {
    var end = state.idx;
    var start = state.window > 0 ? Math.max(0, end - state.window + 1) : 0;
    return [start, end];
  }

  function chartTitle(sectorCnt, totalCnt) {
    var d = activeData();
    var t = "行业轮动 · " + METRIC_TITLE[state.metric] + " · ";
    t += state.metric === "share" ? "超配倍数(vs 60日均值)" : LINE_NAME[state.metric][state.line];
    t += " · 截至 " + d.dates[state.idx];
    if (state.topN > 0) t += " · Top " + Math.min(state.topN, sectorCnt) + "/" + totalCnt;
    return t;
  }

  // ----------------------------------------------------------------
  // 折线图
  // ----------------------------------------------------------------
  function drawLines() {
    var d = activeData();
    var dates = d.dates;
    var all = d.sectors;
    var range = viewRange();
    var start = range[0], end = range[1];
    var sectors = visibleSectors();
    var hl = state.pinned || state.highlight;
    var isShare = state.metric === "share";
    var refLines = isShare ? REF_LINES_SHARE : REF_LINES_BREADTH;

    var c = setupCanvas(600);
    var ctx = c.ctx, W = c.W, H = c.H;

    var lo = Infinity, hi = -Infinity;
    sectors.forEach(function (s) {
      for (var i = start; i <= end; i++) {
        var v = valueOf(s, i);
        if (v == null) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    });
    if (!isFinite(lo)) { lo = isShare ? 0.4 : 0; hi = isShare ? 1.6 : 100; }
    if (isShare) {
      lo = Math.min(lo - 0.1, 0.4);
      hi = Math.max(hi + 0.1, 1.6);
    } else {
      lo = Math.min(lo - 5, -5);
      hi = Math.max(hi + 5, 105);
    }

    var padL = 44, padR = 190, padT = 28, padB = 34;
    var plotW = W - padL - padR, plotH = H - padT - padB;
    var xOf = function (i) { return padL + (end === start ? 0 : (i - start) / (end - start) * plotW); };
    var yOf = function (v) { return padT + (hi - v) / (hi - lo) * plotH; };

    // 参考线 + y 轴
    ctx.font = "11px Inter, sans-serif";
    refLines.forEach(function (r) {
      var y = yOf(r.y);
      ctx.strokeStyle = r.color;
      ctx.globalAlpha = 0.4;
      ctx.setLineDash([5, 5]);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
      ctx.fillStyle = r.color;
      ctx.textAlign = "left";
      ctx.fillText(r.label, padL + 4, y - 3);
    });
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "right";
    var yTicks = isShare ? [2, 1.5, 1.25, 1, 0.75, 0.5, 0.25, 0] : [100, 75, 50, 25, 0, -25, -50];
    yTicks.forEach(function (v) {
      if (v < lo || v > hi) return;
      ctx.fillText(isShare ? v.toFixed(2).replace(/0+$/, "").replace(/\.$/, "") : String(v), padL - 6, yOf(v) + 3);
    });

    // x 轴日期
    ctx.textAlign = "center";
    var nPts = end - start + 1;
    var tickStep = Math.max(1, Math.floor(nPts / 8));
    for (var t = start; t <= end; t += tickStep) {
      ctx.fillStyle = "#64748b";
      ctx.fillText(dates[t].slice(5), xOf(t), H - 12);
      ctx.strokeStyle = "rgba(148,163,184,.1)";
      ctx.beginPath(); ctx.moveTo(xOf(t), padT); ctx.lineTo(xOf(t), padT + plotH); ctx.stroke();
    }

    // 标题
    ctx.fillStyle = "#cbd5e1";
    ctx.textAlign = "left";
    ctx.font = "bold 13px Inter, 'PingFang SC', 'Microsoft YaHei', sans-serif";
    ctx.fillText(chartTitle(sectors.length, all.length), padL, 17);

    function drawSector(s, dimmed) {
      var color = colorOf(s.name);
      var isHl = hl === s.name;
      for (var i = start + 1; i <= end; i++) {
        var v0 = valueOf(s, i - 1), v1 = valueOf(s, i);
        if (v0 == null || v1 == null) continue;
        var rising = v1 >= v0;
        ctx.strokeStyle = color;
        if (dimmed) {
          ctx.globalAlpha = 0.1;
          ctx.lineWidth = 1;
          ctx.setLineDash(rising ? [] : [2, 3]);
        } else if (isHl) {
          ctx.globalAlpha = 1;
          ctx.lineWidth = 3.4;
          ctx.setLineDash(rising ? [] : [4, 3]);
        } else {
          ctx.globalAlpha = rising ? 0.95 : 0.45;
          ctx.lineWidth = rising ? 2 : 1;
          ctx.setLineDash(rising ? [] : [2, 3]);
        }
        ctx.beginPath();
        ctx.moveTo(xOf(i - 1), yOf(v0));
        ctx.lineTo(xOf(i), yOf(v1));
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    // 先画非高亮，再画高亮（置顶）
    sectors.forEach(function (s) { if (s.name !== hl) drawSector(s, !!hl); });
    if (hl) {
      var s = sectors.find(function (x) { return x.name === hl; });
      if (s) drawSector(s, false);
    }

    // 金叉/死叉与双交叉序列标记（仅价格/量能宽度，成交占比无三线结构）
    var visibleNames = {};
    sectors.forEach(function (s) { visibleNames[s.name] = 1; });
    (d.crosses || []).forEach(function (ev) {
      if (ev.i < start || ev.i > end || !visibleNames[ev.sector]) return;
      var dimmed = hl && hl !== ev.sector;
      var strong = ev.zone !== "中位";
      if (!strong && hl !== ev.sector) return;  // 中位交叉默认隐藏，聚焦行业时才显示
      var golden = ev.kind === "golden";
      var size = ev.pair === "short-mid" ? 5 : 7;
      drawTriangle(ctx, xOf(ev.i), yOf(ev.value), size, golden,
        golden ? "#f87171" : "#4ade80", strong, dimmed ? 0.1 : strong ? 0.95 : 0.4);
    });
    (d.sequences || []).forEach(function (ev) {
      if (ev.i < start || ev.i > end || !visibleNames[ev.sector]) return;
      var dimmed = hl && hl !== ev.sector;
      var up = ev.kind === "double_golden";
      ctx.globalAlpha = dimmed ? 0.1 : 0.95;
      ctx.font = "bold 15px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = up ? "#ef4444" : "#22c55e";
      ctx.fillText("★", xOf(ev.i), yOf(ev.value) + 5);
      ctx.globalAlpha = 1;
    });

    // 右端标签（深色底板 chip，摊开避免重叠；排名快升的行业加 🚀）
    var srLabels = slopeRank(end);
    var labels = [];
    sectors.forEach(function (s) {
      var v = valueOf(s, end);
      if (v == null) return;
      var prev = end > 0 ? valueOf(s, end - 1) : null;
      var arrow = prev == null ? "" : v >= prev ? "↑" : "↓";
      var rocket = srLabels[s.name] && srLabels[s.name].rankChg >= ROCKET_RANK_CHG ? " 🚀" : "";
      labels.push({ name: s.name, v: v, text: s.name + " " + fmtVal(v) + arrow + rocket, color: colorOf(s.name) });
    });
    labels.sort(function (a, b) { return a.v - b.v; });
    var yTop = padT + 10, yBot = padT + plotH - 10;
    var ys = labels.map(function (l) { return Math.min(Math.max(yOf(l.v), yTop), yBot); });
    for (var i = 1; i < ys.length; i++) if (ys[i] - ys[i - 1] < LABEL_GAP) ys[i] = ys[i - 1] + LABEL_GAP;
    if (ys.length && ys[ys.length - 1] > yBot) {
      ys[ys.length - 1] = yBot;
      for (var j = ys.length - 2; j >= 0; j--) if (ys[j + 1] - ys[j] < LABEL_GAP) ys[j] = ys[j + 1] - LABEL_GAP;
    }

    state.labelHits = [];
    ctx.font = "bold 11px Inter, 'PingFang SC', 'Microsoft YaHei', sans-serif";
    labels.forEach(function (l, i) {
      var y = ys[i];
      var active = !hl || hl === l.name;
      // 引线
      ctx.strokeStyle = l.color;
      ctx.globalAlpha = active ? 0.5 : 0.15;
      ctx.lineWidth = 0.6;
      ctx.beginPath(); ctx.moveTo(padL + plotW + 2, yOf(l.v)); ctx.lineTo(padL + plotW + 9, y); ctx.stroke();
      // 底板 chip
      var tw = ctx.measureText(l.text).width;
      var cx = padL + plotW + 12, cy = y - 8, cw = tw + 12, ch = 16;
      ctx.globalAlpha = active ? (hl === l.name ? 1 : 0.92) : 0.3;
      ctx.fillStyle = hl === l.name ? "#155e75" : "#0b1627";
      ctx.strokeStyle = l.color;
      ctx.lineWidth = 1;
      roundRect(ctx, cx, cy, cw, ch, 7);
      ctx.fill();
      ctx.stroke();
      ctx.globalAlpha = active ? 1 : 0.4;
      ctx.fillStyle = l.color;
      ctx.textAlign = "left";
      ctx.fillText(l.text, cx + 6, y + 3.5);
      ctx.globalAlpha = 1;
      state.labelHits.push({ name: l.name, x0: cx, y0: cy, x1: cx + cw, y1: cy + ch });
    });
  }

  function fmtVal(v) { return state.metric === "share" ? v.toFixed(2) : v.toFixed(1); }

  function drawTriangle(ctx, x, y, size, up, color, filled, alpha) {
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    if (up) {
      ctx.moveTo(x, y - size); ctx.lineTo(x + size, y + size * 0.7); ctx.lineTo(x - size, y + size * 0.7);
    } else {
      ctx.moveTo(x, y + size); ctx.lineTo(x + size, y - size * 0.7); ctx.lineTo(x - size, y - size * 0.7);
    }
    ctx.closePath();
    if (filled) { ctx.fillStyle = color; ctx.fill(); }
    else { ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.stroke(); }
    ctx.globalAlpha = 1;
  }

  // 斜率与排名变化：当前日期 vs SLOPE_WINDOW 日前（卢老师: 穿越多个行业向上 = 领头行业/赔率）
  function slopeRank(end) {
    var prevIdx = end - SLOPE_WINDOW, out = {};
    if (prevIdx < 0) return out;
    var d = activeData();
    var rankOf = function (idx) {
      var arr = [];
      d.sectors.forEach(function (s) {
        var v = valueOf(s, idx);
        if (v != null) arr.push({ name: s.name, v: v });
      });
      arr.sort(function (a, b) { return b.v - a.v; });
      var m = {};
      arr.forEach(function (e, i) { m[e.name] = i + 1; });
      return m;
    };
    var rankNow = rankOf(end), rankPrev = rankOf(prevIdx);
    d.sectors.forEach(function (s) {
      var v0 = valueOf(s, prevIdx), v1 = valueOf(s, end);
      if (v0 == null || v1 == null) return;
      out[s.name] = { chg: v1 - v0, rankChg: (rankPrev[s.name] || 0) - (rankNow[s.name] || 0) };
    });
    return out;
  }

  // 当前日期向前回看，每个行业最近的交叉/序列信号
  function latestSignalMap() {
    var end = state.idx, map = {};
    var d = activeData();
    (d.crosses || []).forEach(function (ev) {
      if (ev.i > end || end - ev.i > CROSS_LOOKBACK) return;
      var cur = map[ev.sector];
      if (!cur || ev.i > cur.i) map[ev.sector] = ev;
    });
    (d.sequences || []).forEach(function (ev) {
      if (ev.i > end || end - ev.i > CROSS_LOOKBACK) return;
      var cur = map[ev.sector];
      if (!cur || ev.i >= cur.i) map[ev.sector] = ev;  // 序列信号优先
    });
    return map;
  }

  // 量价状态：价格短线 × 量能短线方向组合（引擎 short_up = diff>0，这里同口径推导）
  function vpStates() {
    var p = state.dm.price, v = state.dm.volume, out = {};
    if (!p || !v || !p.dates.length || !v.dates.length) return out;
    var dateStr = activeData().dates[state.idx];
    var pi = p.dates.indexOf(dateStr);
    var vi = v.dates.indexOf(dateStr);
    if (pi < 0 || vi < 0) return out;
    var vByName = {};
    v.sectors.forEach(function (s) { vByName[s.name] = s; });
    p.sectors.forEach(function (ps) {
      var vs = vByName[ps.name];
      if (!vs) return;
      var pv = ps.short[pi], vv = vs.short[vi];
      if (pv == null || vv == null) return;
      var pPrev = pi > 0 ? ps.short[pi - 1] : null;
      var vPrev = vi > 0 ? vs.short[vi - 1] : null;
      var pUp = pPrev == null ? false : pv > pPrev;
      var vUp = vPrev == null ? false : vv > vPrev;
      var st;
      if (pUp && vUp) st = "resonance";
      else if (pUp) st = "topdiv";
      else if (vUp) st = pv < 35 ? "bottomvol" : "volfall";
      else st = "shrink";
      out[ps.name] = { state: st, pv: pv, vv: vv, pUp: pUp, vUp: vUp };
    });
    return out;
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  // ----------------------------------------------------------------
  // 热力图
  // ----------------------------------------------------------------
  function heatColor(v) {
    // -10..130 映射 冷(青)→暗→热(红)
    var t = Math.max(0, Math.min(1, (v + 10) / 140));
    var hue = 200 - t * 200;            // 200(青) -> 0(红)
    var light = 18 + t * 42;            // 越热越亮
    return "hsl(" + hue + ", 75%, " + light + "%)";
  }

  function shareHeatColor(v) {
    // 超配倍数：1 中性暗色；>=1.5 渐深红；<=0.67 渐深青
    var dev = v - 1;
    if (dev >= 0) {
      var t = Math.min(1, dev / 0.8);
      return "hsl(0, 72%, " + (16 + t * 40) + "%)";
    }
    var t2 = Math.min(1, -dev / 0.5);
    return "hsl(195, 72%, " + (16 + t2 * 40) + "%)";
  }

  function drawHeatmap() {
    var d = activeData();
    var dates = d.dates;
    var range = viewRange();
    var start = range[0], end = range[1];
    var hl = state.pinned || state.highlight;
    var isShare = state.metric === "share";
    var colorFn = isShare ? shareHeatColor : heatColor;

    // 行业按当前值降序
    var sectors = d.sectors.slice().sort(function (a, b) { return nv(b, end) - nv(a, end); });
    if (state.topN > 0 && sectors.length > state.topN) sectors = sectors.slice(0, state.topN);

    var rowH = 22, padL = 130, padR = 66, padT = 30, padB = 40;
    var c0 = setupCanvas(10);
    var W = c0.W;
    var plotW = W - padL - padR;
    var nCols = end - start + 1;
    var cellW = Math.max(1.5, plotW / nCols);
    var H = padT + sectors.length * rowH + padB;
    var c = setupCanvas(H);
    var ctx = c.ctx;
    W = c.W;

    // 标题
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "bold 13px Inter, 'PingFang SC', 'Microsoft YaHei', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("行业轮动热力图 · " + METRIC_TITLE[state.metric] + (isShare ? "(超配倍数)" : "") + " · 截至 " + dates[end], padL, 18);

    // 单元格
    sectors.forEach(function (s, r) {
      var y = padT + r * rowH;
      var dimmed = hl && hl !== s.name;
      for (var i = start; i <= end; i++) {
        var v = valueOf(s, i);
        if (v == null) continue;
        ctx.fillStyle = colorFn(v);
        ctx.globalAlpha = dimmed ? 0.15 : 1;
        ctx.fillRect(padL + (i - start) * cellW, y + 1, cellW - 0.4, rowH - 2);
      }
      ctx.globalAlpha = 1;
      // 行标签
      ctx.fillStyle = dimmed ? "#475569" : "#cbd5e1";
      ctx.font = "11px Inter, 'PingFang SC', 'Microsoft YaHei', sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(s.name, padL - 6, y + rowH / 2 + 3.5);
      // 当前值
      var cv = valueOf(s, end);
      if (cv != null) {
        var prev = end > 0 ? valueOf(s, end - 1) : null;
        ctx.fillStyle = colorFn(cv);
        ctx.globalAlpha = dimmed ? 0.3 : 1;
        ctx.textAlign = "left";
        ctx.font = "bold 11px Inter, sans-serif";
        ctx.fillText(fmtVal(cv) + (prev == null ? "" : cv >= prev ? "↑" : "↓"), padL + plotW + 6, y + rowH / 2 + 3.5);
        ctx.globalAlpha = 1;
      }
    });

    // 当前日期竖线
    var cx = padL + (end - start) * cellW + cellW / 2;
    ctx.strokeStyle = "#e2e8f0";
    ctx.globalAlpha = 0.7;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + sectors.length * rowH); ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    // x 轴日期
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "center";
    ctx.font = "11px Inter, sans-serif";
    var tickStep = Math.max(1, Math.floor(nCols / 8));
    for (var t = start; t <= end; t += tickStep) {
      ctx.fillText(dates[t].slice(5), padL + (t - start + 0.5) * cellW, H - 14);
    }

    state.heatHits = { padL: padL, padT: padT, rowH: rowH, cellW: cellW, start: start, end: end, sectors: sectors.map(function (s) { return s.name; }) };
  }

  // ----------------------------------------------------------------
  // 排行表
  // ----------------------------------------------------------------
  var HEAD_BREADTH = ["#", "行业", "值", "方向", "位置", "交叉", "量价状态", "5日变动", "排名变化", "仓位%", "短线", "中线", "长线", "股票数"];
  var HEAD_SHARE = ["#", "行业", "超配", "方向", "位置", "占比%", "MA5", "MA20", "量价状态", "5日变动", "排名变化", "股票数"];

  function renderTable() {
    var d = activeData();
    var end = state.idx;
    var isShare = state.metric === "share";
    var valueName = state.metric === "price" ? "均占" : state.metric === "volume" ? "量宽" : "超配";
    var head = isShare ? HEAD_SHARE.slice() : HEAD_BREADTH.slice();
    head[2] = valueName;
    document.getElementById("rank-head").innerHTML =
      head.map(function (h) { return "<th>" + h + "</th>"; }).join("");

    var sr = slopeRank(end);
    var vp = vpStates();
    var rows = d.sectors.map(function (s) {
      var v = valueOf(s, end);
      if (v == null) return null;
      var prev = end > 0 ? valueOf(s, end - 1) : null;
      var e = sr[s.name] || {};
      var row = {
        name: s.name, v: v, up: prev == null ? true : v >= prev, cnt: s.stock_cnt,
        chg: e.chg, rankChg: e.rankChg,
      };
      if (isShare) {
        row.share = s.share[end]; row.ma5 = s.share_ma5[end]; row.ma20 = s.share_ma20[end];
      } else {
        row.pos = s.position[end]; row.short = s.short[end]; row.mid = s.mid[end]; row.long = s.long[end];
      }
      return row;
    }).filter(Boolean);
    if (state.sortBy === "chg") rows.sort(function (a, b) { return (b.chg == null ? -1e9 : b.chg) - (a.chg == null ? -1e9 : a.chg); });
    else if (state.sortBy === "rank") rows.sort(function (a, b) { return (b.rankChg == null ? -1e9 : b.rankChg) - (a.rankChg == null ? -1e9 : a.rankChg); });
    else rows.sort(function (a, b) { return b.v - a.v; });

    var hl = state.pinned || state.highlight;
    var sigMap = latestSignalMap();
    var html = rows.map(function (r, i) {
      var cls = r.up ? "up" : "down";
      var z = isShare ? shareZoneOf(r.v) : zoneOf(r.v);
      var sw = "<span class='swatch' style='background:" + colorOf(r.name) + "'></span>";
      var cells =
        "<td class='muted'>" + (i + 1) + "</td>" +
        "<td>" + sw + r.name + "</td>" +
        "<td class='" + cls + "' style='font-weight:700'>" + fmtVal(r.v) + "</td>" +
        "<td class='" + cls + "'>" + (r.up ? "↑" : "↓") + "</td>" +
        "<td><span class='zone " + z.c + "'>" + z.t + "</span></td>";
      if (isShare) {
        cells +=
          "<td>" + (r.share == null ? "-" : r.share.toFixed(2)) + "</td>" +
          "<td>" + (r.ma5 == null ? "-" : r.ma5.toFixed(2)) + "</td>" +
          "<td>" + (r.ma20 == null ? "-" : r.ma20.toFixed(2)) + "</td>";
      } else {
        cells += "<td>" + signalCell(sigMap[r.name], end) + "</td>";
      }
      cells += "<td>" + vpCell(vp[r.name]) + "</td>";
      if (isShare) {
        cells +=
          "<td class='" + (r.chg == null ? "" : r.chg >= 0 ? "up" : "down") + "'>" + (r.chg == null ? "-" : (r.chg >= 0 ? "+" : "") + r.chg.toFixed(2)) + "</td>" +
          "<td class='" + (r.rankChg == null ? "" : r.rankChg > 0 ? "up" : r.rankChg < 0 ? "down" : "") + "'>" + (r.rankChg == null ? "-" : r.rankChg > 0 ? "+" + r.rankChg : r.rankChg) + (r.rankChg >= ROCKET_RANK_CHG ? " 🚀" : "") + "</td>";
      } else {
        cells +=
          "<td class='" + (r.chg == null ? "" : r.chg >= 0 ? "up" : "down") + "'>" + (r.chg == null ? "-" : (r.chg >= 0 ? "+" : "") + r.chg.toFixed(1)) + "</td>" +
          "<td class='" + (r.rankChg == null ? "" : r.rankChg > 0 ? "up" : r.rankChg < 0 ? "down" : "") + "'>" + (r.rankChg == null ? "-" : r.rankChg > 0 ? "+" + r.rankChg : r.rankChg) + (r.rankChg >= ROCKET_RANK_CHG ? " 🚀" : "") + "</td>" +
          "<td>" + (r.pos == null ? "-" : r.pos.toFixed(0)) + "</td>" +
          "<td>" + fmt(r.short) + "</td>" +
          "<td>" + fmt(r.mid) + "</td>" +
          "<td>" + fmt(r.long) + "</td>";
      }
      cells += "<td class='muted'>" + r.cnt + "</td>";
      return "<tr data-name='" + r.name + "'" + (hl === r.name ? " class='hl'" : "") + ">" + cells + "</tr>";
    }).join("");
    var tbody = document.querySelector("#rank-table tbody");
    tbody.innerHTML = html;
    Array.prototype.forEach.call(tbody.querySelectorAll("tr"), function (tr) {
      tr.addEventListener("mouseenter", function () { setHighlight(tr.dataset.name, false); });
      tr.addEventListener("mouseleave", function () { setHighlight(null, false); });
      tr.addEventListener("click", function () { togglePin(tr.dataset.name); });
    });
  }

  function vpCell(e) {
    if (!e) return "<span class='muted'>-</span>";
    var l = VP_LABEL[e.state];
    return "<span class='vp " + l.c + "' title='价" + e.pv.toFixed(0) + (e.pUp ? "↑" : "↓") +
      " / 量" + e.vv.toFixed(0) + (e.vUp ? "↑" : "↓") + "'>" + l.t + "</span>";
  }

  function signalCell(sig, end) {
    if (!sig) return "<span class='muted'>-</span>";
    var ago = end - sig.i;
    var agoTxt = ago === 0 ? "今日" : ago + "日前";
    if (sig.kind === "double_golden") return "<span class='zone zone-hot'>主升确认</span> <span class='muted' style='font-size:10px'>" + agoTxt + "</span>";
    if (sig.kind === "double_dead") return "<span class='zone zone-cold'>主跌确认</span> <span class='muted' style='font-size:10px'>" + agoTxt + "</span>";
    var golden = sig.kind === "golden";
    var strong = (golden && sig.zone === "低位") || (!golden && sig.zone === "高位");
    var txt = (golden ? "金叉·" : "死叉·") + PAIR_LABEL[sig.pair];
    return "<span class='" + (golden ? "up" : "down") + "'" + (strong ? " style='font-weight:700'" : "") + ">" +
      txt + "</span> <span class='muted' style='font-size:10px'>" + agoTxt + "</span>";
  }

  function fmt(v) { return v == null ? "-" : v.toFixed(1); }

  function setHighlight(name, fromCanvas) {
    if (state.highlight === name) return;
    state.highlight = name;
    canvas.style.cursor = name ? "pointer" : "default";
    render();
  }

  function togglePin(name) {
    state.pinned = state.pinned === name ? null : name;
    render();
  }

  // ----------------------------------------------------------------
  // 画布交互
  // ----------------------------------------------------------------
  function canvasPos(e) {
    var rect = canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top, rect: rect };
  }

  // 悬停提示：同时给出价格/量能短线宽度（成交占比模式下加占比与超配）
  function tipText(name, dateStr, val) {
    var txt = name + " · " + dateStr + " · ";
    if (state.metric === "share") {
      var s = activeData().sectors.find(function (x) { return x.name === name; });
      var i = activeData().dates.indexOf(dateStr);
      var share = s && i >= 0 ? s.share[i] : null;
      txt += "占比 " + (share == null ? "-" : share.toFixed(2) + "%") + " · 超配 " + (val == null ? "-" : val.toFixed(2));
      return txt;
    }
    var p = state.dm.price, v = state.dm.volume;
    var pv = null, vv = null;
    if (p) {
      var pi = p.dates.indexOf(dateStr);
      var ps = p.sectors.find(function (x) { return x.name === name; });
      if (ps && pi >= 0) pv = ps.short[pi];
    }
    if (v) {
      var vi = v.dates.indexOf(dateStr);
      var vs = v.sectors.find(function (x) { return x.name === name; });
      if (vs && vi >= 0) vv = vs.short[vi];
    }
    txt += "价 " + (pv == null ? "-" : pv.toFixed(1)) + " / 量 " + (vv == null ? "-" : vv.toFixed(1));
    if (state.metric === "volume" || state.metric === "price") {
      txt += " · " + METRIC_TITLE[state.metric] + " " + (val == null ? "-" : val.toFixed(1));
    }
    return txt;
  }

  canvas.addEventListener("mousemove", function (e) {
    var p = canvasPos(e);
    var d = activeData();
    if (!d) return;
    if (state.view === "lines") {
      var hit = null;
      state.labelHits.forEach(function (h) {
        if (p.x >= h.x0 && p.x <= h.x1 && p.y >= h.y0 && p.y <= h.y1) hit = h.name;
      });
      setHighlight(hit, true);
      if (hit) showTip(p, tipText(hit, d.dates[state.idx], valueOf(d.sectors.find(function (x) { return x.name === hit; }), state.idx)));
      else hideTip();
    } else if (state.heatHits) {
      var hh = state.heatHits;
      var col = Math.floor((p.x - hh.padL) / hh.cellW) + hh.start;
      var row = Math.floor((p.y - hh.padT) / hh.rowH);
      if (col >= hh.start && col <= hh.end && row >= 0 && row < hh.sectors.length) {
        var name = hh.sectors[row];
        var s = d.sectors.find(function (x) { return x.name === name; });
        var v = s ? valueOf(s, col) : null;
        setHighlight(name, true);
        if (v != null) showTip(p, tipText(name, d.dates[col], v));
      } else {
        setHighlight(null, true);
        hideTip();
      }
    }
  });
  canvas.addEventListener("mouseleave", function () { setHighlight(null, true); hideTip(); });
  canvas.addEventListener("click", function (e) {
    if (state.highlight) togglePin(state.highlight);
  });

  function showTip(p, text) {
    tip.textContent = text;
    tip.style.display = "block";
    tip.style.left = Math.min(p.x + 14, p.rect.width - 260) + "px";
    tip.style.top = (p.y + 12) + "px";
  }
  function hideTip() { tip.style.display = "none"; }

  // ----------------------------------------------------------------
  // 控件
  // ----------------------------------------------------------------
  function stopPlay() {
    state.playing = false;
    if (state.timer) { clearInterval(state.timer); state.timer = null; }
    playBtn.textContent = "▶ 回放";
    playBtn.classList.remove("playing");
  }

  playBtn.addEventListener("click", function () {
    var d = activeData();
    if (!d) return;
    if (state.playing) { stopPlay(); return; }
    state.playing = true;
    playBtn.textContent = "⏸ 暂停";
    playBtn.classList.add("playing");
    if (state.idx >= d.dates.length - 1) state.idx = 0;
    state.timer = setInterval(function () {
      state.idx++;
      if (state.idx >= d.dates.length - 1) {
        state.idx = d.dates.length - 1;
        stopPlay();
      }
      slider.value = String(state.idx);
      render();
    }, 220);
  });

  slider.addEventListener("input", function () {
    state.idx = parseInt(slider.value, 10);
    render();
  });
  document.getElementById("source-sel").addEventListener("change", function (e) {
    state.source = e.target.value;
    load(state.source);
  });
  document.getElementById("metric-price").addEventListener("click", function () { setMetric("price"); });
  document.getElementById("metric-volume").addEventListener("click", function () { setMetric("volume"); });
  document.getElementById("metric-share").addEventListener("click", function () { setMetric("share"); });
  document.getElementById("line-sel").addEventListener("change", function (e) {
    state.line = e.target.value;
    render();
  });
  document.getElementById("window-sel").addEventListener("change", function (e) {
    state.window = parseInt(e.target.value, 10);
    render();
  });
  document.getElementById("topn-sel").addEventListener("change", function (e) {
    state.topN = parseInt(e.target.value, 10);
    render();
  });
  document.getElementById("sort-sel").addEventListener("change", function (e) {
    state.sortBy = e.target.value;
    render();
  });
  document.getElementById("view-lines").addEventListener("click", function () {
    state.view = "lines";
    this.classList.add("active");
    document.getElementById("view-heatmap").classList.remove("active");
    render();
  });
  document.getElementById("view-heatmap").addEventListener("click", function () {
    state.view = "heatmap";
    this.classList.add("active");
    document.getElementById("view-lines").classList.remove("active");
    render();
  });
  window.addEventListener("resize", function () { render(); });

  load(state.source);
})();
