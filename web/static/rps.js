/* 三线红 · 个股 RPS 股票池
 * 数据: GET /api/rps/pool?date=YYYY-MM-DD
 * 判定在浏览器端实时重算：RPS>阈值 / 短期≥N个 / 回撤<M%
 * 过滤: 排除ST / 只看共振 / 行业 / 代码名称搜索；点击表头排序；点击行打开 K线图
 */
(function () {
  "use strict";

  var GOOD_STATES = { "量价共振": 1, "底部放量": 1 };
  var VP_CLASS = {
    "量价共振": "vp-resonance", "顶背离": "vp-topdiv", "底部放量": "vp-bottomvol",
    "放量回落": "vp-volfall", "量缩价弱": "vp-shrink",
  };
  var COLUMNS = [
    { k: "rank", t: "#", sortable: false },
    { k: "code", t: "代码" },
    { k: "name", t: "名称" },
    { k: "industry", t: "东财行业" },
    { k: "ind_vp", t: "行业量价" },
    { k: "rps5", t: "RPS5" },
    { k: "rps20", t: "RPS20" },
    { k: "rps50", t: "RPS50" },
    { k: "rps120", t: "RPS120" },
    { k: "rps250", t: "RPS250" },
    { k: "nh", t: "距新高" },
    { k: "etf", t: "ETF雷达", sortable: false },
  ];
  var MAX_ROWS = 500;

  var state = {
    data: null,
    sortKey: null,   // null = 默认 longBest 排序
    sortDir: -1,
  };

  var dateSel = document.getElementById("date-sel");
  var thRps = document.getElementById("th-rps");
  var thShort = document.getElementById("th-short");
  var thDd = document.getElementById("th-dd");
  var fSt = document.getElementById("f-st");
  var fRes = document.getElementById("f-res");
  var fInd = document.getElementById("f-ind");
  var fQ = document.getElementById("f-q");

  function params() {
    return {
      th: parseFloat(thRps.value) || 85,
      shortMin: parseInt(thShort.value, 10) || 2,
      nhMin: 1 - (parseFloat(thDd.value) || 15) / 100,
    };
  }

  function pass(s, th, shortMin, nhMin) {
    var longOk = (s.rps120 != null && s.rps120 > th) || (s.rps250 != null && s.rps250 > th);
    var shortCnt = 0;
    if (s.rps50 != null && s.rps50 > th) shortCnt++;
    if (s.rps20 != null && s.rps20 > th) shortCnt++;
    if (s.rps5 != null && s.rps5 > th) shortCnt++;
    return longOk && shortCnt >= shortMin && s.nh != null && s.nh > nhMin;
  }

  function isResonant(s) {
    if (GOOD_STATES[s.ind_vp]) return true;
    return s.etf.indexOf("(量价共振)") >= 0 || s.etf.indexOf("(底部放量)") >= 0;
  }

  function longBest(s) {
    return Math.max(s.rps120 == null ? -1 : s.rps120, s.rps250 == null ? -1 : s.rps250);
  }

  function load(date) {
    setLoading("加载中...");
    fetch("/api/rps/pool" + (date ? "?date=" + date : ""))
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (d.detail) throw new Error(d.detail);
        state.data = d;
        dateSel.innerHTML = d.dates.map(function (x) {
          return "<option value='" + x + "'" + (x === d.date ? " selected" : "") + ">" + x + "</option>";
        }).join("");
        // 行业下拉
        var inds = {};
        d.stocks.forEach(function (s) { if (s.industry !== "-") inds[s.industry] = 1; });
        fInd.innerHTML = "<option value=''>全部</option>" + Object.keys(inds).sort().map(function (x) {
          return "<option value='" + x + "'>" + x + "</option>";
        }).join("");
        render();
      })
      .catch(function (e) { setLoading("加载失败: " + e); });
  }

  function setLoading(t) {
    document.querySelector("#pool-table tbody").innerHTML =
      '<tr><td colspan="12" class="loading">' + t + "</td></tr>";
    document.getElementById("stats").textContent = t;
  }

  function render() {
    var d = state.data;
    if (!d || !d.stocks) return;
    var p = params();
    var q = fQ.value.trim();
    var rows = [];
    var nPass = 0, nRes = 0;
    d.stocks.forEach(function (s) {
      if (!pass(s, p.th, p.shortMin, p.nhMin)) return;
      nPass++;
      s._res = isResonant(s);
      if (s._res) nRes++;
      if (fSt.checked && s.st) return;
      if (fRes.checked && !s._res) return;
      if (fInd.value && s.industry !== fInd.value) return;
      if (q && s.code.indexOf(q) < 0 && s.name.indexOf(q) < 0) return;
      rows.push(s);
    });

    // 排序
    var k = state.sortKey, dir = state.sortDir;
    rows.sort(function (a, b) {
      var va, vb;
      if (!k) {
        va = longBest(a) * 10000 + (a.rps50 || 0);
        vb = longBest(b) * 10000 + (b.rps50 || 0);
        return vb - va;
      }
      va = a[k]; vb = b[k];
      if (va == null) va = k === "name" || k === "code" || k === "industry" || k === "ind_vp" ? "" : -1e9;
      if (vb == null) vb = k === "name" || k === "code" || k === "industry" || k === "ind_vp" ? "" : -1e9;
      if (va < vb) return -dir;
      if (va > vb) return dir;
      return 0;
    });

    // 表头
    document.getElementById("pool-head").innerHTML = COLUMNS.map(function (c) {
      var cls = c.k === state.sortKey ? " class='sorted'" : "";
      var mark = c.k === state.sortKey ? (state.sortDir < 0 ? " ▼" : " ▲") : "";
      return "<th data-k='" + c.k + "'" + cls + (c.sortable === false ? " data-nosort='1'" : "") + ">" + c.t + mark + "</th>";
    }).join("");
    Array.prototype.forEach.call(document.querySelectorAll("#pool-head th"), function (th) {
      th.addEventListener("click", function () {
        if (th.dataset.nosort) return;
        var key = th.dataset.k;
        if (state.sortKey === key) state.sortDir = -state.sortDir;
        else { state.sortKey = key; state.sortDir = -1; }
        render();
      });
    });

    // 统计
    document.getElementById("stats").innerHTML =
      "<span>三线红入选 <b>" + nPass + "</b> / " + d.stocks.length + " 只</span>" +
      "<span>三体系共振 <b class='res'>" + nRes + "</b> 只</span>" +
      "<span>当前显示 <b>" + Math.min(rows.length, MAX_ROWS) + "</b> 只</span>" +
      (d.state_date ? "<span class='muted'>行业量价状态日期 " + d.state_date + "</span>" : "") +
      (rows.length > MAX_ROWS ? "<span class='muted'>（仅显示前 " + MAX_ROWS + "）</span>" : "");

    // 表体
    var html = rows.slice(0, MAX_ROWS).map(function (s, i) {
      var vpCls = VP_CLASS[s.ind_vp] || "";
      var vpCell = s.ind_vp === "-" ? "<span class='muted'>-</span>"
        : "<span class='vp " + vpCls + "'>" + s.ind_vp + "</span>";
      return "<tr data-code='" + s.code + "'>" +
        "<td class='muted'>" + (i + 1) + "</td>" +
        "<td>" + s.code + "</td>" +
        "<td>" + s.name + (s.st ? "<span class='st-tag'>ST</span>" : "") + (s._res ? " <span style='color:#67e8f9' title='三体系共振'>◆</span>" : "") + "</td>" +
        "<td>" + s.industry + "</td>" +
        "<td>" + vpCell + "</td>" +
        rpsCell(s.rps5, p.th) + rpsCell(s.rps20, p.th) + rpsCell(s.rps50, p.th) +
        rpsCell(s.rps120, p.th) + rpsCell(s.rps250, p.th) +
        "<td>" + (s.nh == null ? "-" : ((1 - s.nh) * 100).toFixed(1) + "%") + "</td>" +
        "<td class='muted' style='font-size:11px'>" + (s.etf || "-") + "</td>" +
        "</tr>";
    }).join("");
    var tbody = document.querySelector("#pool-table tbody");
    tbody.innerHTML = html || '<tr><td colspan="12" class="loading">当前参数下无入选股票</td></tr>';
    Array.prototype.forEach.call(tbody.querySelectorAll("tr[data-code]"), function (tr) {
      tr.addEventListener("click", function () {
        window.open("/chart?code=" + tr.dataset.code, "_blank");
      });
    });
  }

  function rpsCell(v, th) {
    if (v == null) return "<td class='muted'>-</td>";
    return "<td class='" + (v > th ? "rps-pass" : "") + "'>" + v.toFixed(0) + "</td>";
  }

  dateSel.addEventListener("change", function () { load(this.value); });
  [thRps, thShort, thDd].forEach(function (el) { el.addEventListener("input", render); });
  [fSt, fRes].forEach(function (el) { el.addEventListener("change", render); });
  fInd.addEventListener("change", render);
  fQ.addEventListener("input", render);
  document.getElementById("btn-reset").addEventListener("click", function () {
    thRps.value = 85; thShort.value = 2; thDd.value = 15;
    fSt.checked = true; fRes.checked = false; fInd.value = ""; fQ.value = "";
    state.sortKey = null; state.sortDir = -1;
    render();
  });

  load();
})();
