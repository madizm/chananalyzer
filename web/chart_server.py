from __future__ import annotations

from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from Debug.allweather_paper_trading import step_all_aw_paper_accounts
from Debug.bsp_paper_trading import (
    close_paper_position,
    record_manual_fill,
    skip_paper_order,
    step_all_paper_accounts,
)
from Debug.etf_paper_trading import step_all_etf_paper_accounts
from .allweather_paper_payload import build_aw_paper_dashboard
from .breadth_payload import METRICS, build_amount_share_payload, build_breadth_payload
from .etf_paper_payload import build_etf_paper_dashboard
from .rps_payload import build_rps_pool_payload
from .chart_payload import build_chart_request, build_payload, payload_cache
from .index_payload import build_index_dashboard
from .paper_payload import build_paper_dashboard
from .sequence_payload import build_sequence_dashboard, list_sequence_runs
from .signal_payload import build_signal_dashboard, list_signal_runs

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
CHARTING_LIBRARY_DIR = ROOT_DIR / "charting_library" / "charting_library"

app = FastAPI(title="ChanAnalyzer Online Chart", version="0.1.0")
app.add_middleware(GZipMiddleware, minimum_size=100_000)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if CHARTING_LIBRARY_DIR.exists():
    app.mount("/charting_library", StaticFiles(directory=str(CHARTING_LIBRARY_DIR)), name="charting_library")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/chart")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    from fastapi import Response
    return Response(status_code=204)


@app.get("/chart", include_in_schema=False)
def chart_page():
    return FileResponse(STATIC_DIR / "chart.html")


@app.get("/indices", include_in_schema=False)
def indices_page():
    return FileResponse(STATIC_DIR / "indices.html")


@app.get("/api/indices")
def indices_payload():
    return build_index_dashboard()


@app.get("/signals", include_in_schema=False)
def signals_page():
    return FileResponse(STATIC_DIR / "signals.html")


@app.get("/paper", include_in_schema=False)
def paper_page():
    return FileResponse(STATIC_DIR / "paper.html")


@app.get("/sequence", include_in_schema=False)
def sequence_page():
    return FileResponse(STATIC_DIR / "sequence.html")


@app.get("/breadth", include_in_schema=False)
def breadth_page():
    return FileResponse(STATIC_DIR / "breadth.html")


@app.get("/rps", include_in_schema=False)
def rps_page():
    return FileResponse(STATIC_DIR / "rps.html")


@app.get("/api/rps/pool")
def rps_pool(
    date: str | None = Query(None, description="交易日 YYYY-MM-DD；不传则取最新"),
):
    try:
        return build_rps_pool_payload(date)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取三线红股票池失败: {exc}") from exc


@app.get("/api/breadth/rotation")
def breadth_rotation(
    source: str = Query("etf", description="板块口径：etf / industry"),
    metric: str = Query("price", description="指标口径：price=价格宽度 / volume=量能宽度"),
):
    if source not in ("etf", "industry"):
        raise HTTPException(status_code=400, detail="source 仅支持 etf / industry")
    if metric not in METRICS:
        raise HTTPException(status_code=400, detail="metric 仅支持 price / volume")
    return build_breadth_payload(source, metric)


@app.get("/api/breadth/amount-share")
def breadth_amount_share(
    source: str = Query("etf", description="板块口径：etf / industry"),
):
    if source not in ("etf", "industry"):
        raise HTTPException(status_code=400, detail="source 仅支持 etf / industry")
    payload = build_amount_share_payload(source)
    payload.pop("_kline_max_date", None)  # 内部缓存键，不下发
    return payload


@app.get("/api/chart/payload")
def chart_payload(
    code: str = Query(..., description="股票代码，如 002112 / 000001.SZ"),
    lv: str = Query("day", description="级别：day/week/5m/15m/30m/60m"),
    begin: str | None = Query(None, description="开始日期，YYYY-MM-DD"),
    end: str | None = Query(None, description="结束日期，YYYY-MM-DD"),
    data_src: str = Query("TDX", description="数据源：TDX/TUSHARE/CACHE_DB/..."),
    autype: str = Query("QFQ", description="复权：QFQ/HFQ/NONE"),
    x_range: int = Query(500, ge=0, description="初始可见 K 线数量，0 表示全部"),
    plot_mean: bool = Query(False, description="是否展示均线"),
    refresh: bool = Query(False, description="是否跳过内存缓存重新计算"),
):
    try:
        req = build_chart_request(
            code=code,
            lv=lv,
            begin=begin,
            end=end,
            data_src=data_src,
            autype=autype,
            x_range=x_range,
            plot_mean=plot_mean,
        )
        return build_payload(req, use_cache=not refresh)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"生成图表失败: {exc}") from exc


@app.post("/api/chart/cache/clear")
def clear_cache():
    payload_cache.clear()
    return {"ok": True}


@app.get("/api/signals/runs")
def signal_runs(limit: int = Query(20, ge=1, le=100)):
    try:
        return list_signal_runs(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取扫描运行记录失败: {exc}") from exc


@app.get("/api/signals/latest")
def signal_latest(
    run_id: int | None = Query(None, description="扫描运行ID；不传则取最新一次"),
    min_prob: float = Query(0.60, ge=0.0, le=1.0),
    min_quality: float = Query(0.0, ge=0.0, le=1.0, description="最小盈利质量概率"),
    liquidity_pool: str = Query("all", pattern="^(all|top300|top800)$", description="20日日均成交额流动性池过滤"),
    quality_top_pct: float = Query(0.0, ge=0.0, le=0.95, description="盈利质量截面分位阈值，如 0.10 表示仅保留Top10%"),
    max_per_industry: int = Query(0, ge=0, le=20, description="单行业展示/入选上限，0 表示不限"),
    sort_by: str = Query("probability", pattern="^(probability|quality|composite|time)$", description="排序维度"),
    score_min: float | None = Query(None, ge=0.0, le=1.0, description="概率区间下界，点击分布桶时使用"),
    score_max: float | None = Query(None, ge=0.0, le=1.0, description="概率区间上界，点击分布桶时使用"),
    side: str = Query("both", pattern="^(buy|sell|both)$"),
    industry: str = Query("all", description="行业名称；all 表示全部"),
    concept: str = Query("all", description="概念板块代码或名称；all 表示全部"),
    start_date: str | None = Query(None, description="信号开始日期，YYYY-MM-DD"),
    end_date: str | None = Query(None, description="信号结束日期，YYYY-MM-DD"),
    limit: int = Query(200, ge=1, le=1000),
):
    try:
        return build_signal_dashboard(
            run_id=run_id,
            min_prob=min_prob,
            min_quality=min_quality,
            liquidity_pool=liquidity_pool,
            quality_top_pct=quality_top_pct,
            max_per_industry=max_per_industry,
            sort_by=sort_by,
            score_min=score_min,
            score_max=score_max,
            side=side,
            industry=industry,
            concept=concept,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取模型信号失败: {exc}") from exc


@app.get("/api/sequence/runs")
def sequence_runs(limit: int = Query(20, ge=1, le=100)):
    try:
        return list_sequence_runs(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取 BSP 序列扫描批次失败: {exc}") from exc


@app.get("/api/sequence/latest")
def sequence_latest(
    run_id: int | None = Query(None, description="扫描运行ID；不传则取最新一次"),
    industry: str = Query("all", description="行业名称；all 表示全部"),
    concept: str = Query("all", description="概念板块代码或名称；all 表示全部"),
    start_date: str | None = Query(None, description="信号开始日期，YYYY-MM-DD"),
    end_date: str | None = Query(None, description="信号结束日期，YYYY-MM-DD"),
    limit: int = Query(200, ge=1, le=1000),
):
    try:
        return build_sequence_dashboard(
            run_id=run_id,
            industry=industry,
            concept=concept,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取 BSP 序列扫描结果失败: {exc}") from exc


@app.get("/api/paper/dashboard")
def paper_dashboard(
    account_id: str | None = Query(None, description="模拟盘账户ID，不传则默认首个账户"),
):
    try:
        return build_paper_dashboard(account_id=account_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取模拟盘看板失败: {exc}") from exc


@app.post("/api/paper/step")
def paper_step(payload: dict | None = Body(default=None)):
    try:
        body = payload or {}
        acc_id = body.get("account_id")
        ingest = bool(body.get("ingest_signals", True))
        results = step_all_paper_accounts(account_id=acc_id, ingest_signals=ingest)
        return {"ok": True, "results": results}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"推进模拟盘失败: {exc}") from exc


@app.post("/api/paper/orders/{order_id}/fill")
def paper_order_fill(order_id: int, payload: dict = Body(...)):
    try:
        fill_price = float(payload["fill_price"])
        shares = float(payload["shares"]) if payload.get("shares") not in (None, "") else None
        fill_time = str(payload.get("fill_time") or "").strip() or None
        res = record_manual_fill(order_id, fill_price=fill_price, shares=shares, fill_time=fill_time)
        return {"ok": True, **res}
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"录入成交失败: {exc}") from exc


@app.post("/api/paper/orders/{order_id}/skip")
def paper_order_skip(order_id: int, payload: dict | None = Body(default=None)):
    try:
        reason = str((payload or {}).get("reason") or "人工跳过")
        res = skip_paper_order(order_id, reason=reason)
        return {"ok": True, **res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"跳过挂单失败: {exc}") from exc


@app.post("/api/paper/positions/{position_id}/close")
def paper_position_close(position_id: int, payload: dict = Body(...)):
    try:
        exit_price = float(payload["exit_price"])
        exit_time = str(payload.get("exit_time") or "").strip() or None
        exit_reason = str(payload.get("exit_reason") or "manual_close")
        res = close_paper_position(
            position_id,
            exit_price=exit_price,
            exit_time=exit_time,
            exit_reason=exit_reason,
        )
        return {"ok": True, **res}
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"平仓失败: {exc}") from exc


@app.get("/api/etf-paper/dashboard")
def etf_paper_dashboard(
    account_id: str | None = Query(None, description="ETF 模拟盘账户ID，不传则默认首个账户"),
):
    try:
        return build_etf_paper_dashboard(account_id=account_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取 ETF 轮动模拟盘看板失败: {exc}") from exc


@app.post("/api/etf-paper/step")
def etf_paper_step(payload: dict | None = Body(default=None)):
    try:
        body = payload or {}
        acc_id = body.get("account_id")
        start_date = body.get("start_date")
        bootstrap_days = int(body.get("bootstrap_days") or 20)
        results = step_all_etf_paper_accounts(
            account_id=acc_id,
            start_date=start_date,
            default_bootstrap_days=bootstrap_days,
        )
        return {"ok": True, "results": results}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"推进 ETF 模拟盘失败: {exc}") from exc


@app.get("/api/allweather-paper/dashboard")
def allweather_paper_dashboard(
    account_id: str | None = Query(None, description="跨资产全天候模拟盘账户ID，不传则默认首个账户"),
):
    try:
        return build_aw_paper_dashboard(account_id=account_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取全天候模拟盘看板失败: {exc}") from exc


@app.post("/api/allweather-paper/step")
def allweather_paper_step(payload: dict | None = Body(default=None)):
    try:
        body = payload or {}
        acc_id = body.get("account_id")
        start_date = body.get("start_date")
        bootstrap_days = int(body.get("bootstrap_days") or 60)
        # Keep underlying A-share 5-Tranche sleeve in sync so look-through ETF holdings stay fresh
        step_all_etf_paper_accounts(account_id="etf_multimom_invvol_5t")
        results = step_all_aw_paper_accounts(
            account_id=acc_id,
            start_date=start_date,
            default_bootstrap_days=bootstrap_days,
        )
        return {"ok": True, "results": results}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"推进全天候模拟盘失败: {exc}") from exc
