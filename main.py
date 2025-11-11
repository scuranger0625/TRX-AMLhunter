# -*- coding: utf-8 -*-
"""
main.py  —  TRON USDT 多層金流擴展 + LP Randomized Rounding + 視覺化

說明：
- 會從 ROOT 開始，逐層（frontier-driven）向外/向內/雙向擴展到 DEPTH 層，資料源為 TronGrid。
- 擴展到的所有邊整併後，丟入 lp_rounding_multihop_selection 做分層 LP+Rounding。
- 最後輸出每層統計與 NetworkX 圖。

你可以調的重點參數在檔頭「參數設定」區塊。
"""

import time
import requests
import polars as pl
from lp_rounding_module import lp_rounding_multihop_selection
from visualize_trx_graph import plot_networkx


# =============== 參數設定（請按需調整） ===============

ROOT = "TDcQ1MZ6NSJwtY5mdBg3zS8d1ZGPTZML1j"  # 起點地址
DEPTH = 4                 # 要擴展幾層（hop 數）
DIRECTION = "out"         # "out" 往下游；"in" 往上游；"both" 兩邊都抓
MAX_ADDRS_PER_HOP = 20    # 每層最多擴展幾個 frontier 節點（控 API 負載）

# TronGrid API 參數（節流避免 429）
TG_LIMIT = 200            # 每頁筆數
TG_PAGE_SLEEP = 2.5       # 每一頁之間的 sleep 秒數
TG_ADDR_SLEEP = 0.5       # 每抓完一個地址之後的微小 sleep
TG_RETRY_429 = 60         # 429 時暫停秒數

# LP + Rounding 參數
FANOUT = 6                # 每節點每層最多選幾條
BUDGET_TOTAL = 3000       # 全部最多選幾條（全域 budget）
DEPTH_DECAY = 0.85        # 層距離權重衰減（越遠越小）
SEED = 42                 # 隨機種子


# =============== TronGrid 抓 TRC20/USDT 交易 ===============

def fetch_trongrid_trc20(address: str,
                          limit: int = TG_LIMIT,
                          page_sleep: float = TG_PAGE_SLEEP,
                          retry_429_sec: int = TG_RETRY_429) -> list[dict]:
    """
    抓取某地址的所有 TRC20 USDT 交易（含收與出），回傳 list[{'u','v','amount','symbol'}]
    """
    url = f"https://api.trongrid.io/v1/accounts/{address}/transactions/trc20"
    params = {"limit": limit, "order_by": "block_timestamp,desc"}

    all_rows: list[dict] = []
    while True:
        r = requests.get(url, params=params, timeout=20)

        # 429 節流處理
        if r.status_code == 429:
            print(f"⏳ 被 TronGrid 節流，暫停 {retry_429_sec} 秒後重試... ({address})")
            time.sleep(retry_429_sec)
            continue

        if r.status_code != 200:
            print(f"⚠️ TronGrid 回傳錯誤 {r.status_code} for {address}")
            break

        data = r.json()
        txs = data.get("data", [])
        if not txs:
            break

        # 只收 USDT
        for tx in txs:
            info = tx.get("token_info", {}) or {}
            if (info.get("symbol") or "") != "USDT":
                continue
            quant = float(tx.get("value", 0) or 0)
            decimals = int(info.get("decimals", 6) or 6)
            amount = quant / (10 ** decimals)
            u = tx.get("from") or ""
            v = tx.get("to") or ""
            if not u or not v:
                continue
            all_rows.append({"u": u, "v": v, "amount": amount, "symbol": "USDT"})

        # 分頁
        meta = data.get("meta", {}) or {}
        nxt = meta.get("next")
        if not nxt:
            break
        params["fingerprint"] = nxt
        time.sleep(page_sleep)

    print(f"✅ {address} 抓到 {len(all_rows)} 筆 USDT 交易（TronGrid）")
    return all_rows


# =============== 逐層擴展（frontier-driven） ===============

def crawl_by_hop(root_addr: str,
                 max_hops: int,
                 direction: str = DIRECTION,
                 max_addrs_per_hop: int = MAX_ADDRS_PER_HOP) -> list[dict]:
    """
    逐層（0→1→...→max_hops）擴展，實際打 API 取到第 max_hops 層的原始邊。
    direction: 'out' / 'in' / 'both'
    回傳：list[{'u','v','amount','symbol'}]
    """
    assert direction in ("out", "in", "both")

    visited = set([root_addr])    # 已抓過交易的地址，避免重複打 API
    edges_all: list[dict] = []
    frontier = {root_addr}        # 第 0 層：只有 root

    for hop in range(1, max_hops + 1):
        if not frontier:
            print(f"⛳ 已無 frontier，提前結束於 hop={hop-1}")
            break

        print(f"\n=== 取得 hop {hop}（frontier={len(frontier)}）===")
        next_frontier = set()

        # 以上限切片，避免一次打太多地址
        current_layer_nodes = list(frontier)[:max_addrs_per_hop]
        for idx, addr in enumerate(current_layer_nodes, start=1):
            print(f"🔁 抓取 Hop{hop} Node {idx}/{len(current_layer_nodes)}: {addr}")
            tx_rows = fetch_trongrid_trc20(addr)
            edges_all += tx_rows

            # 依方向決定下一層 frontier 的鄰居
            if direction == "out":
                nbrs = [e["v"] for e in tx_rows if e["u"] == addr and e["amount"] > 0]
            elif direction == "in":
                nbrs = [e["u"] for e in tx_rows if e["v"] == addr and e["amount"] > 0]
            else:  # both
                nbrs = [e["v"] for e in tx_rows if e["u"] == addr and e["amount"] > 0] + \
                       [e["u"] for e in tx_rows if e["v"] == addr and e["amount"] > 0]

            for n in nbrs:
                if n not in visited:
                    visited.add(n)
                    next_frontier.add(n)

            # 每抓完一個地址，微小節流
            time.sleep(TG_ADDR_SLEEP)

        print(f"➡️  hop {hop} 結束；下一層 frontier = {len(next_frontier)}")
        frontier = next_frontier

    return edges_all


# =============== 主流程 ===============

if __name__ == "__main__":
    print(f"🔍 逐層抓取，自 {ROOT} 開始，最深 {DEPTH} 層，方向 {DIRECTION} …")
    edges_data = crawl_by_hop(ROOT, DEPTH, direction=DIRECTION, max_addrs_per_hop=MAX_ADDRS_PER_HOP)

    # 整併為 DataFrame（清洗 → 聚合）
    edges = (
        pl.DataFrame(edges_data)
          .with_columns(pl.col("amount").cast(pl.Float64, strict=False).fill_null(0.0))
          .filter((pl.col("u") != pl.col("v")) & (pl.col("amount") > 0))
          .group_by(["u", "v"])
          .agg(pl.col("amount").sum().alias("amount"))
    )
    print(f"\n📊 合併後共 {edges.height} 條有效邊\n")

    # LP + Randomized Rounding（逐層 frontier-driven）
    result = lp_rounding_multihop_selection(
        edges=edges,
        root_addr=ROOT,
        K=DEPTH,                 # ← 分層上限與實際抓取層數一致
        direction=DIRECTION if DIRECTION in ("out", "in") else "out",  # rounding 需要單一方向；both 時預設用 out
        weight_cols=["amount"],
        weight_ratio=[1.0],
        fanout_limit=FANOUT,
        budget_per_hop=max(1, BUDGET_TOTAL // max(1, DEPTH)),
        budget_total=BUDGET_TOTAL,
        depth_decay=DEPTH_DECAY,
        seed=SEED,
    )

    # 每層統計
    summary = (
        result.group_by("hop")
              .agg([pl.len().alias("edge_count"),
                    pl.col("amount").sum().alias("sum_amount")])
              .sort("hop")
    )
    print(summary)

    # 各層 frontier 節點數
    for k in sorted(result["hop"].unique()):
        addrs = result.filter(pl.col("hop") == k)["v"].unique().to_list()
        print(f"Hop {k}: {len(addrs)} nodes")

    # 是否有更深層
    if DEPTH in result["hop"].unique():
        print(f"\n✅ 有 hop {DEPTH}，成功展開到第 {DEPTH} 層。")
    else:
        deepest = int(max(result["hop"])) if result.height else 0
        print(f"\n⚠️ 目前只展開到第 {deepest} 層。")

    # 視覺化（只畫 selected=1 的邊）
    plot_networkx(result.filter(pl.col("selected") == 1))
    print("\n🎉 任務完成！")
