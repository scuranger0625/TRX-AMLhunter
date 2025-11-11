# lp_rounding_module.py
import polars as pl
import numpy as np
import math
import random
import pulp
from collections import defaultdict, deque


def _normalize_columns(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    # 對指定欄位做 min-max 正規化；常數欄位給 0.0
    out = df.clone()
    for col in cols:
        cmin, cmax = out[col].min(), out[col].max()
        if (cmax - cmin) and float(cmax - cmin) > 1e-9:
            out = out.with_columns(((pl.col(col) - cmin) / (cmax - cmin)).alias(f"{col}_norm"))
        else:
            out = out.with_columns(pl.lit(0.0).alias(f"{col}_norm"))
    return out

def _post_bfs_khop(df_sel: pl.DataFrame, root: str, max_depth: int) -> pl.DataFrame:
    # 針對已選中邊（selected=1），做 k-hop BFS，僅保留 root → … → v、距離 ≤ k 的邊
    if max_depth is None or max_depth <= 0:
        return df_sel  # 不限制 k-hop

    # 建圖：u -> [v...]
    adj = defaultdict(list)
    for u, v in df_sel.select("u", "v").iter_rows():
        adj[u].append(v)

    # BFS 取得每個節點的距離（hop 數）
    dist = {root: 0}
    q = deque([root])
    while q:
        u = q.popleft()
        if dist[u] >= max_depth:
            continue
        for v in adj.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)

    # 僅保留距離定義良好的邊，且 dist[u] < dist[v]、dist[u] < k
    mask = []
    for u, v in df_sel.select("u", "v").iter_rows():
        du, dv = dist.get(u, None), dist.get(v, None)
        ok = (du is not None) and (dv is not None) and (du < dv) and (du < max_depth)
        mask.append(ok)

    return df_sel.with_columns(pl.Series("keep_khop", mask)).filter(pl.col("keep_khop") == True).drop("keep_khop")

def lp_rounding_selection(
    edges: pl.DataFrame,
    weight_cols: list[str] = ["amount"],      # 權重欄位（會做 min-max 後線性組合）
    weight_ratio: list[float] = [1.0],        # 權重比例（與 weight_cols 對應）
    fanout_limit: int = 10,                   # 每個 u 最多可選幾條（扇出上限）
    global_budget: int = 50000,               # 全域可選邊數上限
    epsilon: float = 0.25,                    # Chernoff 顯示用
    seed: int = 42,                           # 隨機種子（便於重現）
    root_addr: str | None = None,             # 指定根節點；若提供，k-hop 會以此為起點
    max_depth: int | None = None,             # k-hop 深度；None 或 <=0 表示不限制層數
) -> pl.DataFrame:
    """
    LP + Randomized Rounding 選邊演算法（支援 k-hop 過濾）
    -------------------------------------------------------
    輸入邊表需至少包含：u, v, 以及 weight_cols 中的欄位（如 amount）。

    流程：
      1) 權重正規化與線性組合 → w
      2) 建立 LP：max Σ w_e * x_e
         s.t.  ∀u Σ x_e(u,*) ≤ fanout_limit
               Σ_e x_e ≤ global_budget
         x_e ∈ [0,1]
      3) 求解 LP 得分數解 x*
      4) 隨機化取整：X_e ~ Bernoulli(x*_e)
      5) 若 root_addr 與 max_depth 指定 → 對 selected=1 的邊做 k-hop BFS 過濾
      6) 回傳包含 x_star / selected 的 DataFrame
    """
    random.seed(seed)
    np.random.seed(seed)

    # --- 1) 權重正規化 + 線性組合 ---
    df = _normalize_columns(edges, weight_cols)
    w_expr = sum(r * pl.col(f"{c}_norm") for c, r in zip(weight_cols, weight_ratio))
    df = df.with_columns(w_expr.alias("w"))

    # --- 2) LP 模型 ---
    n_edges = df.height
    u_list = df["u"].to_list()
    w_list = df["w"].to_list()

    prob = pulp.LpProblem("Subgraph_Selection", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", range(n_edges), 0, 1)  # 連續鬆弛

    # 目標：最大化權重和
    prob += pulp.lpSum([w_list[i] * x[i] for i in range(n_edges)])

    # (a) 每個 u 的扇出上限
    group_by_u = defaultdict(list)
    for i, u in enumerate(u_list):
        group_by_u[u].append(i)
    for u, idxs in group_by_u.items():
        prob += pulp.lpSum([x[i] for i in idxs]) <= fanout_limit

    # (b) 全域預算上限
    prob += pulp.lpSum([x[i] for i in range(n_edges)]) <= global_budget

    # --- 3) 求解 LP ---
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    x_star = np.array([x[i].value() if x[i].value() is not None else 0.0 for i in range(n_edges)])
    df = df.with_columns(pl.Series("x_star", x_star))

    # --- 4) 隨機化取整 ---
    rnd = np.random.default_rng(seed)
    selected = rnd.binomial(1, x_star)
    df = df.with_columns(pl.Series("selected", selected))

    # --- 5) 可選：k-hop 過濾（只保留 root 可達、且距離 ≤ k 的邊）---
    if root_addr is not None and max_depth is not None and max_depth > 0:
        df_sel = df.filter(pl.col("selected") == 1)
        df_sel_k = _post_bfs_khop(df_sel, root_addr, max_depth)
        # 將沒通過 k-hop 的邊標 0
        bad_ids = set(map(tuple, df_sel.select("u", "v").to_numpy())) - set(map(tuple, df_sel_k.select("u", "v").to_numpy()))
        if bad_ids:
            # 建立一個布林遮罩：不在保留集合的 → selected = 0
            keep_mask = []
            sel_pairs = set(map(tuple, df_sel_k.select("u", "v").to_numpy()))
            for u, v in df.select("u", "v").iter_rows():
                keep_mask.append((u, v) in sel_pairs)
            df = df.with_columns(pl.Series("keep_khop", keep_mask))
            df = df.with_columns(pl.when(pl.col("keep_khop")).then(pl.col("selected")).otherwise(pl.lit(0)).alias("selected")).drop("keep_khop")

    # --- 6) Chernoff Bound（顯示用）---
    bound_prob = math.exp(- (epsilon ** 2) * fanout_limit / 3)
    print(f"[Chernoff] 理論上單節點超標機率 ≤ {bound_prob:.4f}")

    return df

# === 加在檔案尾端：多層選擇的輔助解 LP ===
def _solve_lp_for_subset(df_sub: pl.DataFrame,
                         fanout_limit: int,
                         global_budget: int,
                         seed: int = 42) -> pl.DataFrame:
    """
    # 對「子圖中的候選邊」跑一次 LP + 隨機化取整
    # 輸入 df_sub 需至少含 [u, v, w] 權重欄位
    """
    random.seed(seed); np.random.seed(seed)

    n_edges = df_sub.height
    if n_edges == 0:
        return df_sub.with_columns([
            pl.lit(0.0).alias("x_star"),
            pl.lit(0).alias("selected")
        ])

    u_list = df_sub["u"].to_list()
    w_list = df_sub["w"].to_list()

    prob = pulp.LpProblem("Hop_Selection", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", range(n_edges), 0, 1)

    # 目標：最大化權重和
    prob += pulp.lpSum([w_list[i] * x[i] for i in range(n_edges)])

    # (a) 每個 u 的扇出上限
    group_by_u = defaultdict(list)
    for i, u in enumerate(u_list):
        group_by_u[u].append(i)
    for u, idxs in group_by_u.items():
        prob += pulp.lpSum([x[i] for i in idxs]) <= fanout_limit

    # (b) 該層的全域預算上限
    prob += pulp.lpSum([x[i] for i in range(n_edges)]) <= global_budget

    # 求解
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    x_star = np.array([x[i].value() if x[i].value() is not None else 0.0 for i in range(n_edges)])

    # 隨機化取整
    rnd = np.random.default_rng(seed)
    selected = rnd.binomial(1, x_star)

    return df_sub.with_columns([
        pl.Series("x_star", x_star),
        pl.Series("selected", selected)
    ])


# === 加在檔案尾端：多層 k-hop LP + rounding 主函式 ===
def lp_rounding_multihop_selection(
    edges: pl.DataFrame,
    root_addr: str,                 # 起點（或終點，視 direction 而定）
    K: int = 3,                     # 要展開的最大 hop 數
    direction: str = "out",         # "out": 往外流；"in": 往內匯
    weight_cols: list[str] = ["amount"],
    weight_ratio: list[float] = [1.0],
    fanout_limit: int = 5,          # 每節點每層的扇出上限
    budget_per_hop: int = 3000,     # 每層可選邊上限
    budget_total: int = 5000,       # 全部可選邊上限
    depth_decay: float = 0.85,       # 距離折減（越遠權重越小）
    epsilon: float = 0.25,          # 顯示 Chernoff 用
    seed: int = 42
) -> pl.DataFrame:
    """
    逐層（k-hop）地在 frontier 上執行 LP + Randomized Rounding。
    回傳所有層合併的結果，含欄位：u, v, w, hop, x_star, selected
    """
    assert direction in ("out", "in")

    # 1) 權重正規化 + 基礎權重
    df = _normalize_columns(edges, weight_cols)
    w_expr = sum(r * pl.col(f"{c}_norm") for c, r in zip(weight_cols, weight_ratio))
    df = df.with_columns(w_expr.alias("w_base"))

    # 2) 逐層展開
    frontier = {root_addr}
    used_total = 0
    results = []

    for hop in range(1, K + 1):
        if used_total >= budget_total or not frontier:
            break

        # 只挑「由 frontier 節點產生的邊」當作本層候選
        if direction == "out":
            df_sub = df.filter(pl.col("u").is_in(frontier))
        else:
            df_sub = df.filter(pl.col("v").is_in(frontier))

        if df_sub.is_empty():
            break

        # 距離折減：越遠層 w 越小，避免遠層噪音主宰
        df_sub = df_sub.with_columns(
            (pl.col("w_base") * (depth_decay ** (hop - 1))).alias("w")
        )

        # 本層預算受總預算剩餘量限制
        remain = max(0, budget_total - used_total)
        this_budget = min(budget_per_hop, remain)
        if this_budget == 0:
            break

        # 在該層候選上跑 LP + rounding
        solved = _solve_lp_for_subset(
            df_sub, fanout_limit=fanout_limit,
            global_budget=this_budget, seed=seed
        ).with_columns(pl.lit(hop).alias("hop"))

        results.append(solved)

        # 更新 frontier：把「被選中的邊」的另一端當作下一層起點
        # --- 放寬 frontier 選取邏輯：包含整層所有 v（不只 selected==1） ---
        if direction == "out":
            frontier = set(solved["v"].unique().to_list())
        else:
            frontier = set(solved["u"].unique().to_list())

        used_total += int(solved["selected"].sum())

    if not results:
        # 回空表（欄位齊全）
        return pl.DataFrame(schema={
            "u": pl.Utf8, "v": pl.Utf8, "w": pl.Float64,
            "hop": pl.Int64, "x_star": pl.Float64, "selected": pl.Int64
        })

    out = pl.concat(results, how="vertical")

    # 若同一條邊跨層重複（理論上少見），保留最靠近 root 的那層
    out = (out.sort(["u", "v", "hop"])
              .unique(subset=["u", "v"], keep="first"))

    # 顯示 Chernoff（與單層相同結論，但這裡理解成「每層、每節點」的上界直覺）
    bound_prob = math.exp(- (epsilon ** 2) * fanout_limit / 3)
    print(f"[Chernoff] 每層單節點超標機率上界 ≲ {bound_prob:.4f}（fanout={fanout_limit}, ε={epsilon}）")

    return out
