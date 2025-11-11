# visualize_trx_graph.py
import polars as pl
import networkx as nx
import matplotlib.pyplot as plt


def plot_networkx(result: pl.DataFrame):
    """以 NetworkX 畫出按 hop 分層的 TRON 金流圖（支援中繼節點高亮）"""

    # === 僅取 selected=1 的邊 ===
    selected_edges = result.filter(pl.col("selected") == 1)
    edges_list = [
        (row["u"], row["v"], row["amount"], row["hop"])
        for row in selected_edges.iter_rows(named=True)
    ]

    if not edges_list:
        print("⚠️ 無選中邊可視覺化。")
        return

    # === 建圖 ===
    G = nx.DiGraph()
    for u, v, w, h in edges_list:
        G.add_edge(u, v, weight=w, hop=h)

    # === 計算每個節點的 hop 值 ===
    node_hop = {}
    for _, v, _, hop in edges_list:
        node_hop[v] = hop
    for u, _, _, hop in edges_list:
        node_hop.setdefault(u, hop - 1)

    max_h = max(node_hop.values()) if node_hop else 1

    # === 分層座標計算（左右展開） ===
    x_spacing = 8   # 每層水平距離
    y_spacing = 1   # 垂直間距

    # 把節點依 hop 群組
    layers = {}
    for n, h in node_hop.items():
        layers.setdefault(h, []).append(n)

    pos = {}
    for h, nodes in layers.items():
        for i, node in enumerate(nodes):
            pos[node] = ((max_h - h) * x_spacing, -i * y_spacing)

    # === 顏色分層：root=藍、hop1=橘、hop2=紅、其餘灰 ===
    hop_colors = []
    for n in G.nodes():
        h = node_hop.get(n, 0)
        if h <= 0:
            hop_colors.append("royalblue")   # root
        elif h == 1:
            hop_colors.append("orange")      # 第一層
        elif h == 2:
            hop_colors.append("red")         # 第二層（中繼重點）
        else:
            hop_colors.append("lightgray")   # 其餘層

    # === 邊粗度：依交易金額比例 ===
    max_w = max(nx.get_edge_attributes(G, "weight").values())
    weights = [
        (G[u][v]["weight"] / max_w) * 3 for u, v in G.edges()
    ]

    # === 繪圖 ===
    plt.figure(figsize=(18, 10))
    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=600,
        node_color=hop_colors,
        font_size=7,
        edge_color="gray",
        width=weights,
        arrows=True,
        alpha=0.85,
    )

    plt.title("TRON Cash Flow (LP + Randomized Rounding, layered by hop)", fontsize=15)
    plt.axis("off")
    plt.tight_layout()
    plt.show()
