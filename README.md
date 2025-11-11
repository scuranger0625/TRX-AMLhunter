2. 演算法流程（高層）

從 CSV / 交易資料載入並合併（保留 TxHash、timestamp、token）。

以 root address 做 BFS（或多根）展開到 depth=k，收集 candidate edges。

為每條 edge 計算權重 𝑤𝑒（預設：amount 正規化，可擴展為多特徵線性組合）。

建 LP（連續變數 𝑥𝑒∈[0,1]）：
目標：max ∑𝑒𝑤𝑒𝑥𝑒
約束：每個 node 的 outdegree ≤ fanout；總選邊數 ≤ budget；（可加時間順序或 flow 約束）

解 LP → 取得 𝑥\*。以 𝑥\*為機率做獨立 Bernoulli 取樣（可重複 N 次）得到離散 selected。
若需要，用 Chernoff bound 檢查某些約束的超標機率並做修剪（pruning）或重抽樣。
輸出 candidate list（含 x*, selected_freq, metadata, tx hash, timestamp）。

3. 理論保證（重點）

Expectation preservation：取樣後被選邊數 
𝑋=∑𝐼𝑒 的期望為 𝐸[𝑋]=∑𝑥𝑒\*。

Chernoff Bound（上尾）：對獨立 Bernoulli 之和，對任意 𝜖>0Pr[𝑋>(1+𝜖)𝜇]≤exp(−𝜖2𝜇3),

其中 𝜇=𝐸[𝑋]。
-> 代表取整後「選到過多邊」的機率可被控制（直接用於評估 fanout / budget 違規風險）。

實務含義：LP 給出的 𝑥\*可被解釋為「相對重要度/概率」，取整後的結果受 concentration inequalities 保護，不會任意失控。
注意：理論保證是假設獨立 Bernoulli 和已知 
𝜇
μ；實務上若加入複雜互動約束或依賴性抽樣，保證需重新推導或退化。
