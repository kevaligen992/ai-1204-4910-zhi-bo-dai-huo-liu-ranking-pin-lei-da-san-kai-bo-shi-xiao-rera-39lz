# 运营盘直播中新人保量预算缩减 · 口径与守恒核验规范（Ops Console）

> 适用入口：运营盘「计划入口」（M6 `newcomer_slot_booster` 计划缩减）与「主播频控入口」（M4 `host_window_limiter` 频控核验）。
> 实现：`src/live_room_rerank/ops_console/`（编排门面）、`newcomer_slot_booster/reduction.py`（缩减口径与回执）、`host_window_limiter/frequency_receipt.py`（频控回执）、`core/slate_store_db.py`（CAS 事务与回执表）。
> 回归：`tests/test_ops_budget_reduction.py`（20 个用例，含真实多线程 CAS）。

## 1. 业务问题与系统裁定

直播进行中需要紧急收缩新人保量预算。缩减指令给出目标总额 `T`（或缩减量 `reduce_by`），而各档（`bucket_key`，如 `tier_seed/tier_growth/tier_local`）已有已耗额度 `c_i`。存在两个极端选项：

- **直接拒绝**（`T < Σc_i` 即报错不落库）：账面始终清楚，但紧急止损被挡——已分配余量仍可继续被扣减；
- **按已耗额度封底生效**（新分配不得低于已耗）：能立即回收余量止损，但强制各档 `new_alloc_i ≥ c_i` 会改变原权重配比。

系统因此定下**显式、可审计、可切换**的缩减口径（默认采用第二条以保证紧急止损可用，同时保留第一条供非紧急复核）：

### 1.1 不变式（任何口径下都必须成立）

对每个档位 `i`：

```
allocated_after_i == consumed_after_i + remaining_after_i
remaining_after_i >= 0
allocated_after_i >= consumed_after_i          # 已耗是会计硬封底，禁止倒挂
```

全局：

```
Σ allocated_after_i == effective_target_total
Σ allocated_after_i == Σ consumed_after_i + Σ remaining_after_i
```

已耗 `consumed_slots` 在缩减过程中**不变**（缩减只改写分配与余量，不回冲已发生的保量消耗）。

### 1.2 口径 A：`floor_at_consumed`（默认，已耗封底生效 · 紧急止损优先）

1. 读取计划全部档位行与计划级版本锚点 `version_before`；先校验既有账本自身守恒，若已倒挂则拒绝操作。
2. 解析目标：`T = target_total`，或 `T = 当前总分配 A − reduce_by`（`0 ≤ reduce_by ≤ A`）。
3. 计算已耗封底合计 `C = Σ c_i`。
4. 分支：
   - **`T ≥ C`（常规缩减）**：先锁定各档已耗封底 `lower_i = c_i`；把可自由分配的余量 `T − C` 按各档**原权重**（请求携带的档位 `weight`；缺省取当前分配占比；再缺省等权）用 **Decimal 最大余额法（Hamilton）** 整数分配，余数排序键 `(-remainder, -weight, bucket_key)` 保证确定性；分配全程受 `max_slots` 上限约束（Hamilton 取整地板与余数补发都钳制到 `cap − lower` 的可用容量；容量不足直接 `ValueError`，不产生漂移总额）。结果严格 `Σ new_alloc = T`。
   - **`T < C`（目标低于已耗）**：原始目标在无倒挂约束下不可行。口径裁定为**封底生效**：`effective_target_total = C`，各档 `new_alloc_i = c_i`、`remaining_after_i = 0`。含义是：目标虽然写得比已耗还低，但系统不可能抹掉已耗；于是把生效总额抬到已耗封底，**立即把全部未耗余量清零**，后续该计划各档无法再透支扣减（止损达成）。回执标记 `basis.floor_triggered=true`、规则码 `TARGET_BELOW_CONSUMED_FLOOR_APPLIED`，并逐档给出：请求纯比例份额 `requested_allocated`、封底后分配、前后配比 `ratio_before/ratio_after`、最大配比漂移 `max_ratio_shift`、`consumed_floor_binding`。
5. 在单个 SQLite WAL 事务内完成 CAS 校验、全部档位行改写、计划版本锚点推进与缩减工单/回执落库；事务内 `BEGIN IMMEDIATE` 持写锁。
6. 落库后回读账本，逐档比对回执数值与 `quota_version`，不一致即视为失败。

### 1.3 口径 B：`reject_below_consumed`（严格拒绝 · 账面保守）

当 `T < C` 时不做任何改写：构造 `status="rejected"` 的守恒回执（after 状态等于 before，`allocation_delta` 全为 0，`rejected_without_rewrite=true`），服务层抛出 `ReductionTargetBelowConsumedError`（异常携带回执）；HTTP 映射为 `422` 并在响应体返回回执；CLI 返回退出码 `4` 与错误信封。`dry_run=true` 时只返回该拒绝回执而不抛错、不落库。`T ≥ C` 时行为与口径 A 的常规分支完全一致。

模式可在请求体 `mode` / `policy_mode` 或策略配置 `ops_console.reduction_default_mode` 中选择；未显式指定时默认 `floor_at_consumed`。

## 2. 计划入口回执（`QuotaReductionReceipt`）

`POST /api/v1/ops/plan-reductions`（别名 `POST /api/v1/quota/<plan_id>/reduce`）返回：

- `receipt_id`（内容寻址：`rcpt-plan-<plan>-v<version_after>-<digest10>`）、`entry="plan"`、`receipt_kind="plan_budget_reduction"`、`status ∈ {applied, dry_run, rejected}`；
- `expected_version / version_before / version_after`（计划级乐观锁版本，锚点 = `max(quota_plan_revisions.current_version, MAX(newcomer_quota_ledgers.quota_version))`）；
- `basis`：`policy_mode / policy_label / rule_code / rationale（中文依据）/ ratio_basis / requested_target_total / reduce_by / current_total_allocated / consumed_total / remaining_total_before / effective_target_total / floor_triggered / max_ratio_shift / planning_min_relaxed / rule_notes`；
- `tier_results[]`，每档写清：`bucket_key, weight, min_slots, max_slots, allocated_before, consumed_slots, remaining_before, requested_allocated, allocated_after, consumed_after, remaining_after, allocation_delta, ratio_before, ratio_after, consumed_floor_binding, conservation_ok`；
- `totals_before / totals_after` 与 `conservation_checks`（逐档三元守恒、无负余量、分配不低于已耗、总额等于生效目标、全局三元守恒等）；
- `digest_sha256`：对规范化 JSON（`sort_keys=True, separators=(",",":")`）的 SHA-256。

回执同时持久化到 `quota_budget_reduction_orders`（含完整 `receipt_json`），可经 `GET /api/v1/ops/plan-reductions/<plan_id>` 与服务方法 `list_plan_reduction_orders / get_plan_reduction_order` 审计回放。

## 3. 并发改写：乐观版本 CAS

- 运营端先 `GET /api/v1/quota/<plan_id>`（响应新增 `plan_version`）或从上一张回执取 `version_after`，在缩减请求中带 `expected_version`。
- 服务在读取上下文后先做一次快速比对；落库事务内 `BEGIN IMMEDIATE` 后再次读取权威锚点并比对，版本不符抛 `StalePlanVersionError` → HTTP `409`（`error_code="stale_plan_version"`，带 `expected_version/current_version`），事务回滚，账本与工单表均无写入。
- 对已存在版本锚点的计划，版本推进用条件更新 `UPDATE quota_plan_revisions SET current_version=? WHERE plan_id=? AND current_version=?` 并校验 `rowcount=1`，形成 SQL 级 CAS。
- 顺序过时提交与两个线程基于同一旧版本并发提交（文件库 + WAL）均验证：恰好一个成功、另一个收到冲突，最终账本与唯一工单一致（见 `test_concurrent_same_version_rewrites_on_file_db_exactly_one_wins`）。

## 4. 主播频控入口与迟到/未来曝光守卫

`POST /api/v1/ops/host-frequency/receipt`（别名 `POST /api/v1/host-window/receipt`）接收 `viewer_id、request_ts、candidates（轻量档位主机即可）、exposures（含可选 arrived_ts）、规则覆盖、tier_rules`，返回 `HostFrequencyReceipt`：

- **逐条记录准入分类**（`record_audit[]`），优先级与规则：
  1. `exposed_ts > request_ts` → `excluded_future_after_request`（晚于请求时刻的未来/穿越记录，**不计入频控**）；
  2. `arrived_ts > request_ts` → `excluded_late_arrival_after_request`（请求之后才迟到入库的记录，本次评估不计入）；
  3. `exposed_ts == request_ts` → `excluded_at_request_boundary`（半开窗右端点排他，沿用 M4 `[start,end)`）；
  4. 不在 `[request_ts-window_seconds, request_ts)` → `excluded_outside_window`；
  5. 其余 → `admitted_in_window`；`(host_id, room_id, exposed_ts)` 重复键 → `duplicate_record`。
- 只有 `admitted_in_window` 的时间戳参与各主机的窗口计数与冷却判定；M4 既有 `evaluate_host_window_eligibility` 也接入同一准入函数，并在 `WindowFilterSummary` 新增 `excluded_future_count / excluded_late_count / excluded_record_keys`。
- **记录守恒核验**：`submitted == unique + duplicate` 且 `unique == 各类准入计数之和`；**决策分区守恒**：`候选数 == eligible + blocked_cap + blocked_cooldown`；**各档汇总守恒**：分档候选/合格/拦截计数之和等于全局；半开边界与“无未来/迟到记录被计数”均进入 `conservation_checks`。
- **各档分配结果**（`tier_results[]`）：按候选 `newcomer_tier` 分组，给出 `candidate_count/eligible_count/blocked_cap_count/blocked_cooldown_count/in_window_exposures`，以及频控额度三元口径 `allocated_allowance = Σ 该档每主机窗口上限`、`consumed_exposures = Σ 窗口内计数`、`remaining_allowance = allocated − consumed`（带符号；负值即超帽倒挂，由 `over_cap_host_count` 与拦截决策体现），并附每主机明细 `hosts[]`。`tier_rules` 可按档覆盖 `max_exposures_per_window / cooldown_seconds`（窗口时长全系统统一）。
- 回执内容寻址持久化到 `host_frequency_receipts`（相同请求重复评估幂等），`GET /api/v1/ops/host-frequency/receipts?viewer_id=...` 可查。

## 5. 本地演练

```sh
bash scripts/solo-dev.sh
.venv/bin/python -m pytest -q

# 一键演示：封底止损 + 过时提交被拒 + 严格拒绝口径 + 未来/迟到曝光剔除
PYTHONPATH=src python3 -m live_room_rerank.cli ops-demo

# 频控入口（样例请求含 2 条未来、1 条迟到、1 条重复）
PYTHONPATH=src python3 -m live_room_rerank.cli ops-frequency \
  --input sample_data/ops_host_frequency_request.json

# 计划入口：先播种样例计划并模拟已耗，再按目标 1 缩减（触发封底）
PYTHONPATH=src python3 -m live_room_rerank.cli ops-reduce \
  --db-path /tmp/ops_demo.sqlite3 --seed-sample \
  --seed-usage '{"tier_seed": 1, "tier_growth": 1}' \
  --target-total 1 --request-ts 1764843600

# 用样例请求模板对已存在的库执行（expected_version 需先从 GET /api/v1/quota/<plan_id> 获取）
PYTHONPATH=src python3 -m live_room_rerank.cli ops-reduce \
  --input sample_data/ops_plan_reduction_request.json --db-path data/live_room_rerank.sqlite3
```

HTTP 示例：

```sh
PYTHONPATH=src LIVE_RERANK_PORT=8000 python3 -m live_room_rerank.api
curl -s localhost:8000/api/v1/quota/plan-2026-11-prime
curl -s -X POST localhost:8000/api/v1/ops/plan-reductions \
  -H 'Content-Type: application/json' \
  -d @sample_data/ops_plan_reduction_request.json
curl -s -X POST localhost:8000/api/v1/ops/host-frequency/receipt \
  -H 'Content-Type: application/json' \
  -d @sample_data/ops_host_frequency_request.json
```
