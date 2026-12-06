# 契约规范与架构设计（SPEC）

## 1. 系统边界与运行环境

- **运行时**：Python 3.11 纯标准库（无任何第三方依赖，支持 `python:3.11-slim` 跨架构镜像秒级构建）
- **持久化**：SQLite 3 WAL 模式（`PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`）与同目录临时文件 `os.replace` 原子 JSON 导出
- **服务接口**：CLI（`python3 -m live_room_rerank.cli`）与 HTTP JSON API（`python3 -m live_room_rerank.api`，容器端口 `8000`，宿主端口 `18210`）

## 2. 模块依赖 DAG（严格无环）

```
position_ips_debiaser (M1)
        ↓ (contracts)
gmv_watch_ranker (M2)
        ↓ (contracts)
stream_freshness_decay (M3) ──→ core.slate_store_db
        ↓ (contracts)
host_window_limiter (M4)    ──→ core.slate_store_db
        ↓ (contracts)
newcomer_slot_booster (M6)  ──→ core.slate_store_db
        ↓ (contracts)
category_dpp_reranker (M5)
        ↓ (contracts & services)
live_slate_ledger (M7)      ──→ M1..M6 public facades + core.slate_store_db
```

所有跨模块调用仅允许导入目标模块的 `__init__.py`、`contracts.py` 或 `service.py`，禁止访问内部算法引擎文件。

运营盘编排层 `ops_console`（与兼容别名包 `ops`）位于 DAG 顶端，仅通过 M4/M6 的公开 `service.py`/`contracts.py` 与 `core.slate_store_db` 衔接，不被任何领域模块反向依赖；缩减口径引擎实现于 M6 的 `reduction.py`，频控回执实现于 M4 的 `frequency_receipt.py`。

## 3. 核心数据表结构（SQLite WAL）

| 表名 | 所属写入模块 | 主键 / 索引 | 核心字段与状态传播含义 |
| --- | --- | --- | --- |
| `freshness_epochs` | M3 `stream_freshness_decay` | `room_id` | 记录 `stream_start_ts`、`freshness_factor`、`valid_deal_count`、`leaked_future_events` 与递增 `epoch_version` |
| `host_exposure_windows` | M4 `host_window_limiter` | `exposure_id` + `(host_id, viewer_id, exposed_ts)` | 记录 `[window_start_ts, window_end_ts)` 半开窗曝光、`arrived_ts` 到达时刻与 `window_version`，供下一轮请求执行频控和冷却；`exposed_ts > request_ts` 或 `arrived_ts > request_ts` 的记录不参与计数 |
| `newcomer_quota_ledgers` | M6 `newcomer_slot_booster` | `(plan_id, bucket_key)` | 记录 `allocated_slots`、`consumed_slots`、`remaining_slots` 与 `quota_version`，严格保证 `allocated = consumed + remaining`；缩减时每档新分配不得低于已耗封底 |
| `quota_plan_revisions` | 运营盘 `ops_console`/M6 缩减 | `plan_id` | 计划级乐观锁锚点 `current_version`（与账本 `MAX(quota_version)` 取大），CAS 条件更新防止过时缩减覆盖新版本 |
| `quota_budget_reduction_orders` | 运营盘计划入口 | `receipt_id` + `(plan_id, created_at)` | 每次缩减工单的口径模式、请求/生效目标、封底标志、`version_before/after` 与完整守恒回执 JSON |
| `host_frequency_receipts` | 运营盘主播频控入口 | `receipt_id` + `(viewer_id, created_at)` | 频控逐条记录准入审计、各档分配/使用/余量与记录/决策守恒回执 JSON（内容寻址幂等） |
| `slate_commit_records` | M7 `live_slate_ledger` | `slate_id` | 记录跨模块版本号、守恒审计结论 `conservation_passed`、`digest_sha256` 与完整回放 JSON |

## 4. 核心算法规则与守恒不变式

1. **IPS 位置纠偏（M1）**：倾向分数截断于 `[min_propensity, max_propensity]`，逆倾向权重上限 `max_weight_clip`，分通道计算 Kish 有效样本量 `ESS` 与分段线性分位数对齐。
2. **多目标精排稳定与批不变性（M2）**：
   - `stable_sigmoid`、`stable_logsumexp` 与 `stable_softmax` 全部执行最大值平移，支持 `±400` 极端 logit 无溢出。
   - `compute_welford_stats` 采用单遍 Welford 递推计算方差，零方差常量列标准化输出 `0.0`。
   - 单条打分仅依赖自身特征与固定参考统计量，显式剔除 `is_padding=True` 槽位，保证 `batch=1` 与 `padded batch=N` 得分绝对差为 `0.0`。
3. **开播半衰期与防穿越（M3）**：新开播 `warmup_grace_minutes` 内应用平滑预热增益，此后按 `0.5^((age - grace) / half_life)` 指数衰减并受底线 `min_decay_floor` 保护；成交动量事件强制校验 `event_ts <= request_ts`，拒绝任何未来事件。
4. **半开滑动窗频控（M4）**：时间归属统一采用左闭右开 `[window_start, window_end)`，精确右端点不计入前序窗口；同时校验冷却窗口 `[request_ts - cooldown_seconds, request_ts)`。
5. **最大余额法保量配额（M6）**：基于 `Decimal` 精确计算每档理论份额与小数余数，按余数降序补齐整数坑位并尊重上下限约束，事务扣减时禁止透支剩余配额。
6. **品类滑动窗打散与安全指标（M5）**：贪心类 DPP 边际增益在滑动窗上限与禁止相邻同品类约束下选排，并保护新主播剩余保量坑位；无正样本或空候选池时 `NDCG@K / Recall@K / Precision@K / MRR / MAP` 安全返回 `0.0` 并标记 `has_positive_labels=False`。
7. **账本守恒与回放（M7）**：每次落单强制核对 `len(slate) == sum(category_counts)`、单页主播唯一、配额扣减账实一致，并基于规范化 JSON 计算 SHA-256 摘要供事后回放验真。
8. **直播中预算缩减口径（运营盘计划入口，详见 `docs/OPS_BUDGET_REDUCTION.md`）**：每档已耗 `c_i` 为会计硬封底，`new_allocated_i >= c_i` 且 `allocated = consumed + remaining`、`remaining >= 0`，禁止倒挂。目标 `T >= C=Σc_i` 时先锁已耗、再将 `T-C` 按原权重走最大余额法整数分配并受 `max_slots` 约束，总额严格等于 `T`；`T < C` 时默认 `floor_at_consumed` 口径以 `C` 为生效总额封底（各档新分配=已耗、余量清零，立即止损并披露配比漂移），也可选用 `reject_below_consumed` 口径直接拒绝且不落库。所有缩减在单事务内带计划级 `expected_version` CAS（`BEGIN IMMEDIATE` + 版本条件更新），过时提交返回 409 并回滚，绝不覆盖更新版本；每次变更出具含逐档前后分配/已耗/余量与 SHA-256 摘要的守恒回执并持久化工单。
9. **频控时序准入（运营盘主播频控入口，M4 增强）**：计入频控的记录必须落在半开窗 `[request_ts-window_seconds, request_ts)` 内，且不存在迟到入库（`arrived_ts > request_ts`）；`exposed_ts > request_ts` 的未来记录判为 `future_after_request` 剔除，`exposed_ts == request_ts` 按右端点排他判为边界剔除，`arrived_ts > request_ts` 判为 `late_arrival` 剔除，全部在回执中逐条分类计数。回执同时满足记录分区守恒（`submitted == unique + duplicate`、`unique == 各准入类之和`）、决策分区守恒（候选数 == 合格 + cap 拦截 + 冷却拦截）与各档汇总守恒，并按新人档位输出频控额度的分配/已用/余量。

## 5. HTTP API 路由清单

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务存活检查与当前策略版本 |
| `GET` | `/routes` | 返回完整路由清单 |
| `POST` | `/api/v1/rerank` | 执行 M1..M7 完整精排重排并落单 |
| `POST` | `/api/v1/debias/diagnose` | 执行 M1 位置偏置纠偏与通道分位数诊断 |
| `POST` | `/api/v1/rank/invariance` | 校验 M2 单条与拼批打分不变性 |
| `POST` | `/api/v1/quota/preview` | 预览 M6 最大余额法新主播配额分配 |
| `GET` | `/api/v1/quota/<plan_id>` | 查询已持久化的新主播配额账本（含计划级 `plan_version`） |
| `POST` | `/api/v1/ops/plan-reductions` | 运营盘计划入口：直播中缩减保量预算，返回逐档守恒核验回执；`expected_version` 过期返回 409，严格口径目标低于已耗返回 422 |
| `POST` | `/api/v1/ops/plan-reductions/preview` | 计划缩减 dry-run，返回将生效的回执但不落库 |
| `GET` | `/api/v1/ops/plan-reductions/<plan_id>` | 列出某计划的缩减工单与回执审计 trail |
| `POST` | `/api/v1/ops/host-frequency/receipt` | 运营盘主播频控入口：频控核验回执，剔除晚于请求时刻/迟到的曝光并输出各档分配结果 |
| `GET` | `/api/v1/ops/host-frequency/receipts` | 按 `viewer_id` 列出已持久化的频控回执 |
| `POST` | `/api/v1/quota/<plan_id>/reduce` | 计划入口别名，等价于 `/api/v1/ops/plan-reductions`（plan_id 取路径） |
| `POST` | `/api/v1/host-window/receipt` | 主播频控入口别名，等价于 `/api/v1/ops/host-frequency/receipt` |
| `GET` | `/api/v1/ledger` | 列出最近落单的直播流终排记录 |
| `GET` | `/api/v1/ledger/<slate_id>` | 查看单条落单详情 |
| `POST` | `/api/v1/ledger/<slate_id>/replay` | 回放并验证 SHA-256 摘要与配额守恒 |
