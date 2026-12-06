# 架构与核心设计 · live_room_rerank — 直播带货流精排与品类打散开播时效重排

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| `position_ips_debiaser` | 首屏位置曝光偏置 IPS/SNIPS 逆倾向加权纠偏与多通道分位数校准 | `src/live_room_rerank/position_ips_debiaser/contracts.py` `src/live_room_rerank/position_ips_debiaser/ips_calibrator.py` `src/live_room_rerank/position_ips_debiaser/service.py` | `tests/test_position_ips_debiaser.py` |
| `gmv_watch_ranker` | 点击/停留/下单多目标精排融合（LogSumExp/Softmax 稳定缩放、Welford 标准化、单条与拼批不变性） | `src/live_room_rerank/gmv_watch_ranker/contracts.py` `src/live_room_rerank/gmv_watch_ranker/fusion_scorer.py` `src/live_room_rerank/gmv_watch_ranker/service.py` | `tests/test_gmv_watch_ranker.py` |
| `stream_freshness_decay` | 开播时长半衰期指数衰减曲线、成交动量防未来时间穿越过滤与 SQLite WAL 时效 epoch 持久化 | `src/live_room_rerank/stream_freshness_decay/contracts.py` `src/live_room_rerank/stream_freshness_decay/half_life_engine.py` `src/live_room_rerank/stream_freshness_decay/service.py` | `tests/test_stream_freshness_decay.py` |
| `host_window_limiter` | 主播滑动曝光窗频控状态管理、冷却过滤与半开时段 `[start, end)` 严格归属校验 | `src/live_room_rerank/host_window_limiter/contracts.py` `src/live_room_rerank/host_window_limiter/exposure_guard.py` `src/live_room_rerank/host_window_limiter/service.py` | `tests/test_host_window_limiter.py` |
| `category_dpp_reranker` | 品类滑动窗多样性打散重排（贪心类 DPP 边际增益）与空正样本安全排序指标计算 | `src/live_room_rerank/category_dpp_reranker/contracts.py` `src/live_room_rerank/category_dpp_reranker/slate_optimizer.py` `src/live_room_rerank/category_dpp_reranker/service.py` | `tests/test_category_dpp_reranker.py` |
| `newcomer_slot_booster` | 冷启新主播坑位保量配额最大余额法守恒分配、候选提权与 SQLite WAL 事务配额扣减 | `src/live_room_rerank/newcomer_slot_booster/contracts.py` `src/live_room_rerank/newcomer_slot_booster/quota_allocator.py` `src/live_room_rerank/newcomer_slot_booster/service.py` | `tests/test_newcomer_slot_booster.py` |
| `live_slate_ledger` | 跨模块直播流终排编排、坑位与配额守恒对账、SHA-256 审计回放与原子 JSON 导出 | `src/live_room_rerank/live_slate_ledger/contracts.py` `src/live_room_rerank/live_slate_ledger/audit_reconciler.py` `src/live_room_rerank/live_slate_ledger/service.py` | `tests/test_live_slate_ledger.py` |
| `ops_console`（别名 `ops`） | 运营盘两个入口编排：直播中新人保量预算缩减口径与逐档守恒回执（已耗封底/严格拒绝、计划版本 CAS）、主播频控回执（迟到/未来曝光剔除、各档分配守恒） | `src/live_room_rerank/ops_console/contracts.py` `src/live_room_rerank/ops_console/service.py` `src/live_room_rerank/newcomer_slot_booster/reduction.py` `src/live_room_rerank/host_window_limiter/frequency_receipt.py` | `tests/test_ops_budget_reduction.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | M4 `host_window_limiter`：滑动曝光窗与对齐时段边界采用闭区间会导致端点事件重复计数或遗漏；严格采用半开区间 `[window_start, window_end)` 判定归属 | `src/live_room_rerank/host_window_limiter/exposure_guard.py:19` | `tests/test_host_window_limiter.py::TestHostWindowLimiter::test_half_open_window_start_inclusive_and_end_exclusive` |
| INV-02 | M6 `newcomer_slot_booster`：新主播保量坑位按浮点比例直接四舍五入易产生总额漂移；使用基于 `Decimal` 的最大余额法（Hamilton）分配并校验总和守恒 | `src/live_room_rerank/newcomer_slot_booster/quota_allocator.py:24` | `tests/test_newcomer_slot_booster.py::TestNewcomerSlotBooster::test_largest_remainder_exact_conservation_with_equal_fractional_weights` |
| INV-03 | M2 `gmv_watch_ranker`：极端 logit（如 `±400`）直接计算 `exp` 触发浮点溢出或 `NaN`；实现最大值平移 LogSumExp、稳定 Softmax 与分段安全 Sigmoid | `src/live_room_rerank/gmv_watch_ranker/fusion_scorer.py:29` | `tests/test_gmv_watch_ranker.py::TestGmvWatchRanker::test_extreme_logits_logsumexp_softmax_sigmoid_no_overflow` |
| INV-04 | M2 `gmv_watch_ranker`：大偏置特征（`1e9 + delta`）常规方差出现灾难性抵消、常数列标准化触发除零；采用单遍 Welford 递推与零方差安全置零 | `src/live_room_rerank/gmv_watch_ranker/fusion_scorer.py:64` | `tests/test_gmv_watch_ranker.py::TestGmvWatchRanker::test_welford_large_offset_avoids_catastrophic_cancellation` |
| INV-05 | M3 `stream_freshness_decay`：开播动量统计若未按请求时间 `request_ts` 截断将引入未来成交或未来开播时间穿越；严格过滤 `event_ts > request_ts` 并记录泄漏审计 | `src/live_room_rerank/stream_freshness_decay/half_life_engine.py:52` | `tests/test_stream_freshness_decay.py::TestStreamFreshnessDecay::test_future_deal_events_are_strictly_blocked` |
| INV-06 | M5 `category_dpp_reranker`：全零正样本或空候选池计算 NDCG/Recall/MAP 时 `IDCG=0` 引发除零或 `NaN`；显式返回 `0.0` 并输出 `has_positive_labels=False` 标志 | `src/live_room_rerank/category_dpp_reranker/slate_optimizer.py:77` | `tests/test_category_dpp_reranker.py::TestCategoryDppReranker::test_all_zero_positive_labels_metrics_safe_without_zero_division` |
| INV-07 | M1 `position_ips_debiaser`：深坑位极小或缺失倾向值导致 IPS 逆倾向权重方差爆炸，且多通道打分尺度偏移；执行倾向截断、权重上限裁剪与通道分位数校准 | `src/live_room_rerank/position_ips_debiaser/ips_calibrator.py:37` | `tests/test_position_ips_debiaser.py::TestPositionIpsDebiaser::test_propensity_clipping_blocks_weight_explosion` |
| INV-08 | M2 `gmv_watch_ranker`：批内统计泄漏或 padding 槽位参与计算会导致 `batch=1` 与拼批 `batch=6` 得分不一致；采用固定参考统计量与显式掩码剔除 padding 保证零偏差 | `src/live_room_rerank/gmv_watch_ranker/fusion_scorer.py:136` | `tests/test_gmv_watch_ranker.py::TestGmvWatchRanker::test_single_vs_padded_batch_invariance` |
| INV-09 | 运营盘计划缩减：缩减后各档必须满足 `allocated=consumed+remaining` 且 `remaining>=0`，已耗为硬封底；目标低于已耗合计时默认按已耗封底生效（生效总额=已耗合计、余量清零），也可严格拒绝；逐档结果与依据写入 SHA-256 守恒回执并持久化工单 | `src/live_room_rerank/newcomer_slot_booster/reduction.py` | `tests/test_ops_budget_reduction.py::TestReductionCaliberAndConservation::test_target_below_consumed_default_floor_clamps_to_consumed_and_stops_spend` |
| INV-10 | 运营盘并发改写：同一计划的过时 `expected_version` 提交不得覆盖更新版本；`quota_plan_revisions` 锚点 + `BEGIN IMMEDIATE` + 条件更新 CAS，冲突回滚并返回 409 | `src/live_room_rerank/core/slate_store_db.py` `apply_quota_reduction_cas` | `tests/test_ops_budget_reduction.py::TestOptimisticConcurrency::test_concurrent_same_version_rewrites_on_file_db_exactly_one_wins` |
| INV-11 | 运营盘主播频控：迟到且晚于请求时刻（`exposed_ts>request_ts` 或 `arrived_ts>request_ts`）的曝光记录不得计入频控；逐条准入分类并保证记录/决策/各档三层守恒 | `src/live_room_rerank/host_window_limiter/exposure_guard.py` `classify_exposure_record` | `tests/test_ops_budget_reduction.py::TestHostFrequencyTemporalGuardAndReceipt::test_future_dated_and_late_records_are_excluded_from_frequency` |
