> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# live_room_rerank — 直播带货流精排与品类打散开播时效重排

面向直播电商推荐流的纯 Python 3.11 标准库后端引擎（零第三方依赖），涵盖首屏位置偏置 IPS 纠偏、点击/停留/成交多目标精排、开播时长半衰期衰减、主播滑动曝光窗频控、冷启新主播坑位配额保量、品类滑动窗类 DPP 多样性重排以及终排落单对账审计。

## 核心业务流与跨模块状态传播

```
M1 position_ips_debiaser  (IPS 逆倾向加权 + 多通道分位数校准)
        ↓
M2 gmv_watch_ranker       (LogSumExp/Softmax 稳定多目标融合 + Welford 标准化 + Batch 不变性)
        ↓
M3 stream_freshness_decay (开播半衰期衰减 + 防未来成交穿越过滤 → 写入 SQLite WAL freshness_epochs)
        ↓
M4 host_window_limiter    (半开区间 [start, end) 滑动频控与冷却过滤 ←→ SQLite WAL host_exposure_windows)
        ↓
M6 newcomer_slot_booster  (最大余额法守恒分配新主播保量配额 ←→ SQLite WAL newcomer_quota_ledgers)
        ↓
M5 category_dpp_reranker  (品类滑动窗类 DPP 边际增益打散重排 + 空正样本安全指标)
        ↓
M7 live_slate_ledger      (扣减新主播配额 + 回写主播曝光记录 + 守恒对账 + SHA-256 回放审计 + 原子 JSON 导出)
```

## 快速启动（本地与 Docker）

### 1. 运行单元测试（纯标准库 `unittest`）

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 命令

```bash
# 运行标准两轮拉流示例（演示跨请求时效 epoch 递增、主播冷却频控与新主播配额扣减）
PYTHONPATH=src python3 -m live_room_rerank.cli demo

# 运行脏数据压力批次（±400 极端 logit、1e9 大偏置/常数列、未来成交时间穿越、全零正样本、batch=1 与 padding batch=6 不变性）
PYTHONPATH=src python3 -m live_room_rerank.cli degraded

# 执行单次重排并原子导出审计 JSON
PYTHONPATH=src python3 -m live_room_rerank.cli rerank --db-path data/live_room_rerank.sqlite3 --export-path exports/latest_slate.json

# 预览最大余额法配额或查询已持久化账本
PYTHONPATH=src python3 -m live_room_rerank.cli quota --preview --total-slots 7
PYTHONPATH=src python3 -m live_room_rerank.cli ledger --db-path data/live_room_rerank.sqlite3

# 运营盘：一键演示直播中缩减新人保量预算（封底止损 + 过时提交 CAS 拒绝 + 严格拒绝 + 迟到/未来曝光剔除）
PYTHONPATH=src python3 -m live_room_rerank.cli ops-demo

# 运营盘计划入口：播种样例计划并模拟已耗后，按目标 1 缩减（触发“已耗封底”口径，逐档回执）
PYTHONPATH=src python3 -m live_room_rerank.cli ops-reduce \
  --seed-sample --seed-usage '{"tier_seed": 1, "tier_growth": 1}' \
  --target-total 1 --request-ts 1764843600

# 运营盘主播频控入口：对含未来/迟到曝光的请求出具守恒核验回执
PYTHONPATH=src python3 -m live_room_rerank.cli ops-frequency \
  --input sample_data/ops_host_frequency_request.json
```

### 3. 启动 HTTP 服务（`ThreadingHTTPServer`）

```bash
PYTHONPATH=src LIVE_RERANK_PORT=8000 python3 -m live_room_rerank.api
```

或使用 Docker Compose（宿主端口 `18210` 映射容器端口 `8000`，原生兼容 Apple Silicon arm64 与 x86_64）：

```bash
docker compose up --build -d
curl http://127.0.0.1:18210/healthz
curl http://127.0.0.1:18210/routes
```

### 4. 运营盘直播中缩减新人保量预算（守恒回执 + 版本 CAS + 频控时序守卫）

直播进行中，运营盘的**计划入口**与**主播频控入口**都会返回带逐档结果的守恒核验回执（完整口径见 [docs/OPS_BUDGET_REDUCTION.md](docs/OPS_BUDGET_REDUCTION.md)）：

```bash
# 计划入口：缩减 plan-2026-11-prime；expected_version 取自 GET /api/v1/quota/<plan_id> 的 plan_version
curl -s http://127.0.0.1:8000/api/v1/quota/plan-2026-11-prime
curl -s -X POST http://127.0.0.1:8000/api/v1/ops/plan-reductions \
  -H 'Content-Type: application/json' \
  -d @sample_data/ops_plan_reduction_request.json

# 主播频控入口：迟到且晚于请求时刻的曝光记录不计入频控，回执含逐条准入与各档分配
curl -s -X POST http://127.0.0.1:8000/api/v1/ops/host-frequency/receipt \
  -H 'Content-Type: application/json' \
  -d @sample_data/ops_host_frequency_request.json
```

系统裁定的缩减口径（配置项 `ops_console.reduction_default_mode`）：

- 每档已耗 `c_i` 是会计硬封底，变更后恒有 `allocated = consumed + remaining`、`remaining >= 0`，**不能倒挂**；
- 目标 `T ≥ Σc_i`：先锁已耗，剩余额度按各档原权重走最大余额法整数分配并尊重 `max_slots`，总额严格等于 `T`；
- 目标 `T < Σc_i`：默认 `floor_at_consumed` **按已耗额度封底生效**——生效总额=已耗合计，各档新分配=已耗、余量清零，立即紧急止损，回执逐档披露配比漂移与依据；也可传 `"mode": "reject_below_consumed"` 直接拒绝（HTTP 422，账本不动，回执随错误返回）；
- 并发改写同一计划时，携带过期 `expected_version` 的提交在 SQLite WAL 事务内 CAS 失败（HTTP 409）并回滚，**过时提交不能覆盖更新后的版本**；
- 频控入口对 `exposed_ts > request_ts` 的未来曝光与 `arrived_ts > request_ts` 的迟到曝光一律剔除，并在回执中完成记录分区、决策分区与各档汇总守恒核验。

## 目录结构

- `configs/live_rerank_policy.json`：位置纠偏、多目标权重、半衰期曲线、滑动频控、配额与多样性策略配置（含 `ops_console` 缩减口径默认值）
- `src/live_room_rerank/core/slate_store_db.py`：SQLite WAL 事务存储与原子 JSON 写入器（含计划版本 CAS、缩减工单与频控回执表）
- `src/live_room_rerank/<domain_module>/`：7 个物理独立领域子包，跨模块仅通过公开 `contracts.py` 与 `service.py` 衔接
- `src/live_room_rerank/newcomer_slot_booster/reduction.py`：运营盘计划缩减口径引擎（已耗封底 + 最大余额再分配 + 守恒回执）
- `src/live_room_rerank/host_window_limiter/frequency_receipt.py`：主播频控入口回执（未来/迟到准入审计 + 各档分配守恒）
- `src/live_room_rerank/ops_console/`（兼容别名包 `src/live_room_rerank/ops/`）：运营盘两个入口的编排门面 `OpsConsoleService`
- `src/live_room_rerank/cli.py` 与 `api.py`：CLI 命令行（含 `ops-demo/ops-reduce/ops-frequency`）与纯标准库 HTTP 调度接口（`/api/v1/ops/...`）
- `sample_data/`：标准候选池、多轮观众请求、历史曝光与成交反馈、新主播配额计划、脏数据压力样本，以及 `ops_plan_reduction_request.json`、`ops_host_frequency_request.json` 运营盘样例
- `docs/OPS_BUDGET_REDUCTION.md`：直播中预算缩减口径、回执契约、CAS 与频控时序守卫的完整规范
