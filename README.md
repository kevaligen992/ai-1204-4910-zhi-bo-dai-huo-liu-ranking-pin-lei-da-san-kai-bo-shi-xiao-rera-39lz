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

## 目录结构

- `configs/live_rerank_policy.json`：位置纠偏、多目标权重、半衰期曲线、滑动频控、配额与多样性策略配置
- `src/live_room_rerank/core/slate_store_db.py`：SQLite WAL 事务存储与原子 JSON 写入器
- `src/live_room_rerank/<domain_module>/`：7 个物理独立领域子包，跨模块仅通过公开 `contracts.py` 与 `service.py` 衔接
- `src/live_room_rerank/cli.py` 与 `api.py`：CLI 命令行与纯标准库 HTTP 调度接口
- `sample_data/`：标准候选池、多轮观众请求、历史曝光与成交反馈、新主播配额计划以及脏数据压力样本
