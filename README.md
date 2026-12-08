> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# paper_pulp_feats · 造纸网部抄造脱水特征版本桥接与定量扫描仪断连兜底引擎

面向造纸车间抄纸机长与在线断纸预警服务的纯 Python 3.11 标准库特征计算与契约治理后端。系统涵盖网部浆料脱水实时流时间截断防护、多代克重/湿度特征算子 DAG 桥接、Welford 稳健统计归约、红外定量/水分扫描架断连三级优先级兜底、单卷/拼批不变性特征打包、SQLite WAL 乐观锁契约发版与缓存失效广播、SHA-256 哈希链审计台账导出，以及离线 PSI 漂移与断纸预警评估。

## 目录结构

- `src/paper_pulp_feats/pulp_stream_guard/`：实时浆料脱水流因果时间截断与未来检验标签隔离
- `src/paper_pulp_feats/grammage_schema_bridge/`：多代抄造特征契约桥接、DAG 环检与拓扑执行、`config_hash` 绑定缓存
- `src/paper_pulp_feats/wire_welford_stat/`：Welford 单趟在线均值方差归约与零方差除零保护
- `src/paper_pulp_feats/scanner_outage_mux/`：定量/水分扫描架断连三级优先级兜底仲裁与顺序无关裁决
- `src/paper_pulp_feats/reel_batch_pack/`：单卷与混长短/缺失卷拼批推理不变性特征打包
- `src/paper_pulp_feats/paper_feat_vault/`：SQLite WAL `BEGIN IMMEDIATE` 乐观锁版本库与下游缓存失效广播
- `src/paper_pulp_feats/mill_feat_audit/`：SHA-256 哈希链审计台账与原子 JSON 导出（含不可写路径降级）
- `src/paper_pulp_feats/sheet_drift_eval/`：断纸预警特征 PSI 漂移与 Precision/Recall/PR-AUC 评估
- `src/paper_pulp_feats/shift_report/`：班次断纸报告——同班同卷预测/回检严格配对、缺回检单列不计无断纸、先发结论闸门（Wilson 区间与覆盖度）、内容寻址幂等版本、审计前置发布与发布失败保留上一版
- `configs/`：特征契约与班组纸种基线种子配置
- `sample_data/`：脱敏实采浆料传感器流、扫描架断连与漂移评估样例
- `docs/`：`DESIGN.md` 与 `SPEC.md`

## 快速运行（零第三方依赖）

### 1. 运行全套单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 子命令

```bash
PYTHONPATH=src python3 -m paper_pulp_feats.cli demo
PYTHONPATH=src python3 -m paper_pulp_feats.cli degraded
PYTHONPATH=src python3 -m paper_pulp_feats.cli extract --input sample_data/pulp_sensor_stream.json --decision-ts 2026-11-18T08:30:00Z
PYTHONPATH=src python3 -m paper_pulp_feats.cli contract state
PYTHONPATH=src python3 -m paper_pulp_feats.cli probe --input sample_data/sheet_drift_eval.json
PYTHONPATH=src python3 -m paper_pulp_feats.cli shift-report --phase handover --input sample_data/shift_break_report.json
PYTHONPATH=src python3 -m paper_pulp_feats.cli shift-report --phase final --input sample_data/shift_break_report.json
# 完整两阶段生命周期演示（含发布失败保留上一版）：
PYTHONPATH=src python3 scripts/shift_report_demo.py
```

### 3. 启动 HTTP 服务与 Docker Compose

```bash
PYTHONPATH=src python3 -m paper_pulp_feats.server
# 或使用 Docker Compose（映射宿主机 19619 -> 容器 8000）
docker compose up --build -d
curl -s http://127.0.0.1:19619/healthz
```

## HTTP API 路由

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/healthz` | 服务健康状态与当前生效契约版本号 / `config_hash` |
| `GET` | `/routes` | 全部可用 HTTP 路由清单 |
| `POST` | `/api/pulp/extract` | 浆料流时间截断、Welford 统计与单卷/拼批特征提取 |
| `POST` | `/api/pulp/bridge` | 特征契约跨代桥接与 DAG 算子执行 |
| `POST` | `/api/pulp/fallback` | 扫描架断连三级优先级兜底裁决 |
| `GET` | `/api/contract/state` | 查询当前契约状态与历史版本 |
| `POST` | `/api/contract/publish` | 乐观锁发布新契约版本并广播失效下游缓存 |
| `POST` | `/api/contract/rollback` | 乐观锁回滚至历史版本并广播失效下游缓存 |
| `POST` | `/api/eval/drift` | 计算特征 PSI 漂移与断纸预警 Precision/Recall/PR-AUC |
| `POST` | `/api/shift-report/compute` | 同班同卷配对、先发闸门评估并暂存内容寻址报告版本（重试不增版） |
| `POST` | `/api/shift-report/audit` | 报告版本写入 SHA-256 审计哈希链（审计前置） |
| `POST` | `/api/shift-report/publish` | 发布已审计报告版本；发布失败保留上一版指针 |
| `POST` | `/api/shift-report/issue` | 一次调用完成 compute → audit → publish |
| `GET` | `/api/shift-report/state` | 查询班次当前生效发布版本与全部版本历史 |
| `GET` | `/api/audit/chain` | 校验证明 SHA-256 审计哈希链并返回记录摘要 |
