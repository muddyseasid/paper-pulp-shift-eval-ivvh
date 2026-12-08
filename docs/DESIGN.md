# 造纸网部抄造脱水特征版本桥接与定量扫描仪断连兜底系统设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（在线特征服务与样本链路治理）
- 工程定位：面向高速抄纸机网部脱水工艺与断纸预警的纯 Python 3.11 标准库特征工程引擎，结合 SQLite WAL 事务版本管理与确定性规则仲裁，保证特征契约平滑升版与红外扫描架断连时的生产连续性。
- 目标场景：造纸车间抄纸机长及在线断纸预测推理链路在多代克重特征公式切换、红外扫描架周期标定或故障断连、混合长度卷号拼批推理场景下，完成严格因果合规的特征帧组装、降级兜底与可追溯审计。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `pulp_stream_guard` | 实时浆料脱水流因果截断与未来检验标签过滤 | `CLI extract` / `POST /api/pulp/extract` | `src/paper_pulp_feats/pulp_stream_guard/` | `tests/test_pulp_stream_guard.py` |
| `grammage_schema_bridge` | 多代特征契约转换、DAG 环检与 `config_hash` 绑定缓存 | `POST /api/pulp/bridge` | `src/paper_pulp_feats/grammage_schema_bridge/` | `tests/test_grammage_schema_bridge.py` |
| `wire_welford_stat` | 网部真空负压与干度单趟 Welford 稳健统计归约 | `POST /api/pulp/extract` | `src/paper_pulp_feats/wire_welford_stat/` | `tests/test_wire_welford_stat.py` |
| `scanner_outage_mux` | 定量扫描架断连三级优先级兜底与顺序无关裁决 | `POST /api/pulp/fallback` | `src/paper_pulp_feats/scanner_outage_mux/` | `tests/test_scanner_outage_mux.py` |
| `reel_batch_pack` | 单卷与混长短/缺失卷拼批特征打包及不变性核验 | `POST /api/pulp/extract` | `src/paper_pulp_feats/reel_batch_pack/` | `tests/test_reel_batch_pack.py` |
| `paper_feat_vault` | SQLite WAL `BEGIN IMMEDIATE` 乐观锁发版/回滚与缓存广播 | `CLI contract` / `POST /api/contract/publish` | `src/paper_pulp_feats/paper_feat_vault/` | `tests/test_paper_feat_vault.py` |
| `mill_feat_audit` | SHA-256 哈希链审计台账与 `fsync + os.replace` 原子导出 | `GET /api/audit/chain` | `src/paper_pulp_feats/mill_feat_audit/` | `tests/test_mill_feat_audit.py` |
| `sheet_drift_eval` | 断纸预警特征 PSI 漂移、Precision/Recall/PR-AUC 离线评估 | `CLI probe` / `POST /api/eval/drift` | `src/paper_pulp_feats/sheet_drift_eval/` | `tests/test_sheet_drift_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 未来断纸与成纸检验标签穿越 | 采样时间戳早于决策时刻但附带后验标签，导致特征离线与线上不一致 | 按 `event_ts <= decision_ts` 截断并剥离所有后验或 `label_ts > decision_ts` 字段，记录隔离码 | `src/paper_pulp_feats/pulp_stream_guard/temporal_filter.py` | `tests/test_pulp_stream_guard.py::TestPulpStreamGuard::test_future_event_and_label_leakage_isolated` |
| 特征算子 DAG 环依赖与缓存陈旧 | 算子互相引用导致死循环，或契约参数更新后仍返回旧特征缓存 | 3 色 DFS 环检给出完整环路径；全部计算缓存以 `config_hash` 为失效主键 | `src/paper_pulp_feats/grammage_schema_bridge/dag_compiler.py` | `tests/test_grammage_schema_bridge.py::TestGrammageSchemaBridge::test_cycle_detection_returns_path` |
| 大常数偏移真空度方差抵消与零方差 | `E[x^2]-E[x]^2` 产生负方差 `NaN`，常数传感器序列触发除零 | 单趟 Welford 在线中心化归约，`eps` 置于 `sqrt(var + eps)` 内部防护 | `src/paper_pulp_feats/wire_welford_stat/welford_kernel.py` | `tests/test_wire_welford_stat.py::TestWireWelfordStat::test_large_constant_offset_and_zero_variance` |
| 扫描架断连多候选规则命中顺序敏感 | 随输入规则列表顺序覆写导致同一断连帧裁决结果漂移 | 统一按 `(tier_priority, -freshness_score, source_id)` 排序裁决并输出冲突审计 | `src/paper_pulp_feats/scanner_outage_mux/arbitrator.py` | `tests/test_scanner_outage_mux.py::TestScannerOutageMux::test_order_independent_priority_arbitration` |
| 混长短与缺失卷拼批推理漂移 | 批内 Padding 均值污染单卷特征，造成 `batch=1` 与批处理结果偏差 | 锁定单卷归一化统计量并用显式 `valid_mask` 归约，误差控制在 `< 1e-6` | `src/paper_pulp_feats/reel_batch_pack/batch_packer.py` | `tests/test_reel_batch_pack.py::TestReelBatchPack::test_batch_invariance_under_mixed_padding` |
| 并发发版与陈旧提交覆盖 | 晚到的旧版本写入请求覆写已激活的新契约版本 | SQLite `BEGIN IMMEDIATE` 事务内校验 `expected_version`，冲突立即拒绝并回滚 | `src/paper_pulp_feats/paper_feat_vault/vault_store.py` | `tests/test_paper_feat_vault.py::TestPaperFeatVault::test_stale_version_publish_rejected` |
| 审计导出路径不可写与链篡改 | 只读挂载目录导出失败崩溃，或历史台账被静默修改 | 优先 `fsync + os.replace` 原子导出，不可写时降级至本地兜底目录并带原因码 | `src/paper_pulp_feats/mill_feat_audit/hash_ledger.py` | `tests/test_mill_feat_audit.py::TestMillFeatAudit::test_atomic_export_and_unwritable_fallback` |
| 空正例与全负桶评估指标崩溃 | 离线测试集中无断纸正样本或预测全负时 Precision/Recall/PSI 除零 | 返回显式状态码与受控 `None`/平滑 PSI 桶值，保证评估报告结构完整 | `src/paper_pulp_feats/sheet_drift_eval/drift_metrics.py` | `tests/test_sheet_drift_eval.py::TestSheetDriftEval::test_empty_positives_and_all_negative_buckets` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`paper_feat_vault` 每次通过乐观锁推进或回滚版本时，均在同一个 SQLite WAL `BEGIN IMMEDIATE` 事务中更新 `active_contract_pointer` 与 `config_hash`，随后向 `grammage_schema_bridge`、`scanner_outage_mux`、`mill_feat_audit` 广播失效指令并写入 `invalidation_events`。
- **批不变性与因果隔离**：单卷独立推理输出与任意长度组合拼批推理输出的差异始终 `< 1e-6`；修改决策时刻 `decision_ts` 之后的任意传感记录或后验检验标签，历史时刻特征帧逐字段保持不变。
- **幂等与确定性重放**：基于相同输入数据与契约配置重复执行特征提取、扫描架兜底仲裁或漂移评估，在任意列表排序与并发顺序下产出完全一致的结果。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖第三方数值库、外部数据库服务或外网接口。
- 已知非目标范围：不包含 PLC/OPC-UA 现场总线硬件驱动与实时图形界面前端；聚焦特征工程契约治理、CLI 诊断与 HTTP JSON API 服务。
