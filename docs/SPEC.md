# 造纸网部抄造脱水特征契约与算法规格说明（SPEC）

## 1. 数据结构与字段契约

### 1.1 实时浆料脱水传感事件 (`PulpTelemetryEvent`)
| 字段 | 类型 | 单位 / 约束 | 说明 |
|---|---|---|---|
| `reel_id` | `str` | 非空字符串 | 卷纸批次唯一编号，如 `REEL-20261118-0041` |
| `machine_id` | `str` | 非空字符串 | 纸机机台编号，如 `PM-03` |
| `grade` | `str` | 枚举/字符串 | 纸种牌号，如 `KRAFT_LINER_140` |
| `shift_id` | `str` | `SHIFT_A` / `SHIFT_B` / `SHIFT_C` | 纸机运行班组 |
| `event_ts` | `str` | ISO-8601 UTC / 带偏移 | 传感器采样时间，统一归一为 UTC 秒级时间戳 |
| `headbox_consistency_pct` | `float` | `(0.0, 10.0]` % | 上网浆料浓度百分比 |
| `vacuum_box_kpa` | `float` | `[-100.0, 0.0]` kPa | 真空吸水箱负压（取绝对值参与脱水因子计算） |
| `nip_line_pressure_kn_m` | `float` | `[0.0, 300.0]` kN/m | 压榨辊线压 |
| `sheet_dryness_pct` | `float` | `(0.0, 100.0]` % | 出网部纸幅干度 |
| `wire_speed_m_min` | `float` | `(0.0, 2500.0]` m/min | 成形网运行车速 |

### 1.2 因果时间截断与隔离原因码
- `QUARANTINE_FUTURE_EVENT`：事件采样时间 `event_ts > decision_ts`
- `QUARANTINE_FUTURE_LABEL`：附带 `future_*` / `post_reel_*` 字段或 `label_ts > decision_ts` 的检验标签（剥离后事件本身若 `event_ts <= decision_ts` 仍保留传感值，仅隔离泄露标签）
- `QUARANTINE_INVALID_BOUNDS`：传感器数值存在 `NaN`/`Inf` 或超出物理合法区间
- `QUARANTINE_DUPLICATE_EVENT`：同 `(reel_id, event_ts)` 重复报文按首次有效或最高序列号去重

## 2. 核心数学公式与数值容限

### 2.1 Welford 单趟在线归约 (`wire_welford_stat`)
对序列 $x_1, \dots, x_n$ 在线维护计数 $n$、均值 $\mu_n$ 与二阶中心矩 $M_{2,n}$：
- $\delta = x_n - \mu_{n-1}$
- $\mu_n = \mu_{n-1} + \delta / n$
- $\delta_2 = x_n - \mu_n$
- $M_{2,n} = \max(0.0, M_{2,n-1} + \delta \cdot \delta_2)$
- 总体方差 $\sigma^2 = M_{2,n} / n$，安全标准差 $\sigma_{\text{safe}} = \sqrt{\sigma^2 + \varepsilon}$（默认 $\varepsilon = 10^{-8}$）
- 并行合并（Chan 公式）两组统计量 $(n_A, \mu_A, M_{2,A})$ 与 $(n_B, \mu_B, M_{2,B})$：
  $\Delta = \mu_B - \mu_A$，$n = n_A + n_B$，$\mu = \mu_A + \Delta \cdot (n_B / n)$，$M_2 = M_{2,A} + M_{2,B} + \Delta^2 \cdot (n_A n_B / n)$
- **数值容限**：在基准均值 $10^6$ 叠加 $10^{-4}$ 扰动下，相对双精度二趟参考基线绝对误差 `< 1e-9`，方差严格 $\ge 0$。

### 2.2 多代抄造脱水算子桥接 (`grammage_schema_bridge`)
- `v1_grammage_bucket`：由离散克重分档与粗水分等级映射至连续基准克重与目标干度残差
- `v2_dewatering_operator`（默认契约算子）：
  - 真空脱水因子：$D_{\text{vac}} = \frac{|\text{vacuum\_box\_kpa}| \cdot (\text{sheet\_dryness\_pct} / 100)}{\max(\text{headbox\_consistency\_pct}, 10^{-4})}$
  - 压榨冲量：$I_{\text{nip}} = \frac{\text{nip\_line\_pressure\_kn\_m}}{\max(\text{wire\_speed\_m\_min} / 60.0, 10^{-4})}$
  - 综合抄造稳定指数：$S_{\text{drain}} = w_1 D_{\text{vac}} + w_2 I_{\text{nip}} - w_3 |\text{grammage\_residual}|$
- DAG 拓扑合法性：使用 3 色 DFS 检测环与自引用，拒绝成环配置并返回完整环节点列表。

### 2.3 扫描架断连三级兜底仲裁 (`scanner_outage_mux`)
按显式优先级编号升序仲裁（数值越小优先级越高），顺序无关：
1. `RECENT_VALID_SCAN`（优先级 `100`）：同机台 `quality_ok == True` 且 `age_sec <= max_scan_age_sec`（默认 180 秒）的近期有效扫描
2. `CREW_GRADE_BASELINE`（优先级 `200`）：同机台 + 同班组 + 同纸种滑动基线
3. `SPEED_TIER_SAFE_DEFAULT`（优先级 `300`）：按成形网车速档位（`<700`、`700..1050`、`>=1050` m/min）查表给出保守克重与水分安全默认值

### 2.4 拼批推理不变性 (`reel_batch_pack`)
- 每个卷号序列 $(X^{(b)}, M^{(b)})$ 携带二值有效掩码 $M^{(b)}_t \in \{0, 1\}$ 与单卷锁定归一化基准，严禁跨卷共享均值/方差。
- 掩码归约特征 $\bar{x}^{(b)} = \frac{\sum_t M^{(b)}_t x^{(b)}_t}{\max(\sum_t M^{(b)}_t, 1)}$。
- **不变性容限**：`batch=1` 逐卷输出与混长短/缺失通道 `batch=N` 输出最大逐元素绝对误差 `atol < 1e-6`。

### 2.5 漂移 PSI 与离线分类评估 (`sheet_drift_eval`)
- PSI：对每个分箱 $k$ 取平滑比例 $p_k = \max(p_{k,\text{ref}}, \varepsilon)$ 与 $q_k = \max(q_{k,\text{cur}}, \varepsilon)$（$\varepsilon = 10^{-6}$），$\text{PSI} = \sum_k (q_k - p_k)\ln(q_k / p_k)$。
- 边界状态码：`OK`、`EMPTY_DATASET`、`EMPTY_POSITIVES`、`NO_POSITIVE_PREDICTIONS`、`HIGH_DRIFT_ALERT`。

### 2.6 班次断纸报告配对与先发闸门 (`shift_report`)
- **配对键**：预测记录与回检记录只在精确键 `(shift_id, reel_id)`（同班且同卷）上 join；报告按 `shift_key = machine_id|shift_id|shift_date` 命名空间隔离，显式属于其他班次的记录计入 `excluded_other_shift`，同卷号跨班次绝不配对。
- **缺回检口径**：目标班次内每条预测卷要么进入配对（回检结论可解析为 0/1），要么进入 `pending_inspections`（`MISSING_INSPECTION` 或 `INSPECTION_RESULT_PENDING`）。缺回检卷**不进入**混淆矩阵，严禁隐式记为 TN/无断纸；有回检但无预测的记录进入 `unmatched_inspections` 单列。
- **指标复用**：仅把配对记录（`label` + `pred_prob`）交给既有 `SheetDriftEvalService.evaluate`（即 `/api/eval/drift` 的同一离线评估接口）计算 TP/FP/TN/FN、Precision/Recall/F1/PR-AUC 与纸种分桶；召回率附加 Wilson 95% 区间 $\text{Wilson}(tp, tp+fn)$，并输出覆盖率 $\text{coverage}=n_{\text{paired}}/(n_{\text{paired}}+n_{\text{pending}})$。
- **报告成熟度**：`INTERIM`（仍有缺回检）/ `FINAL`（本班预测卷全部配对）/ `NO_PREDICTIONS`。
- **先发结论裁决**（`release_decisions`，每条结论带 `CLEARED` / `CLEARED_PROVISIONAL` / `HELD` / `NOT_PRESENT`）：
  - `verified_missed_breaks`（FN 清单）、`verified_alerted_breaks`（TP）、`confirmed_false_alarms`（FP）、`verified_pair_detail`：已配对事实，交班即可先发，不等回检齐套，直接支撑排查；
  - `pending_inspection_worklist` / `unmatched_inspection_list`：催办与数据链路核查单，可先发；
  - `interim_recall_metric`：部分覆盖时仅以 `CLEARED_PROVISIONAL` 发布，必须携带 Wilson 区间、覆盖率与 `EARLY_RETURN_SELECTION_BIAS` 选择偏差警示（先回检子集不随机，Wilson 不覆盖该偏差）；
  - `threshold_adjustment_basis`（值班长核对召回率能否作为调阈值依据的决策级结论）：默认仅在 `FINAL` 且 `paired >= min_paired_reels`（默认 8）、`verified_breaks >= min_verified_breaks`（默认 3）时裁决 `READY_FINAL` 并放行；回检未齐裁决 `HOLD_PENDING_INSPECTION`；齐套但样本不足裁决 `INSUFFICIENT_VERIFIED_SAMPLE`；无确认断纸正例裁决 `NOT_EVALUABLE_NO_VERIFIED_BREAKS`。仅当策略显式 `allow_interim_threshold_basis=true` 且覆盖率/正例数/Wilson 下界全部过闸时才给 `READY_INTERIM` 临时意见。报告只给阈值方向提示（低于 `target_recall_hint`、`near_threshold_band` 内的临界 FN、低精确率误报），**不自动调整预警阈值**。
- **版本与发布不变式**：
  - 版本按 `shift_key` 单调编号，`UNIQUE(shift_key, version)`；输入指纹 `input_hash = SHA-256(规范化(shift_key, prob_threshold, policy, predictions, inspections))`，`UNIQUE(shift_key, input_hash)` 保证同载荷重试复用同一版本（`idempotent_replay=true`），晚到回检改变指纹才生成新版本；
  - 生命周期 `COMPUTED → AUDITED → PUBLISHED`（旧版指针切换时置 `SUPERSEDED`）；`audit_shift_report` 向 SHA-256 哈希链追加 `SHIFT_BREAK_REPORT_AUDITED`（载荷含 `report_digest` 与指标摘要）并回写 `audit_seq/entry_hash`，重复审计幂等；
  - `publish_shift_report` 仅接受 `AUDITED`（或已是指针的 `PUBLISHED` 重放）版本，否则 HTTP `409 SHIFT_REPORT_NOT_AUDITED`；支持 `expected_published_version` 乐观指针校验，冲突返回 `409 STALE_REPORT_POINTER`；
  - 先执行可注入的发布器（默认 `fsync + os.replace` 原子写 `exports/shift_reports/<key>_v<n>.json` 与 `<key>_published.json`），成功后才在 `BEGIN IMMEDIATE` 事务内切换 `shift_report_published_pointer`；发布器抛错包装为 `502 SHIFT_REPORT_PUBLISH_FAILED` 并携带 `previous_published_version`，指针与上一版报告保持不变，新版停留 `AUDITED` 可重试发布。

## 3. 版本并发控制与审计链契约
- SQLite `PRAGMA journal_mode=WAL` + `BEGIN IMMEDIATE` 事务内校验 `expected_version == active_version`；不匹配则返回陈旧版本冲突错误并回滚。
- 每次发版/回滚计算规范化 JSON 的 SHA-256 作为 `config_hash`，广播失效 `grammage_schema_bridge`、`scanner_outage_mux`、`mill_feat_audit` 三个下游缓存。
- HTTP 非法请求（非法 JSON、缺字段、成环 DAG、非法时间戳、未知路径）统一返回 HTTP `400` JSON 错误体 `{"error": "...", "code": "..."}`；乐观锁版本冲突返回 HTTP `409` JSON 错误体（同时附带 `current_version`）。
- 班次报告路由沿用同一错误体约定：配对载荷非法/策略字段未知为 `400 SHIFT_REPORT_INVALID_INPUT`；版本或班次不存在为 `404 SHIFT_REPORT_NOT_FOUND`；未审计先发布或发布指针乐观冲突为 `409 SHIFT_REPORT_NOT_AUDITED` / `409 STALE_REPORT_POINTER`；外发发布失败为 `502 SHIFT_REPORT_PUBLISH_FAILED`（响应体带 `previous_published_version`，线上指针保留上一版）。
