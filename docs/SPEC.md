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

## 3. 版本并发控制与审计链契约
- SQLite `PRAGMA journal_mode=WAL` + `BEGIN IMMEDIATE` 事务内校验 `expected_version == active_version`；不匹配则返回陈旧版本冲突错误并回滚。
- 每次发版/回滚计算规范化 JSON 的 SHA-256 作为 `config_hash`，广播失效 `grammage_schema_bridge`、`scanner_outage_mux`、`mill_feat_audit` 三个下游缓存。
- HTTP 非法请求（非法 JSON、缺字段、成环 DAG、非法时间戳、未知路径）统一返回 HTTP `400` JSON 错误体 `{"error": "...", "code": "..."}`；乐观锁版本冲突返回 HTTP `409` JSON 错误体（同时附带 `current_version`）。
