#!/usr/bin/env python3
"""End-to-end demonstration of the shift paper-break report lifecycle.

Run from the repository root:

    PYTHONPATH=src python3 scripts/shift_report_demo.py

It replays the handover situation in ``sample_data/shift_break_report.json``:

1. At handover only 9/14 reels have re-inspection: factual lists are released
   immediately while the recall-based threshold basis is held.
2. An identical retry reuses version 1 (no new version).
3. Late re-inspections arrive: recomputation produces version 2 and reveals
   that the interim recall overstated hit rate / understated missed breaks.
4. Version 2 enters the SHA-256 audit chain before publish.
5. A simulated publish outage fails: the published pointer stays on v1.
6. Publish retry succeeds: v2 becomes the active report and v1 is superseded.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_pulp_feats.pulp_workflow import PulpFeatureWorkspace  # noqa: E402
from paper_pulp_feats.shift_report.errors import ShiftReportPublishFailedError  # noqa: E402
from paper_pulp_feats.shift_report.publisher import JsonFileShiftReportPublisher  # noqa: E402
from paper_pulp_feats.shift_report.pairing import build_shift_key  # noqa: E402


class FlakyPublisher:
    """Delegate to the atomic JSON publisher but fail the next attempt once."""

    name = "flaky_json_file"

    def __init__(self, inner: JsonFileShiftReportPublisher) -> None:
        self.inner = inner
        self.fail_next = False
        self.attempts: list[tuple[str, int]] = []

    def publish(self, document, *, shift_key: str, version: int):
        self.attempts.append((shift_key, version))
        if self.fail_next:
            self.fail_next = False
            raise OSError("模拟发布通道故障：值班大屏公告推送超时")
        return self.inner.publish(document, shift_key=shift_key, version=version)


def _section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _print_decisions(record: dict) -> None:
    report = record["report"]
    print(f"班次 {report['shift_key']}  成熟度={report['maturity']}  阈值={report['prob_threshold']}")
    c = report["counts"]
    print(
        f"预测卷={c['predictions_in_shift']}  已配对={c['paired_total']}  "
        f"缺回检={c['pending_inspection_total']}  孤立回检={c['unmatched_inspection_total']}  "
        f"覆盖率={report['coverage']['coverage_ratio']}"
    )
    ev = report["paired_evaluation"]
    print(
        f"配对混淆矩阵 TP={ev['tp']} FP={ev['fp']} TN={ev['tn']} FN={ev['fn']}  "
        f"召回率={ev['recall']}  精确率={ev['precision']}  状态={ev['eval_status']}"
    )
    u = report["recall_uncertainty"]
    if u["recall_wilson_lower"] is not None:
        print(
            f"召回率 Wilson95% 区间: [{u['recall_wilson_lower']:.4f}, "
            f"{u['recall_wilson_upper']:.4f}]（已确认断纸正例 {u['verified_breaks']} 卷）"
        )
    print("结论发布裁决：")
    for d in report["release_decisions"]:
        print(f"  [{d['state']:22s}] {d['key']:<32s} {d['reason_code']}")
        print(f"      {d['reason']}")
    tr = report["threshold_review"]
    print(f"阈值依据裁决: {tr['verdict']} eligible={tr['eligible_as_threshold_basis']} "
          f"gate_failures={tr['gate_failures']}")
    if tr["near_threshold_missed_reels"]:
        print("临界漏报卷: " + ", ".join(
            f"{m['reel_id']}(p={m['pred_prob']:.2f},gap={m['gap_to_threshold']:.2f})"
            for m in tr["near_threshold_missed_reels"]
        ))
    for hint in tr["advisory_hints"]:
        print(f"  提示[{hint['code']}]: {hint['message']}")


def main() -> int:
    doc = json.loads((ROOT / "sample_data" / "shift_break_report.json").read_text(encoding="utf-8"))
    key = build_shift_key(
        machine_id=doc["machine_id"],
        shift_id=doc["shift_id"],
        shift_date=doc["shift_date"],
    )
    base_kwargs = dict(
        machine_id=doc["machine_id"],
        shift_id=doc["shift_id"],
        shift_date=doc["shift_date"],
        prob_threshold=doc["prob_threshold"],
        release_policy=doc["release_policy"],
        actor="交班值班长",
    )

    with tempfile.TemporaryDirectory(prefix="shift_report_demo_") as tmp_name:
        tmp = Path(tmp_name)
        ws = PulpFeatureWorkspace(db_path=tmp / "demo.sqlite3", export_dir=tmp / "exports")
        flaky = FlakyPublisher(JsonFileShiftReportPublisher(tmp / "exports"))
        ws.shift_report_service.publisher = flaky

        # ------------------------------------------------------------ phase 1
        _section("阶段一 · 交班时刻：9/14 卷回检已到，先出可先发结论（v1 临时报告）")
        c1 = ws.compute_shift_report(
            **base_kwargs,
            predictions=doc["predictions"],
            inspections=doc["inspections"],
        )
        _print_decisions(c1)
        assert c1["version"] == 1 and c1["lifecycle_status"] == "COMPUTED"

        a1 = ws.audit_shift_report(shift_key=key, version=1, actor="交班值班长")
        print(f"\nv1 进入审计链: seq={a1['audit_seq']} hash={a1['audit_entry_hash'][:16]}...")
        p1 = ws.publish_shift_report(shift_key=key, version=1, actor="交班值班长")
        print(f"v1 发布成功，发布通道={p1['receipt']['publisher']}，上一版={p1['previous_published_version']}")

        # Retry the exact same compute payload.
        c1_retry = ws.compute_shift_report(
            **base_kwargs,
            predictions=doc["predictions"],
            inspections=doc["inspections"],
        )
        assert c1_retry["version"] == 1 and c1_retry["idempotent_replay"] is True
        print("同一载荷重试计算：仍为 v1（idempotent_replay=True），未新增版本。")

        # ------------------------------------------------------------ phase 2
        _section("阶段二 · 晚到回检齐套：重算本班评估，生成 v2 新版")
        final_inspections = list(doc["inspections"]) + list(doc["late_inspections"])
        c2 = ws.compute_shift_report(
            **base_kwargs,
            predictions=doc["predictions"],
            inspections=final_inspections,
        )
        assert c2["version"] == 2 and c2["idempotent_replay"] is False
        r1_recall = c1["report"]["paired_evaluation"]["recall"]
        r2_recall = c2["report"]["paired_evaluation"]["recall"]
        print(f"召回率随回检补齐修订: 临时 {r1_recall:.4f} -> 最终 {r2_recall:.4f}")
        print(f"已确认漏报卷: {[r['reel_id'][-2:] for r in c2['report']['confirmed_missed_breaks']]}")
        _print_decisions(c2)

        a2 = ws.audit_shift_report(shift_key=key, version=2, actor="交班值班长")
        print(f"\nv2 进入审计链: seq={a2['audit_seq']} hash={a2['audit_entry_hash'][:16]}...")

        # ------------------------------------------------------------ failure
        _section("阶段三 · 发布失败演练：v2 发布通道故障，必须保留上一版 v1")
        flaky.fail_next = True
        try:
            ws.publish_shift_report(shift_key=key, version=2, actor="交班值班长")
        except ShiftReportPublishFailedError as exc:
            print(f"捕获发布失败: code={exc.code}")
            print(f"  {exc.message}")
            print(f"  previous_published_version={exc.previous_published_version}")
        else:
            raise AssertionError("Expected ShiftReportPublishFailedError")

        state_after_failure = ws.shift_report_state(shift_key=key)
        assert state_after_failure["published_version"] == 1
        v2_status = next(v for v in state_after_failure["versions"] if v["version"] == 2)["lifecycle_status"]
        print(f"发布指针仍指向 v{state_after_failure['published_version']}；v2 状态={v2_status}（仍可重试发布）")
        assert v2_status == "AUDITED"

        _section("阶段四 · 重试发布 v2：成功后指针切换，v1 转 SUPERSEDED")
        p2 = ws.publish_shift_report(shift_key=key, version=2, actor="交班值班长")
        assert p2["record"]["version"] == 2
        assert p2["previous_published_version"] == 1
        state_final = ws.shift_report_state(shift_key=key)
        assert state_final["published_version"] == 2
        print(f"v2 发布成功，上一版={p2['previous_published_version']}；当前生效版本=v{state_final['published_version']}")
        print(f"公告文件: {p2['receipt']['artifact_paths'][1]}")

        chain = ws.audit_chain_snapshot()
        assert chain["verification"]["valid"]
        event_types = [e["event_type"] for e in chain["entries"]]
        print(f"审计哈希链校验通过：{chain['verification']['total_entries']} 条 -> {event_types}")

        _section("结论 · 系统的先发策略")
        print(
            "1) 交班即可先发（事实/工作单）：已核对的漏报 FN、命中 TP、误报 FP 逐卷清单、\n"
            "   同班同卷配对明细、缺回检卷催办单；这些都是已配对事实，不等回检齐套即可支撑排查。\n"
            "2) 可发但必须标注'临时'：部分覆盖下的召回率/精确率与 Wilson 区间，\n"
            "   并带先回检子集选择偏差警示；缺回检卷单列，绝不计为无断纸。\n"
            "3) 暂不发决策级结论：回检未齐或确认断纸样本不足时，\n"
            "   '召回率能否作为调阈值依据' 裁决为 HOLD；齐套且闸门通过后才出 READY_FINAL。\n"
            "4) 晚到回检重算产生新版本；同载荷重试不新增版本；新版先入 SHA-256 审计链才能发布；\n"
            "   发布失败保留上一版，重试成功后才切换指针。"
        )
        print("\n演示全部不变量校验通过。")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
