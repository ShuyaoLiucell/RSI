import csv
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path("/root/autodl-fs/rsi_medvqa")
OUT = ROOT / "mechanism_analysis_v1"

PATHS = {
    "fixed": ROOT / "results/test_v2_20261229_185236/initial_test.json",
    "feedback": ROOT / "results/test_v2_20261229_185236/final_test.json",
    "no_feedback": ROOT / "results/test_no_feedback_20261229_191817/final_test.json",
}

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def label(text):
    text = text.strip().lower().rstrip(".!。！").strip()
    return text if text in ("yes", "no") else "invalid"

def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if OUT.exists():
    raise SystemExit("分析目录已存在，请修改 OUT，避免覆盖。")

records = {name: read(path)["records"] for name, path in PATHS.items()}
mapping = {
    name: {r["id"]: r for r in rows}
    for name, rows in records.items()
}

reference_ids = set(mapping["fixed"])
for name, rows in records.items():
    if len(mapping[name]) != len(rows):
        raise ValueError(f"{name} 存在重复ID")
    if set(mapping[name]) != reference_ids:
        raise ValueError(f"{name} 测试样本不一致")

official = read(
    "/root/autodl-fs/datasets/Slake1.0/test.json"
)
metadata = {
    str(r["qid"]): r for r in official
    if r.get("q_lang") == "en"
}

summary = []
type_rows = []
details = []

for name, rows in records.items():
    groups = defaultdict(list)

    first_correct = final_correct = 0
    repaired = damaged = changed = 0
    first_invalid = final_invalid = 0
    false_positive = false_negative = 0

    for r in rows:
        baseline = mapping["fixed"][r["id"]]
        if baseline["reference"] != r["reference"]:
            raise ValueError("不同实验的标准答案不一致")

        qid = r["id"].removeprefix("test_")
        meta = metadata[qid]
        if str(meta["answer"]).strip().lower() != r["reference"]:
            raise ValueError("官方答案与实验记录不一致")

        first = label(r["initial"])
        final = label(r["output"])

        if final != r["prediction"]:
            raise ValueError("原始输出解析结果与保存结果不一致")

        a = first == r["reference"]
        b = final == r["reference"]

        first_correct += int(a)
        final_correct += int(b)
        repaired += int(not a and b)
        damaged += int(a and not b)
        changed += int(first != final)
        first_invalid += int(first == "invalid")
        final_invalid += int(final == "invalid")
        false_positive += int(final == "yes" and r["reference"] == "no")
        false_negative += int(final == "no" and r["reference"] == "yes")

        item = {
            "method": name,
            "id": r["id"],
            "image_id": meta["img_id"],
            "content_type": meta.get("content_type", "unknown"),
            "question": r["question"],
            "reference": r["reference"],
            "first_prediction": first,
            "final_prediction": final,
            "first_correct": int(a),
            "final_correct": int(b),
            "revision_effect": (
                "repair" if not a and b else
                "damage" if a and not b else
                "both_correct" if a else "both_wrong"
            ),
            "initial_raw": r["initial"],
            "final_raw": r["output"],
        }
        details.append(item)
        groups[item["content_type"]].append(item)

    n = len(rows)
    summary.append({
        "method": name,
        "n": n,
        "first_correct": first_correct,
        "final_correct": final_correct,
        "first_accuracy": first_correct / n,
        "final_accuracy": final_correct / n,
        "revision_repairs": repaired,
        "revision_damages": damaged,
        "revision_net_correct": repaired - damaged,
        "changed_predictions": changed,
        "first_invalid": first_invalid,
        "final_invalid": final_invalid,
        "false_positive": false_positive,
        "false_negative": false_negative,
    })

    for kind, items in sorted(groups.items()):
        correct = sum(r["final_correct"] for r in items)
        type_rows.append({
            "method": name,
            "content_type": kind,
            "n": len(items),
            "images": len({r["image_id"] for r in items}),
            "correct": correct,
            "accuracy": correct / len(items),
            "revision_repairs": sum(
                r["revision_effect"] == "repair" for r in items
            ),
            "revision_damages": sum(
                r["revision_effect"] == "damage" for r in items
            ),
        })

# 直接比较两个搜索组，避免只分别与固定策略比较
feedback = mapping["feedback"]
control = mapping["no_feedback"]
feedback_only = []
control_only = []

for sample_id in sorted(reference_ids):
    a = feedback[sample_id]
    b = control[sample_id]
    ca = a["prediction"] == a["reference"]
    cb = b["prediction"] == b["reference"]
    if ca and not cb:
        feedback_only.append(sample_id)
    elif cb and not ca:
        control_only.append(sample_id)

OUT.mkdir(parents=True)
write_csv(OUT / "stage_summary.csv", summary)
write_csv(OUT / "question_type_summary.csv", type_rows)
write_csv(OUT / "per_question.csv", details)

comparison = {
    "feedback_correct_control_wrong": feedback_only,
    "control_correct_feedback_wrong": control_only,
}
(OUT / "feedback_vs_control.json").write_text(
    json.dumps(comparison, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n=== 两阶段回答分析 ===")
for r in summary:
    print(
        f"{r['method']}: "
        f"首次 {r['first_correct']}/{r['n']} "
        f"({r['first_accuracy']:.2%})，"
        f"修订后 {r['final_correct']}/{r['n']} "
        f"({r['final_accuracy']:.2%})；"
        f"修订纠错 {r['revision_repairs']}，"
        f"修订改错 {r['revision_damages']}，"
        f"净变化 {r['revision_net_correct']:+d}"
    )
    print(
        f"  首次格式错误 {r['first_invalid']}，"
        f"最终格式错误 {r['final_invalid']}；"
        f"假阳性 {r['false_positive']}，"
        f"假阴性 {r['false_negative']}"
    )

print("\n=== 按题型的最终准确率 ===")
for r in type_rows:
    print(
        r["method"],
        r["content_type"],
        f"{r['correct']}/{r['n']}",
        f"{r['accuracy']:.2%}"
    )

print("\n=== 有反馈与无反馈直接比较 ===")
print("仅有反馈组正确：", len(feedback_only))
print("仅无反馈组正确：", len(control_only))
print("\n保存位置：", OUT)
print("注意：小题型分组仅作描述，不据此继续调整测试策略。")
