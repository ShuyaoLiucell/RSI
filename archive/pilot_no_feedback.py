import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import random
import hashlib
import re
import time
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

BASE = Path("/root/autodl-fs")
DATA = BASE / "datasets/Slake1.0"
MODEL = BASE / "models/Qwen2.5-VL-7B-Instruct"
WORK = BASE / "rsi_medvqa"
OUT = WORK / "results" / time.strftime("no_feedback_%Y%m%d_%H%M%S")

SEED = 42
ROUNDS = 2
CANDIDATES = 2
DEV_N = 32
VAL_N = 32

INITIAL = {
    "answer_instruction":
        "Answer the medical image question. Output only yes or no.",
    "revision_instruction":
        "Check the proposed answer against the image. Output only yes or no."
}

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def label(text):
    text = text.strip().lower().rstrip(".!。！").strip()
    return text if text in ("yes", "no") else "invalid"

def prepare_split(filename, split, n):
    source = DATA / filename
    rows = json.loads(source.read_text(encoding="utf-8-sig"))
    candidates = []

    for r in rows:
        if r.get("q_lang") != "en":
            continue

        answer = str(r.get("answer", "")).strip().lower()
        if answer not in ("yes", "no"):
            continue

        if str(r.get("content_type", "")).upper() == "KG":
            continue

        image = DATA / "imgs" / r["img_name"]
        if not image.is_file():
            raise FileNotFoundError(image)

        candidates.append({
            "id": f"{split}_{r['qid']}",
            "group_id": str(r["img_id"]),
            "image": str(image),
            "question": r["question"],
            "answer": answer
        })

    candidates.sort(key=lambda r: r["id"])
    if len(candidates) < n:
        raise ValueError(f"{split} 合格题数不足：{len(candidates)}")

    rng = random.Random(f"{SEED}_{split}")
    selected = rng.sample(candidates, n)
    return sorted(selected, key=lambda r: r["id"])

def main():
    torch.manual_seed(SEED)
    random.seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")

    # 仅读取训练与验证划分，不访问测试集
    dev = prepare_split("train.json", "dev", DEV_N)
    val = prepare_split("validate.json", "val", VAL_N)

    if {r["group_id"] for r in dev} & {r["group_id"] for r in val}:
        raise ValueError("开发集与验证集图像编号重叠")

    def image_hashes(rows):
        return {
            hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in {r["image"] for r in rows}
        }

    if image_hashes(dev) & image_hashes(val):
        raise ValueError("开发集与验证集图像文件内容重叠")

    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT / "data.json", {"dev": dev, "val": val})
    save(OUT / "config.json", {
        "seed": SEED,
        "rounds": ROUNDS,
        "candidates": CANDIDATES,
        "model": str(MODEL),
        "python": sys.executable,
        "torch": torch.__version__,
        "scope": "no-feedback ablation; validation selection only; no test evaluation",
        "development_errors_visible_to_proposer": False,
        "fixed_output_contract": True,
        "candidate_sampling": {
            "temperature": 0.7,
            "top_p": 0.9
        },
        "grouping": "image; patient independence not established"
    })

    print("输出目录:", OUT, flush=True)
    print("开发集:", len(dev), "验证集:", len(val), flush=True)
    print("加载模型，仅加载一次……", flush=True)

    processor = AutoProcessor.from_pretrained(
        str(MODEL),
        local_files_only=True,
        use_fast=False,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL),
        local_files_only=True,
        torch_dtype=torch.float16,
        attn_implementation="sdpa"
    ).to("cuda").eval()

    # 清除模型默认配置中与贪婪生成无关的采样设置
    model.generation_config.do_sample = False
    model.generation_config.temperature = 1.0
    model.generation_config.top_p = 1.0
    model.generation_config.top_k = 50

    calls = 0

    def generate(prompt, image_path=None, max_tokens=16):
        nonlocal calls
        # 固定输出协议：对初始策略和全部候选统一应用
        if image_path:
            prompt += (
                "\nFINAL OUTPUT REQUIREMENT: "
                "Return exactly one word: yes or no. "
                "Do not output explanations, analysis, or other text."
            )

        content = []
        images = None

        if image_path:
            content.append({"type": "image"})
            with Image.open(image_path) as im:
                images = [im.convert("RGB")]

        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        kwargs = {
            "text": [text],
            "padding": True,
            "return_tensors": "pt"
        }
        if images is not None:
            kwargs["images"] = images

        inputs = processor(**kwargs).to("cuda")

        with torch.inference_mode():
            # 图像问答保持贪婪解码；候选策略生成使用采样
            generation = {
                "max_new_tokens": max_tokens,
                "do_sample": image_path is None
            }
            if image_path is None:
                generation.update(
                    temperature=0.7,
                    top_p=0.9
                )

            output = model.generate(
                **inputs,
                **generation
            )

        generated = output[:, inputs["input_ids"].shape[1]:]
        result = processor.batch_decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()

        calls += 1
        return result

    # 相同策略、相同样本复用已保存预测，减少重复调用
    cache = {}

    def evaluate(policy, rows, name):
        records = []
        key_policy = json.dumps(policy, sort_keys=True)

        for i, row in enumerate(rows, 1):
            key = (key_policy, row["id"])

            if key in cache:
                record = dict(cache[key])
            else:
                first = generate(
                    policy["answer_instruction"]
                    + "\nQuestion: " + row["question"],
                    row["image"]
                )
                final = generate(
                    policy["revision_instruction"]
                    + "\nQuestion: " + row["question"]
                    + "\nProposed answer: " + first,
                    row["image"]
                )
                record = {
                    "id": row["id"],
                    "question": row["question"],
                    "reference": row["answer"],
                    "initial": first,
                    "output": final,
                    "prediction": label(final)
                }
                cache[key] = record

            records.append(record)
            print(f"\r{name}: {i}/{len(rows)}", end="", flush=True)

            # 逐样本保存，异常时仍保留已完成的预测
            save(OUT / f"{name}.json", {
                "complete": False,
                "records": records
            })

        score = sum(
            r["prediction"] == r["reference"] for r in records
        ) / len(records)

        invalid = sum(r["prediction"] == "invalid" for r in records)
        save(OUT / f"{name}.json", {
            "complete": True,
            "n": len(records),
            "accuracy": score,
            "invalid": invalid,
            "records": records
        })
        print(f"  accuracy={score:.4f}, invalid={invalid}", flush=True)
        return score, records

    def improve(policy, records, round_id):
        errors = [
            {
                "question": r["question"],
                "prediction": r["prediction"],
                "reference": r["reference"]
            }
            for r in records
            if r["prediction"] != r["reference"]
        ][:12]

        request = (
            f"Create {CANDIDATES} different prompt policies for medical "
            "image yes/no question answering. "
            "Return ONLY a JSON array. Each object must contain exactly "
            "two nonempty string fields: answer_instruction and "
            "revision_instruction. Keep each field under 600 characters. "
            "The answerer receives the image and question. The reviser "
            "receives the image, question, and proposed answer. "
            "Both must output only yes or no. "
            "Improve general visual checking and revision behavior. "
            "Do not include specific sample questions or reference answers "
            "in the policies.\nCurrent policy:\n"
            + json.dumps(policy)
            + "\nDevelopment feedback is withheld for this control experiment. Propose general improvements without assuming the current policy is perfect.\n"
            + json.dumps([])
        )

        previous = []
        for path in sorted(OUT.glob("round_*_candidates.json")):
            previous.extend(json.loads(path.read_text(encoding="utf-8")))

        if previous:
            request += (
                "\nPreviously proposed policies; propose different "
                "visual checking or revision strategies, not merely "
                "synonym substitutions:\n"
                + json.dumps(previous)
            )

        # 最多修复一次 JSON，失败则停止，不编造候选
        for attempt in range(2):
            raw = generate(request, max_tokens=900)
            save(OUT / f"round_{round_id}_proposal_{attempt}.json",
                 {"raw": raw})
            try:
                clean = re.sub(
                    r"^```(?:json)?\s*|\s*```$", "", raw.strip()
                )
                options = json.loads(clean)
                if not isinstance(options, list) or len(options) != CANDIDATES:
                    raise ValueError("候选数量不正确")

                for option in options:
                    if not isinstance(option, dict):
                        raise ValueError("候选不是对象")
                    if set(option) != set(INITIAL):
                        raise ValueError("候选字段不正确")
                    if any(
                        not isinstance(v, str)
                        or not v.strip()
                        or len(v) > 2000
                        for v in option.values()
                    ):
                        raise ValueError("候选内容不合法")

                save(OUT / f"round_{round_id}_candidates.json", options)
                return options
            except (ValueError, TypeError) as exc:
                print("候选格式检查失败:", exc, flush=True)
                request += (
                    "\nYour previous response was invalid. "
                    "Return exactly the requested JSON array, no commentary."
                )

        raise RuntimeError("两次候选生成均失败，已保存原始输出")

    policy = dict(INITIAL)
    save(OUT / "initial_policy.json", policy)
    initial_score, _ = evaluate(policy, val, "initial_val")
    current_score = initial_score
    history = []
    start = time.perf_counter()

    for t in range(1, ROUNDS + 1):
        print(f"\n===== 第 {t}/{ROUNDS} 轮 =====", flush=True)

        _, records = evaluate(policy, dev, f"round_{t}_dev")
        options = improve(policy, records, t)

        best_policy = policy
        best_score = current_score
        scores = []

        for i, candidate in enumerate(options, 1):
            # 仅用开发集前4题检查输出协议，不依验证答案修补策略
            _, gate_records = evaluate(
                candidate,
                dev[:4],
                f"round_{t}_candidate_{i}_format_check"
            )

            if any(
                r["prediction"] == "invalid"
                for r in gate_records
            ):
                print(
                    "候选输出格式检查失败，跳过验证集",
                    flush=True
                )
                scores.append(None)
                continue

            score, _ = evaluate(
                candidate, val, f"round_{t}_candidate_{i}_val"
            )
            scores.append(score)
            if score > best_score:
                best_policy, best_score = candidate, score

        accepted = best_score > current_score
        history.append({
            "round": t,
            "previous_score": current_score,
            "candidate_scores": scores,
            "accepted": accepted,
            "selected_score": best_score
        })

        policy, current_score = best_policy, best_score
        save(OUT / f"round_{t}_selected_policy.json", policy)
        save(OUT / "history.json", history)
        print("接受新策略" if accepted else "拒绝更新，保留原策略", flush=True)

    save(OUT / "final_policy.json", policy)
    save(OUT / "summary.json", {
        "initial_val_accuracy": initial_score,
        "final_val_accuracy": current_score,
        "gain": current_score - initial_score,
        "calls": calls,
        "loop_seconds": time.perf_counter() - start,
        "test_evaluated": False,
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3
    })

    print("\n===== 小规模闭环完成 =====", flush=True)
    print("初始验证准确率:", initial_score, flush=True)
    print("最终验证准确率:", current_score, flush=True)
    print("模型调用数:", calls, flush=True)
    print("结果目录:", OUT, flush=True)
    print("测试集未运行；验证提升尚不能当作泛化提升。", flush=True)

if __name__ == "__main__":
    main()
