# 片段级中文仇恨言论四元组抽取（Qwen3-8B LoRA 微调）

本仓库提供：

- `train_qwen_lora.py`：基于 `transformers + peft` 的 LoRA/QLoRA（可选）监督微调脚本
- `predict.py`：对 `test1.json / test2.json` 生成提交文件（每行一个预测，行尾带 `[END]`）
- `evaluate.py`：在带标签的 JSON（如 `train.json`）上做本地 hard/soft F1 评估（方便自测）
- `select_best_checkpoint.py`：在验证集上按 **avg F1**（(hard+soft)/2）挑选最佳 checkpoint，并导出 `adapter_best/` 便于推理提分

## 数据格式

- `train.json`：`[{id, content, output}, ...]`
- `test1.json/test2.json`：`[{id, content}, ...]`
- `output` 字段与提交格式一致：`Target | Argument | Targeted Group | Hateful [END]`，多四元组用 ` [SEP] `。

## PAI-DSW（modelscope 镜像）训练配置步骤

以下以镜像 `modelscope:1.34.0-pytorch2.9.1-gpu-py311-cu124-ubuntu22.04` 为例。

### 1) 准备代码与数据

把本目录（含 `train.json/test1.json/test2.json`）上传/同步到 DSW 工作目录。

### 2) 安装依赖

在 DSW Terminal 中执行：

```bash
pip install -U pip
pip install -r requirements.txt
```

如需 QLoRA（`--use_4bit`），再安装 bitsandbytes（若安装失败就不要开 4bit，直接 LoRA fp16/bf16 跑）：

```bash
pip install bitsandbytes
```

### 3) 下载/准备基座模型（Qwen3-8B）

你可以把模型放到本地目录，然后用 `--model_name_or_path` 指向该目录。

在 DSW 上常见做法是用 ModelScope 下载（示例）：

```bash
python - <<'PY'
from modelscope import snapshot_download
model_dir = snapshot_download("Qwen/Qwen3-8B")
print(model_dir)
PY
```

把上面打印出的 `model_dir` 当作真实路径使用（不要保留占位符 `/path/to/...`），例如：

```bash
export MODEL_DIR="/path/to/Qwen3-8B"
```

也可以一条命令直接设置：

```bash
export MODEL_DIR="$(python - <<'PY'
import contextlib
import io
from modelscope import snapshot_download

buf = io.StringIO()
with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
    model_dir = snapshot_download("Qwen/Qwen3-8B")
print(model_dir)
PY
)"
echo "MODEL_DIR=$MODEL_DIR"
ls "$MODEL_DIR"
```

### 4) 开始微调（LoRA）

单卡示例（更省显存建议加 `--gradient_checkpointing`）：

```bash
# 可选：避免 Triton 首次运行时提示 `df: ~/.triton/autotune: No such file or directory`
mkdir -p ~/.triton/autotune

CUDA_VISIBLE_DEVICES=0 \
python train_qwen_lora.py \
  --model_name_or_path "$MODEL_DIR" \
  --train_file train.json \
  --output_dir outputs/qwen3-8b-lora \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 2e-4 \
  --max_length 1024 \
  --gradient_checkpointing
```

可选的“更偏冲榜”的训练重采样（需要你在验证集上确认收益；更偏 recall，可能牺牲一点稳定性）：

```bash
python train_qwen_lora.py ... \
  --val_ratio 0.1 \
  --use_weighted_sampling \
  --ws_hate_boost 1.2 \
  --ws_multiquad_boost 1.6 \
  --model_name_or_path "$MODEL_DIR" \
  --train_file train.json \
  --output_dir outputs/qwen3-8b-lora \
  --num_train_epochs 5 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --max_length 1024 \
  --gradient_checkpointing
```

训练脚本默认会：

- 对 `train.json` 的 gold 输出做轻量清洗（修正已知 typo，如 `Sexis -> Sexism`；并做格式/标签标准化），可用 `--no-clean_gold` 关闭
- 默认会把 gold 的 Target/Argument 轻度“贴回原文子串”（仅在相似度足够高时生效），减少少量标注噪声对 hard match 的破坏；可用 `--no-snap_gold_spans_to_source` 关闭
- 用更稳定的 `--val_strategy stratified` 划分验证集（同时会在 `output_dir` 下写 `train_ids.json/val_ids.json` 以便复现实验）
- 写出 `group_order.json`（可选的多标签顺序先验）到 `output_dir/` 与 `adapter/`，需要时可在推理中用 `--no-preserve_group_order` 启用
- 可选启用 `--use_weighted_sampling` 对“含仇恨/多四元组”样本做重采样（更偏 recall，可能牺牲一点稳定性），并用 `--ws_hate_boost/--ws_multiquad_boost` 控制力度

如果你确认 bitsandbytes 可用，可以尝试 QLoRA：

```bash
python train_qwen_lora.py ... --use_4bit
```

训练结束后，LoRA adapter 会保存在 `outputs/qwen3-8b-lora/`。
更推荐使用脚本保存的干净推理目录：`outputs/qwen3-8b-lora/adapter/`（训练过程的 checkpoint 会放到 `outputs/qwen3-8b-lora/checkpoints/`，最佳 checkpoint 路径会写入 `outputs/qwen3-8b-lora/best_checkpoint.txt`）。

> 提分建议：`best_checkpoint.txt` 默认按 `eval_loss` 选，未必对应比赛分数。
> 推荐再跑一次 `select_best_checkpoint.py` 按 **avg F1** 从有限个 checkpoint 中挑一个最佳，并导出 `adapter_best/` 用于最终提交。

⚠️ 重要：`select_best_checkpoint.py` 的解码参数（如 `--num_beams/--do_sample/--temperature/--top_p/--max_new_tokens`）
需要与最终 `predict.py` 提交时保持一致；否则你可能会在验证集上选到“对 beam=2 最好”的 checkpoint，但提交时用 beam=1 导致排名反转。
另外，`select_best_checkpoint.py` 已支持与 `predict.py` 一致的 `--max_retries`（仅对解析失败样本重试），建议两边也保持一致。

```bash
python select_best_checkpoint.py \
  --model_name_or_path "$MODEL_DIR" \
  --run_dir outputs/qwen3-8b-lora \
  --train_file train.json \
  --batch_size 8 \
  --num_beams 1 \
  --max_retries 1 \
  --snap_gold_spans_to_source \
  --select_metric avg
```

运行后会写出：

- `outputs/qwen3-8b-lora/best_by_f1.json`
- `outputs/qwen3-8b-lora/adapter_best/`（建议推理用这个）

### 5) 生成 test1 提交文件（2000 行）

```bash
python predict.py \
  --model_name_or_path "$MODEL_DIR" \
  --adapter_path outputs/qwen3-8b-lora/adapter_best \
  --input_json test1.json \
  --output_txt submit.txt \
  --batch_size 8 \
  --max_new_tokens 128 \
  --num_beams 1
```

推理脚本默认启用一些“对齐评测”的后处理（可显著减少格式错误并提升 hard match）：

- 自动加载 `adapter_path/group_order.json`（用于标签标准化；多标签顺序默认保持模型输出，可用 `--no-preserve_group_order` 开启重排）
- `--snap_spans_to_source`：把 Target/Argument 轻度“贴回原文子串”（默认关闭；可在验证集上对比开启/关闭）
- `--heuristic_group_fallback`：在输出为 hate 但 group 缺失时，用关键词做弱兜底
- `--max_retries`：只对极少数“解析失败”的样本做一次重试（默认 1 次）

> 冲榜建议（工程经验）：优先把“格式正确率”和“span 子串复制”做到极致。
> 1) 先固定一套提交解码参数（beam / sample / max_new_tokens）。
> 2) 所有对比（选 ckpt / 本地评估 / 最终提交）都严格复用同一套参数。
> 3) 再分别对比 `--snap_spans_to_source` 与 `--no-preserve_group_order` 的开关组合，选验证集上更高的那一套。

检查行数（必须有行尾换行，`wc -l` 应为 2000）：

```bash
wc -l submit.txt
tail -n 1 submit.txt
```

然后把 `submit.txt` 上传到天池即可。

如果你发现 `submit.txt` 行数远大于 2000（通常是旧版推理脚本把 prompt/多行输出也写进去了），可以用脚本快速修复为严格 2000 行：

```bash
python repair_submit.py --input_txt submit.txt --output_txt submit_fixed.txt --expected_lines 2000
wc -l submit_fixed.txt
```

### 6) 本地自测评估（可选）

先对 `train.json` 做预测：

```bash
python predict.py \
  --model_name_or_path "$MODEL_DIR" \
  --adapter_path outputs/qwen3-8b-lora/adapter_best \
  --input_json train.json \
  --output_txt train_pred.txt
```

再评估 hard/soft F1：

```bash
python evaluate.py \
  --gold_json train.json \
  --pred_txt train_pred.txt \
  --normalize_pred \
  --group_order_path outputs/qwen3-8b-lora/adapter_best/group_order.json
```

> 说明：`evaluate.py` 默认也会对 gold 做轻量归一（主要是修正 `train.json` 中已知的 `Sexis` 之类 typo），以免本地评测被噪声标签拖累；可用 `--no-normalize_gold` 关闭。
