import os
import torch
from torch import nn
import numpy as np
import evaluate
from transformers import (
    SegformerForSemanticSegmentation,
    TrainingArguments,
    Trainer
)
# 导入你的自定义数据集加载器
from custom_datasets import SemanticSegmentationDataset

# ================= 1. 核心配置 =================
# 自动检测计算设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 【路径配置】：已适配你的工程目录结构
BASE_PATH = r"D:\duan\Desktop\work_space\Sewer_AI\segformer\huggingface"
TRAIN_SPLIT = os.path.join(BASE_PATH, "datasets_splits", "train.json")
VAL_SPLIT = os.path.join(BASE_PATH, "datasets_splits", "val.json")
OUTPUT_DIR = os.path.join(BASE_PATH, "segformer_b2_sewer_output")

# 【类别定义】：严格对应 change_mask.py
ID2LABEL = {
    0: "_background_",
    1: "ZW", 2: "JG", 3: "BX", 4: "CJ", 5: "PL",
    6: "SG", 7: "FZ", 8: "CK", 9: "TJ", 10: "QF", 11: "CR"
}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

# =================================================================
# 【关键战略决策区域】：PIXEL_COUNTS (像素统计)
# 已保留您填入的真实数据
# =================================================================
PIXEL_COUNTS = [
    1789787960,  # Class 0: _background_
    96479496,  # Class 1: ZW
    33617048,  # Class 2: JG
    12204231,  # Class 3: BX
    59497045,  # Class 4: CJ
    5326198,  # Class 5: PL
    8046445,  # Class 6: SG
    24286141,  # Class 7: FZ
    567869,  # Class 8: CK
    1691976,  # Class 9: TJ
    2363700,  # Class 10: QF
    333491  # Class 11: CR
]

# 自动计算 Class Weights (反比例频率加权算法)
total = sum(PIXEL_COUNTS)
frequency = np.array(PIXEL_COUNTS) / total
# 加上平滑项 1e-6 防止除以零
weights = 1.0 / (frequency + 1e-6)
# 归一化权重，使其均值为 1，避免梯度爆炸
weights = weights / np.mean(weights)
CLASS_WEIGHTS = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

print("=" * 40)
print("计算出的类别权重 (Class Weights):")
for idx, w in enumerate(CLASS_WEIGHTS):
    print(f"  Class {idx} ({ID2LABEL[idx]}): {w:.4f}")
print("=" * 40)


# ================= 2. 自定义 Trainer (重写 Loss 计算) =================
class WeightedSegformerTrainer(Trainer):
    """
    重写 Trainer 的 compute_loss 方法。
    原生 SegFormer 输出是 1/4 分辨率，且默认不带 Class Weights。
    这里我们要手动上采样并应用加权 CrossEntropy。
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")

        # 前向传播
        outputs = model(**inputs)
        logits = outputs.get("logits")

        # 关键步骤：SegFormer 的 logits 尺寸通常是输入尺寸的 1/4
        # 必须上采样回原图大小才能和 Label 计算 Loss
        upsampled_logits = nn.functional.interpolate(
            logits,
            size=labels.shape[-2:],  # (H, W)
            mode="bilinear",
            align_corners=False
        )

        # 定义加权 Loss 函数
        # ignore_index=255 是 HuggingFace 的标准
        loss_fct = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS, ignore_index=255)

        loss = loss_fct(upsampled_logits, labels)

        return (loss, outputs) if return_outputs else loss


# ================= 3. 评估指标 (mIoU) =================
metric = evaluate.load("mean_iou")


def compute_metrics(eval_pred):
    with torch.no_grad():
        logits, labels = eval_pred
        logits_tensor = torch.from_numpy(logits)

        # 同样需要上采样
        upsampled_logits = nn.functional.interpolate(
            logits_tensor,
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
        # 获取预测结果 (Argmax)
        pred_labels = upsampled_logits.argmax(dim=1)

        # 计算核心指标
        metrics = metric.compute(
            predictions=pred_labels.numpy(),
            references=labels,
            num_labels=len(ID2LABEL),
            ignore_index=255,
            reduce_labels=False,
        )

        result = {
            "mean_iou": metrics["mean_iou"],
            "mean_accuracy": metrics["mean_accuracy"]
        }
        return result


# ================= 4. 主函数 =================
def main():
    # A. 准备数据
    print(f"Loading datasets from {BASE_PATH}...")
    train_ds = SemanticSegmentationDataset(root_dir=BASE_PATH, split_file=TRAIN_SPLIT)
    val_ds = SemanticSegmentationDataset(root_dir=BASE_PATH, split_file=VAL_SPLIT)

    # B. 加载预训练模型
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    # C. 训练超参数配置
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=6e-5,
        num_train_epochs=50,
        per_device_train_batch_size=4,  # 显存不足请改2
        per_device_eval_batch_size=4,
        save_total_limit=2,

        # 【修正点】：将 evaluation_strategy 更名为 eval_strategy
        eval_strategy="steps",
        # 【新增】：显式设置 save_strategy 以匹配 eval_strategy
        save_strategy="steps",

        eval_steps=100,
        save_steps=100,
        logging_steps=10,
        remove_unused_columns=False,
        push_to_hub=False,
        load_best_model_at_end=True,
        metric_for_best_model="mean_iou",
        fp16=True,
        dataloader_num_workers=0,
        warmup_steps=500
    )

    # D. 实例化 Trainer
    trainer = WeightedSegformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    # E. 开始训练
    print("\nCEO，所有系统准备就绪。引擎点火。Training started...")
    trainer.train()

    # F. 保存最终模型
    trainer.save_model(os.path.join(OUTPUT_DIR, "final_model"))
    print(f"\n训练任务完成！模型已保存至: {os.path.join(OUTPUT_DIR, 'final_model')}")


if __name__ == "__main__":
    main()