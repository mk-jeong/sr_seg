import torch
import torch.nn as nn
import torch.nn.functional as F

class AdvancedImbalancedLoss(nn.Module):
    def __init__(self, num_classes=4, dice_weight=0.5, ce_weight=0.5, device="cuda"):
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

        # 1. Cross Entropy 가중치 (기존 구조 유지)
        self.class_weights = torch.tensor(
            [1.0, 3.0, 20.0, 8.0], 
            dtype=torch.float32, 
            device=device
        )
        
        # 2. 클래스별 가중치 (기존 구조 유지)
        self.dice_class_weights = torch.tensor(
            [1.0, 1.0, 2.5, 1.5], 
            dtype=torch.float32, 
            device=device
        )

        # 3. 뇌절 방지용 Tversky 하이퍼파라미터 추가
        self.alpha = 0.4  # FP(과잉 검출) 페널티 비율
        self.beta = 0.6   # FN(미검출) 페널티 비율 (약간만 더 강조)

    def forward(self, y_pred, y_true):
        # Cross Entropy 계산 (기존과 동일)
        ce_loss = F.cross_entropy(y_pred, y_true, weight=self.class_weights, reduction="mean")

        # 원-핫 인코딩 및 디멘션 변경 (기존과 동일)
        probs = F.softmax(y_pred, dim=1)
        targets = F.one_hot(y_true, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets, dims)
        
        # ⚠️ Tversky 구현을 위해 FP와 FN을 분리해서 계산합니다.
        fps = torch.sum(probs * (1 - targets), dims)
        fns = torch.sum((1 - probs) * targets, dims)

        # ⭕ [핵심 수식 변경] 뇌절하지 않도록 alpha와 beta가 균형을 잡습니다.
        tversky_score = (intersection + 1e-5) / (intersection + self.alpha * fps + self.beta * fns + 1e-5)
        tversky_loss_per_class = 1 - tversky_score

        # 스케일 정상화를 위한 가중합 평균 계산
        tversky_loss = torch.sum(tversky_loss_per_class * self.dice_class_weights) / torch.sum(self.dice_class_weights)

        # 최종 결합
        loss = (self.ce_weight * ce_loss) + (self.dice_weight * tversky_loss)
        return loss