import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

# 1. 하이퍼파라미터 정의
NUM_CLASSES = 4
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. 개별 손실 함수 선언
# smp의 손실 함수들은 다중 클래스(multiclass) 모드를 완벽히 지원합니다.
dice_loss_fn = smp.losses.DiceLoss(mode="multiclass", classes=NUM_CLASSES)
focal_loss_fn = smp.losses.FocalLoss(mode="multiclass")

# 3. 두 Loss를 결합한 커스텀 Loss 클래스 정의
class FocalDiceLoss(nn.Module):
    def __init__(self, dice_weight=0.5, focal_weight=0.5):
        super(FocalDiceLoss, self).__init__()
        self.dice = dice_loss_fn
        self.focal = focal_loss_fn
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, y_pred, y_true):
        # y_pred: [B, 4, H, W] (모델의 Raw 출력 Logits)
        # y_true: [B, H, W] (0, 1, 2, 3 정수 라벨 마스크)
        
        loss_dice = self.dice(y_pred, y_true)
        loss_focal = self.focal(y_pred, y_true)
        
        # 가중 합산 (보통 0.5 : 0.5나 0.4 : 0.6 정도로 균형을 맞춥니다)
        return (self.dice_weight * loss_dice) + (self.focal_weight * loss_focal)


