import torch
import torch.nn as nn
import torch.nn.functional as F

class BuildingFocusedImbalancedLoss(nn.Module):
    def __init__(self, num_classes=4, dice_weight=0.5, ce_weight=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

        # 텐서를 일반 파라미터로 선언합니다. (device 인자 제외)
        self.class_weights = torch.tensor([0.1, 2.0, 15.0, 6.0], dtype=torch.float32)
        # self.class_weights = torch.tensor([0.1, 1.5, 10.0, 4.0], dtype=torch.float32)
        self.dice_class_weights = torch.tensor([1.0, 4.0, 1.5], dtype=torch.float32)
        # self.dice_class_weights = torch.tensor([1.0, 2.5, 1.2], dtype=torch.float32)

    def forward(self, y_pred, y_true):
        # 💡 [핵심 추가] 입력받은 y_pred가 있는 디바이스(예: cuda:0)를 동적으로 알아내어 가중치를 이동시킵니다.
        device = y_pred.device
        self.class_weights = self.class_weights.to(device)
        self.dice_class_weights = self.dice_class_weights.to(device)

        # =================================================================
        # 1. Weighted Cross Entropy
        # =================================================================
        ce_loss = F.cross_entropy(y_pred, y_true, weight=self.class_weights, reduction="mean")

        # =================================================================
        # 2. 건물 마스크 기반 전용 Dice Loss
        # =================================================================
        probs = F.softmax(y_pred, dim=1)
        targets = F.one_hot(y_true, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        building_mask = (y_true > 0).unsqueeze(1).float()

        probs_crop = probs[:, 1:, :, :] * building_mask
        targets_crop = targets[:, 1:, :, :] * building_mask

        dims = (0, 2, 3)
        intersection = torch.sum(probs_crop * targets_crop, dim=dims)
        cardinality = torch.sum(probs_crop + targets_crop, dim=dims)

        dice_score = (2.0 * intersection + 1e-5) / (cardinality + 1e-5)
        dice_loss_per_class = 1 - dice_score

        # 스케일 보정 평균 계산
        dice_loss = torch.sum(dice_loss_per_class * self.dice_class_weights) / torch.sum(self.dice_class_weights)

        # =================================================================
        # 3. 최종 결합
        # =================================================================
        loss = (self.ce_weight * ce_loss) + (self.dice_weight * dice_loss)
        return loss