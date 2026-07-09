import torch
import torch.nn as nn
import torch.nn.functional as F


class HighlyImbalancedLoss(nn.Module):
    """
    Baseline용 Damage Segmentation Loss

    구성:
    - Weighted Cross Entropy:
        클래스 불균형 보정
    - Class Weighted Dice:
        작은 damage 영역 보정

    Metric:
    Total = 0.3 * Location F1 + 0.7 * Damage F1
    """

    def __init__(
        self,
        num_classes=4,
        dice_weight=0.5,
        ce_weight=0.5,
        device="cuda"
    ):
        super().__init__()

        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight


        # ===============================
        # Class imbalance weighting
        #
        # 0 : background
        # 1 : no-damage
        # 2 : minor
        # 3 : major
        #
        # minor가 가장 부족하므로 크게 증가
        # ===============================

        self.class_weights = torch.tensor(
            [
                1.0,   # background
                3.0,   # no damage
                20.0,  # minor damage
                8.0    # major damage
            ],
            # [1.0, 2.0, 15.0, 6.0],
            dtype=torch.float32,
            device=device
        )


    def forward(self, y_pred, y_true):

        """
        y_pred:
            [B,4,H,W] logits

        y_true:
            [B,H,W]
            values: 0~3
        """


        B, C, H, W = y_pred.shape


        # =================================
        # Weighted Cross Entropy
        # =================================

        ce_loss = F.cross_entropy(
            y_pred,
            y_true,
            weight=self.class_weights,
            reduction="mean"
        )


        # =================================
        # Weighted Dice Loss
        # =================================

        probs = F.softmax(
            y_pred,
            dim=1
        )


        targets = F.one_hot(
            y_true,
            num_classes=self.num_classes
        )

        # B,H,W,C -> B,C,H,W
        targets = targets.permute(
            0,3,1,2
        ).float()



        # class별 Dice

        dims = (
            0,
            2,
            3
        )


        intersection = torch.sum(
            probs * targets,
            dims
        )


        cardinality = torch.sum(
            probs + targets,
            dims
        )


        dice_score = (
            2.0 * intersection + 1e-5
        ) / (
            cardinality + 1e-5
        )


        dice_loss_per_class = 1 - dice_score



        # Dice weighting
        #
        # background는 위치 때문에 유지
        # minor 강조

        dice_class_weights = torch.tensor(
            [
                1.0,
                1.0,
                2.5,
                1.5
            ],
            
            device=y_pred.device
        )


        dice_loss = torch.mean(
            dice_loss_per_class *
            dice_class_weights
        )


        loss = (
            self.ce_weight * ce_loss
            +
            self.dice_weight * dice_loss
        )


        return loss