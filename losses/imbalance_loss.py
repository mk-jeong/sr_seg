# import torch
# import torch.nn as nn
# import segmentation_models_pytorch as smp

# class HighlyImbalancedLoss(nn.Module):
#     """
#     smp 내부의 복잡한 가중치 브로드캐스팅 에러를 원천 차단하기 위해,
#     Loss 계산 이후 직접 가중치 마스크를 적용하는 최적화 복합 손실함수
#     """
#     def __init__(self, num_classes=4, dice_w=0.4, focal_w=0.6, device="cuda"):
#         super(HighlyImbalancedLoss, self).__init__()
        
#         # 🎯 실제 측정된 train_ds 분포의 역수 기반 가중치 매핑
#         # self.class_weights = torch.FloatTensor([1.0, 22.6, 123.1, 43.0]).to(device)
#         self.class_weights = torch.FloatTensor([0.1, 10.0, 300.0, 100.0]).to(device)

#         # [에러 해결 Point]: 라이브러리 내부 함수에 가중치 인자(weight, alpha)를 주지 않고 순수하게 선언합니다.
#         self.dice_loss_fn = smp.losses.DiceLoss(mode="multiclass", classes=num_classes)
#         self.focal_loss_fn = smp.losses.FocalLoss(mode="multiclass")
        
#         self.dice_w = dice_w
#         self.focal_w = focal_w

#     def forward(self, y_pred, y_true):
#         # y_pred: [B, 4, 256, 256] (모델 출력 Logits)
#         # y_true: [B, 256, 256] (0~3 정수형 정답 마스크)
        
#         # 1. 기본 픽셀별/영역별 손실 계산
#         loss_dice = self.dice_loss_fn(y_pred, y_true)
#         loss_focal = self.focal_loss_fn(y_pred, y_true)
        
#         # 2. [가중치 수동 제어]: 정답 마스크 규격[B, 256, 256]에 맞게 픽셀별 맵 생성
#         # 타깃 마스크의 값(0,1,2,3)을 인덱스로 삼아 픽셀 위치마다 알맞은 가중치(1.0, 22.6 등)를 뿌려줍니다.
#         weight_mask = self.class_weights[y_true] # 크기: [B, 256, 256]
        
#         # 3. 계산된 기본 오차에 가중치 마스크 적용 후 평균 스케일링
#         # 이 방식을 쓰면 차원 불일치 에러를 100% 방지할 수 있습니다.
#         balanced_dice = loss_dice * weight_mask.mean()
#         balanced_focal = loss_focal * weight_mask.mean()
        
#         # 4. 최종 결합 및 반환
#         return (self.dice_w * balanced_dice) + (self.focal_w * balanced_focal)

import torch
import torch.nn as nn
import torch.nn.functional as F

class HighlyImbalancedLoss(nn.Module):
    """
    smp 내부의 ignore_index 버그(nan)를 완전히 우회하기 위해
    파이토치 기본 내장 연산으로만 정교하게 설계한 불균형 저격 손실함수
    """
    def __init__(self, num_classes=4, dice_w=0.4, focal_w=0.6, ignore_index=0, device="cuda"):
        super(HighlyImbalancedLoss, self).__init__()
        
        self.ignore_index = ignore_index
        self.dice_w = dice_w
        self.focal_w = focal_w
        
        # 🎯 배경(0)은 무시하므로 0.0 처리, 1(무손상), 2(경미), 3(심각)에 가중치 매핑
        self.class_weights = torch.FloatTensor([0.0, 1.0, 15.0, 5.0]).to(device)

    # def forward(self, y_pred, y_true):
    #     # y_pred: [B, 4, H, W] -> 크로스 엔트로피를 위해 채널 축을 뒤로 밀어줍니다.
    #     # [B, 4, H, W] -> [B, H, W, 4] -> [-1, 4]
    #     logits = y_pred.permute(0, 2, 3, 1).contiguous().view(-1, 4)
    #     targets = y_true.view(-1)
        
    #     # 1. 픽셀별 CrossEntropy 계산 (ignore_index=0이 파이토치 내장이라 완벽히 안전함)
    #     ce_loss = F.cross_entropy(
    #         logits, 
    #         targets, 
    #         weight=self.class_weights, 
    #         ignore_index=self.ignore_index,
    #         reduction='mean'
    #     )
        
    #     # 2. 영역 균형을 위한 Masked Dice Loss 직접 구현 (nan 방지 부드러운 스케일링)
    #     # 예측값에 Softmax 적용
    #     probs = F.softmax(logits, dim=-1)
        
    #     # 원핫 인코딩으로 타깃 분리 [포맷: N, 4]
    #     targets_one_hot = F.one_hot(targets, num_classes=4).float()
        
    #     # 배경(0) 제외한 건물 클래스(1, 2, 3)만 슬라이싱하여 Dice 계산
    #     # 이 방식을 쓰면 분모에 전체 픽셀이 다 고려되므로 절대 nan이 나지 않습니다.
    #     p = probs[:, 1:]
    #     t = targets_one_hot[:, 1:]
        
    #     # 0번(배경)을 자르지 않고 전 클래스(0, 1, 2, 3)를 통째로 Dice 계산에 넣습니다.
    #     intersection = (probs * targets_one_hot).sum(dim=0)
    #     cardinality = probs.sum(dim=0) + targets_one_hot.sum(dim=0)
    #     dice_loss = (1.0 - (2.0 * intersection + 1e-5) / (cardinality + 1e-5)).mean()

    #     # intersection = (p * t).sum(dim=0)
    #     # cardinality = p.sum(dim=0) + t.sum(dim=0)
        
    #     # # 각 클래스별 dice 오차 계산 후 평균 (eps=1e-5로 안전장치)
    #     # dice_loss = (1.0 - (2.0 * intersection + 1e-5) / (cardinality + 1e-5)).mean()
        
    #     # 만약 데이터가 너무 깨끗해서 생긴 예외 상황 방어벽
    #     if torch.isnan(ce_loss): ce_loss = torch.tensor(0.0, device=y_pred.device, requires_grad=True)
    #     if torch.isnan(dice_loss): dice_loss = torch.tensor(0.0, device=y_pred.device, requires_grad=True)

    #     # 3. 최종 결합 (Focal 역할을 내장 Weighted CE가 대신 수행하며 훨씬 안정적으로 변함)
    #     return (self.dice_w * dice_loss) + (self.focal_w * ce_loss)
    

    def forward(self, y_pred, y_true):
        logits = y_pred.permute(0, 2, 3, 1).contiguous().view(-1, 4)
        targets = y_true.view(-1)
        
        # 1. 손상 분류용 Masked CELoss (배경 무시, 15배 부스팅 유지)
        ce_loss = F.cross_entropy(
            logits, targets, weight=self.class_weights, ignore_index=self.ignore_index, reduction='mean'
        )
        
        # 2. 건물 위치 복구용 Dice Loss 개조 (배경과 건물의 경계선 파워 강화)
        probs = F.softmax(logits, dim=-1)
        targets_one_hot = F.one_hot(targets, num_classes=4).float()
        
        intersection = (probs * targets_one_hot).sum(dim=0)
        cardinality = probs.sum(dim=0) + targets_one_hot.sum(dim=0)
        
        # [클래스별 Dice Loss 분리]
        # 1e-5는 분모가 0이 되어 nan이 나는 것을 방지하는 안전장치
        class_dice_errors = 1.0 - (2.0 * intersection + 1e-5) / (cardinality + 1e-5)
        
        # 🎯 [핵심 변경]: Dice Loss 내에서도 배경(0)과 건물(1,2,3)의 형태를 확실히 잡도록 
        # 형태학적 가중치를 별도로 부여합니다. (배경과 무손상 건물 위치 파워 업)
        # 배경(0) 매칭 오차와 건물 존재 여부를 강하게 규제합니다.
        dice_weights = torch.FloatTensor([2.0, 1.0, 1.0, 1.0]).to(y_pred.device)
        dice_loss = (class_dice_errors * dice_weights).mean()
        
        if torch.isnan(ce_loss): ce_loss = torch.tensor(0.0, device=y_pred.device, requires_grad=True)
        if torch.isnan(dice_loss): dice_loss = torch.tensor(0.0, device=y_pred.device, requires_grad=True)

        # 🎯 [계수 조정]: 기존 dice_w=0.4, focal_w=0.6 구조에서
        # 위치를 잡는 Dice의 힘을 조금 더 실어주기 위해 0.5 : 0.5 밸런스로 노트북 선언부와 매칭하거나,
        # 아래 반환 단계에서 Dice의 절대적 비중을 살짝 높여줍니다.
        return (0.5 * dice_loss) + (0.5 * ce_loss)