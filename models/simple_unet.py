import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

class HighResDisasterAssessmentModel(nn.Module):
    def __init__(self, num_classes=4):
        super(HighResDisasterAssessmentModel, self).__init__()
        
        # pre_HR(256x256, 3채널) + 늘어난 post_img(256x256, 3채널) = 6채널 입력 고정
        # 모든 연산은 256x256 해상도 체급에서 이루어집니다.
        # self.base_model = smp.Unet(
        #     # encoder_name="resnet34",        # 표준 베이스라인 백본
        #     # encoder_weights="imagenet",     # 이미지넷 가중치 사용
        #     encoder_name="tu-mit_b2", # timm 내장 SegFormer 백본 (b0~b5 선택 가능)
        #     encoder_weights=True,                  # 사전학습 가중치 사용            
        #     in_channels=6,                  # 6채널 입력
        #     classes=num_classes,            # 4-Class (0~3)
        #     activation=None
        # )
        self.base_model = smp.MAnet(
            encoder_name="tu-convnext_tiny",
            encoder_weights=True,
            in_channels=6,
            classes=num_classes,
            activation=None
        )

    def forward(self, pre_HR, post_img):
        # [핵심] 입력받은 post_img가 64x64(LR)라면, pre_HR(256x256)과 체급을 맞추기 위해
        # 인코더 내부 연산 전에 먼저 Bicubic 보간법으로 256x256으로 늘립니다.
        if post_img.shape[-1] != pre_HR.shape[-1]:
            post_upsampled = nn.functional.interpolate(
                post_img, size=pre_HR.shape[-2:], mode='bicubic', align_corners=True
            )
        else:
            # 나중에 SR 모델을 거쳐 이미 256x256으로 늘어난 영상이 들어오면 그대로 사용합니다.
            post_upsampled = post_img

        # 1. 고해상도 pre_HR(256x256)과 늘려놓은 post_upsampled(256x256)를 채널 축으로 결합
        x = torch.cat([pre_HR, post_upsampled], dim=1) # 최종 셰이프: (Batch, 6, 256, 256)
        
        # 2. 온전한 고해상도 상태 그대로 U-Net 통과
        logits = self.base_model(x) # 최종 출력: (Batch, 4, 256, 256)
        
        return logits