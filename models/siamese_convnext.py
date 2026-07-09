import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

class SiameseConvNeXtDamageModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        # 1. ConvNeXt encoder
        self.encoder = smp.encoders.get_encoder(
            name="tu-convnext_tiny",
            weights="imagenet",
            in_channels=3
        )
        
        # ⚠️ 여기서 핵심: out_channels를 안전하게 복사
        self.encoder_channels = list(self.encoder.out_channels)
        print("Original Encoder channels:", self.encoder_channels)

        # 2. feature fusion
        # 0이거나 너무 작은 채널 크기를 가질 수 있는 예외를 방지하기 위해 
        # 각 레이어의 출력 채널이 0보다 큰 경우에만 퓨전 층을 생성합니다.
        self.fusion = nn.ModuleList()
        for ch in self.encoder_channels:
            if ch > 0:
                self.fusion.append(nn.Conv2d(ch * 3, ch, kernel_size=1))
            else:
                self.fusion.append(nn.Identity()) # 채널이 0인 무의미한 레이어는 패스

        # 3. Decoder
        self.decoder = smp.decoders.unet.decoder.UnetDecoder(
            encoder_channels=self.encoder_channels,
            decoder_channels=(256, 128, 64, 32, 16),
            n_blocks=len(self.encoder_channels) - 1,
            attention_type=None
        )

        self.segmentation_head = nn.Conv2d(
            16,
            num_classes,
            kernel_size=1
        )

    def forward(self, pre_HR, post_img):
        if post_img.shape[-1] != pre_HR.shape[-1]:
            post_img = F.interpolate(
                post_img,
                size=pre_HR.shape[-2:],
                mode="bicubic",
                align_corners=False
            )

        # Siamese 특징 추출
        pre_features = self.encoder(pre_HR)
        post_features = self.encoder(post_img)

        fused = []
        for i in range(len(pre_features)):
            ch = self.encoder_channels[i]
            
            if ch == 0:
                fused.append(pre_features[i])
                continue
                
            diff = torch.abs(pre_features[i] - post_features[i])
            x = torch.cat([pre_features[i], post_features[i], diff], dim=1)
            
            x = self.fusion[i](x)
            fused.append(x)

        # ❌ 기존 에러 코드: x = self.decoder(*fused)
        # ⭕ 수정된 코드: 별표(*)를 제거하고 리스트 통째로 전달
        x = self.decoder(fused) 
        
        x = self.segmentation_head(x)

        return x