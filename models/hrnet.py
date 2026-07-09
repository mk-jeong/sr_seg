import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

class SiameseHRNetDamageModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        # 1. 🌟 HRNet 백본 인코더 정의 (timm 연동 모델)
        self.encoder = smp.encoders.get_encoder(
            name="tu-hrnet_w32",
            weights="imagenet",
            in_channels=3
        )
        
        # out_channels를 추출해서 채널 정보를 안전하게 리스트로 복사
        # tu-hrnet_w32의 경우 출력 채널이 보통 (3, 32, 64, 128, 256) 형태로 잡힙니다.
        self.encoder_channels = list(self.encoder.out_channels)
        print("HRNet Encoder channels:", self.encoder_channels)

        # 2. Feature Fusion (전후 이미지 특징 + 차이 매핑 층)
        self.fusion = nn.ModuleList()
        for ch in self.encoder_channels:
            if ch > 0:
                self.fusion.append(nn.Conv2d(ch * 3, ch, kernel_size=1))
            else:
                self.fusion.append(nn.Identity())

        # 3. UNet Decoder & Head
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
        # 해상도 맞추기
        if post_img.shape[-1] != pre_HR.shape[-1]:
            post_img = F.interpolate(
                post_img,
                size=pre_HR.shape[-2:],
                mode="bicubic",
                align_corners=False
            )

        # Siamese 구조로 전/후 이미지 특징 각각 추출
        pre_features = self.encoder(pre_HR)
        post_features = self.encoder(post_img)

        fused = []
        for i in range(len(pre_features)):
            ch = self.encoder_channels[i]
            
            if ch == 0:
                fused.append(pre_features[i])
                continue
                
            # 두 이미지의 차이(절댓값) 계산
            diff = torch.abs(pre_features[i] - post_features[i])
            # [전, 후, 차이] 결합 -> 채널이 ch * 3 이 됨
            x = torch.cat([pre_features[i], post_features[i], diff], dim=1)
            
            # 1x1 Conv로 다시래 원래 채널 크기(ch)로 압축
            x = self.fusion[i](x)
            fused.append(x)

        # 디코더에 리스트 통째로 전달
        x = self.decoder(fused) 
        x = self.segmentation_head(x)

        return x