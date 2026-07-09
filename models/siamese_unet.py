import torch
import torch.nn as nn
import torch.nn.functional as F

class SatelliteSpatialAttention(nn.Module):
    """위성 전/후 이미지의 변화(손상) 국소 부위에 집중하도록 만드는 위성 특화 어텐션"""
    def __init__(self):
        super(SatelliteSpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 채널 방향으로 평균과 최대값을 뽑아 공간 정보 압축
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        compact = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(compact))

class SatelliteSpecificSiamUNet(nn.Module):
    def __init__(self, num_classes=4):
        super(SatelliteSpecificSiamUNet, self).__init__()
        
        # 가벼운 위성 이미지 피처 추출기 (Siamese 구조로 가중치 공유)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # 위성 도메인 전용 어텐션 융합 모듈
        self.spatial_attention = SatelliteSpatialAttention()
        
        # 어텐션이 적용된 피처를 융합하는 레이어
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # 최종 세그멘테이션 헤드 [배경, 경미, 중증, 심각]
        self.classifier = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, img_pre, img_post):
        # img_pre : [B, 3, 256, 256]
        # img_post: [B, 3, 64, 64] -> 계획하신 대로 우선 사이즈만 업샘플링하여 맞춤
        img_post_up = F.interpolate(img_post, size=(256, 256), mode='bilinear', align_corners=False)
        
        # 1. Siamese 구조로 전/후 위성 이미지 각각 고유 특징 추출
        feat_pre = self.encoder(img_pre)
        feat_post = self.encoder(img_post_up)
        
        # 2. 두 특징을 결합 [B, 128, 256, 256]
        combined = torch.cat([feat_pre, feat_post], dim=1)
        
        # 3. 위성 도메인 특화 공간 어텐션 적용 (재해 피해가 집중된 픽셀 영역 가중치 부여)
        attention_map = self.spatial_attention(combined)
        fused_feat = combined * attention_map
        
        # 4. 채널 압축 및 분류
        out = self.fusion_conv(fused_feat)
        logits = self.classifier(out)
        
        return logits

# --- 즉시 구동 테스트 ---
# if __name__ == "__main__":
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model = SatelliteSpecificSiamUNet(num_classes=4).to(device)
#     model.eval()
    
#     # 현재 빌드해두신 데이터셋 구조 그대로 인입
#     dummy_pre = torch.randn(2, 3, 256, 256).to(device)
#     dummy_post = torch.randn(2, 3, 64, 64).to(device)
    
#     with torch.no_grad():
#         output = model(dummy_pre, dummy_post)
#         print(f"위성 도메인 특화 Attention-Siamese Baseline 출력 완료")
#         print(f"출력 텐서 크기: {output.shape}") # [2, 4, 256, 256]