import os
import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
import lpips

def load_image_for_skimage(path):
    """skimage 메트릭용 이미지 로드 (RGB, uint8)"""
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def load_image_for_lpips(path, device):
    """LPIPS용 이미지 로드 및 전처리 ([1, 3, H, W], [-1, 1] range)"""
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # [H, W, C] -> [C, H, W] -> 0~1 normalize
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    # 0~1 range -> -1~1 range (LPIPS 기준 표준화)
    img_tensor = (img_tensor - 0.5) * 2.0
    # Batch 차원 추가 및 디바이스 이동 [1, 3, H, W]
    return img_tensor.unsqueeze(0).to(device)

def calculate_metrics(gt_dir, sr_dir):
    # GPU 가능 여부 체크 (LPIPS 가속용)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # LPIPS 알렉스넷 백본 로드 (vgg 모드도 가능)
    loss_fn_lpips = lpips.LPIPS(net='alex').to(device)
    loss_fn_lpips.eval() # 평가 모드 고정
    
    gt_files = sorted(os.listdir(gt_dir))
    
    psnr_list = []
    ssim_list = []
    lpips_list = []
    valid_count = 0
    
    print("\n--- 이미지별 메트릭 계산 시작 ---")
    for file_name in gt_files:
        gt_path = os.path.join(gt_dir, file_name)
        sr_path = os.path.join(sr_dir, file_name)
        
        # SR 폴더에 대응되는 파일이 있는지 확인
        if not os.path.exists(sr_path):
            continue
            
        # 1. 이미지 로드
        img_gt_sk = load_image_for_skimage(gt_path)
        img_sr_sk = load_image_for_skimage(sr_path)
        
        if img_gt_sk is None or img_sr_sk is None:
            continue
            
        # 크기 정렬 확인 (혹시 모를 에러 방지)
        if img_gt_sk.shape != img_sr_sk.shape:
            # 해상도가 다르면 GT 크기(256x256)에 맞춰 리사이즈
            img_sr_sk = cv2.resize(img_sr_sk, (img_gt_sk.shape[1], img_gt_sk.shape[0]))
            
        # 2. PSNR & SSIM 계산 (skimage는 channel_axis 명시 필요)
        psnr_val = psnr_metric(img_gt_sk, img_sr_sk, data_range=255)
        ssim_val = ssim_metric(img_gt_sk, img_sr_sk, data_range=255, channel_axis=2)
        
        # 3. LPIPS 계산 (PyTorch 텐서 입력 필요)
        img_gt_lp = load_image_for_lpips(gt_path, device)
        img_sr_lp = load_image_for_lpips(sr_path, device)
        
        with torch.no_grad():
            lpips_val = loss_fn_lpips(img_gt_lp, img_sr_lp).item()
            
        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)
        lpips_list.append(lpips_val)
        valid_count += 1
        
        print(f"[{valid_count}] {file_name} -> PSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f} | LPIPS: {lpips_val:.4f}")
        
    if valid_count == 0:
        print("비교할 수 있는 매칭된 이미지 파일이 없습니다. 파일명을 확인해 주세요.")
        return

    # 4. 전체 평균 출력
    print("\n==========================================")
    print(f" 최종 결과 요약 (총 {valid_count}장 평균)")
    print("==========================================")
    print(f" Avg PSNR  : {np.mean(psnr_list):.4f} dB  (높을수록 원본과 유사)")
    print(f" Avg SSIM  : {np.mean(ssim_list):.4f}     (1에 가까울수록 구조적 유사)")
    print(f" Avg LPIPS : {np.mean(lpips_list):.4f}    (0에 가까울수록 인간 지각과 유사)")
    print("==========================================")

if __name__ == "__main__":
    # 본인의 실제 폴더 경로로 변경하여 사용하세요.
    GT_DIR = "inputs/original_256"      # 재난 전 오리지널 원본 256 폴더 경로
    SR_DIR = "inputs/sat_output"        # 64에서 256으로 키운 복원 이미지 폴더 경로
    
    calculate_metrics(GT_DIR, SR_DIR)