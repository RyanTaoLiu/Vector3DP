# Color-transfer the LEFT figure to the RIGHT palette:
# - Only adjust the left half of the canvas
# - Keep deep blue cubes unchanged
# - Convert beige/tan faces to pink (magenta-ish)
# - Keep green and cyan close to original
# - Preserve alpha channel (transparency)

import cv2
import numpy as np
import matplotlib.pyplot as plt

path = r"E:\2025\HybirdManufacture\NF\3.png"
save_path = r"E:\2025\HybirdManufacture\NF\3e.png"
# 输入图像（含透明通道）
in_path = path  # 换成你的路径
img = cv2.imread(in_path, cv2.IMREAD_UNCHANGED)

def hex_to_bgr(hex_str):
    hex_str = hex_str.lstrip("#")
    r = int(hex_str[0:2], 16)
    g = int(hex_str[2:4], 16)
    b = int(hex_str[4:6], 16)
    return np.array([b, g, r], dtype=np.uint8)

def bgr_to_hsv_cv(bgr):
    # OpenCV: H∈[0,179], S,V∈[0,255]
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0,0,:].astype(np.int16)

def circ_hue_dist(h, h0):
    d = np.abs(h - h0)
    return np.minimum(d, 180 - d)  # hue 圆环距离

# ==== Load ====
bgr, alpha = img[:,:,:3].copy(), img[:,:,3].copy()
h, w = bgr.shape[:2]; mid = w//2

left_bgr  = bgr[:, :mid].copy()
left_alpha = alpha[:, :mid].copy()
left_hsv = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
H, S, V = cv2.split(left_hsv)

# 保护区域
mask_transparent = left_alpha < 10
mask_blue = (H >= 95) & (H <= 125) & (S > 50) & (~mask_transparent)  # 蓝色不变
mask_candidate = (~mask_transparent) & (~mask_blue)

# 颜色映射（HSV 近似）
src_hex = ["#E6CDBD", "#E7EEEE", "#D6E2C0"]
tgt_hex = ["#E5C7C3", "#E4EEEF", "#D9E3BD"]
src_hsv = [bgr_to_hsv_cv(hex_to_bgr(hx)) for hx in src_hex]
tgt_bgr = [hex_to_bgr(hx) for hx in tgt_hex]

# 阈值（可调，OpenCV 标度）
thr = {"H": 7, "S": 40, "V": 40}  # H≈±14°，S/V 容差

out_left = left_bgr.copy()
for (h0,s0,v0), tgt in zip(src_hsv, tgt_bgr):
    dH = circ_hue_dist(H, h0)
    dS = np.abs(S - s0)
    dV = np.abs(V - v0)
    mask = (dH <= thr["H"]) & (dS <= thr["S"]) & (dV <= thr["V"]) & mask_candidate
    out_left[mask] = tgt  # 直接替换为目标 BGR

# 合成输出并保留 alpha
out_bgr = bgr.copy(); out_bgr[:, :mid] = out_left
out_rgba = np.dstack([out_bgr, alpha])

cv2.imwrite(save_path, out_rgba)