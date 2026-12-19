"""
memory_kernel.py — 원본 memory.py + DeepMon/DeepCache 전용 커널 버전 (Triton)

같은 실행, 같은 프레임에서 두 구현을 나란히 측정한다.
  (orig)   : 원본 memory.py 코드 그대로 (unfold + matmul conv, CPU numpy 매처)
  (kernel) : 논문의 전용 커널을 Triton으로 구현한 버전. 알고리즘(마스크·오프셋·재사용 규칙)은 원본과
             동일하게 맞췄으므로 히트율·정확도는 같고, 속도·에너지만 달라진다.

[논문의 전용 커널 → 이 파일의 구현]
  DeepMon (OpenCL/Vulkan 커널, 6장)
    - unfolding 없는 conv + [H x W x C] 데이터 배치 → _conv_kernel (implicit GEMM, NHWC)
    - 캐싱 커널: 출력 버퍼를 캐시 값으로 둔 채 미스 블록만 계산해 덮어씀 → _conv_kernel(CACHED=True)
    - half-precision 커널 → (kernel+HF) 행: FP16 저장, FP32 누적
    - 커널 사전 컴파일(초기화 단계) → KernelBackbone.precompile()
    - 히스토그램 매칭 → _deepmon_hist_kernel (히스토그램 + chi-square + 마스크 생성을 커널 하나로)
  DeepCache (RenderScript GPU 매처 + ncnn conv 수정)
    - 다이아몬드 탐색 매처 → _diamond_kernel (블록마다 1개 프로그램, 탐색 전체를 커널 안에서)
    - 전역 이동 벡터 적용 블록 비교 + 마스크 생성 → _block_match_kernel
    - 재사용 영역을 건너뛰는 conv → DeepMon과 같은 캐싱 커널 (오프셋 이동 모드 SHIFT=True)

실행 예:
  python memory_kernel.py --video data/CharadesEgo/CharadesEgo_v1_480 \\
      --split-csv data/CharadesEgo/CharadesEgo/CharadesEgo_v1_test.csv --pairs-only --max-videos 20 \\
      --csv results/kernel_vs_orig.csv
"""
import argparse
import copy
import csv
import gc
import math
import os
import threading
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # Triton이 없으면 원본 행만 측정
    HAS_TRITON = False

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x 호환


# ==============================================================================
# [원본] memory.py 코드 (섹션 1~3). 변경은 '[추가]' 주석이 붙은 측정용 줄과
#        백본의 base 인자, numpy 호환 한 줄뿐이며 알고리즘은 그대로다.
# ==============================================================================
# ==============================================================================
# 1. 리소스 측정기 (지연시간, RAM/VRAM 메모리, GPU 에너지 소비)
# ==============================================================================
class ResourceMonitor:
    def __init__(self, device: torch.device, poll_interval: float = 0.01):
        self.device = device
        self.poll_interval = poll_interval
        self.process = psutil.Process()
        self.is_cuda = device.type == "cuda"
        self.nvml_handle = None
        self.idle_power_w = 0.0

        if self.is_cuda and HAS_NVML:
            try:
                pynvml.nvmlInit()
                idx = device.index if device.index is not None else 0
                self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                self.idle_power_w = self._calibrate_idle_power()
            except Exception:
                self.nvml_handle = None

        self._stop_event = threading.Event()
        self._power_samples: List[Tuple[float, float]] = []
        self._peak_rss_mb = 0.0
        self._thread: Optional[threading.Thread] = None

    def _calibrate_idle_power(self, duration: float = 1.0) -> float:
        samples = []
        end_t = time.perf_counter() + duration
        while time.perf_counter() < end_t:
            samples.append(pynvml.nvmlDeviceGetPowerUsage(self.nvml_handle) / 1000.0)
            time.sleep(0.05)
        return float(np.mean(samples)) if samples else 0.0

    def _poll_loop(self):
        while not self._stop_event.is_set():
            now = time.perf_counter()
            if self.nvml_handle is not None:
                power_w = pynvml.nvmlDeviceGetPowerUsage(self.nvml_handle) / 1000.0
                self._power_samples.append((now, max(0.0, power_w - self.idle_power_w)))
            rss_mb = self.process.memory_info().rss / (1024 ** 2)
            if rss_mb > self._peak_rss_mb:
                self._peak_rss_mb = rss_mb
            time.sleep(self.poll_interval)

    def start(self):
        gc.collect()
        if self.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(self.device)
        self._base_rss_mb = self.process.memory_info().rss / (1024 ** 2)
        self._peak_rss_mb = self._base_rss_mb
        self._power_samples = []
        self._stop_event.clear()
        psutil.cpu_percent(interval=None)
        self._start_t = time.perf_counter()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self, num_frames: int) -> Dict[str, float]:
        if self.is_cuda:
            torch.cuda.synchronize()
        total_time_s = time.perf_counter() - self._start_t
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()

        # 에너지 적분 (Trapezoidal rule, Joules)
        energy_j = 0.0
        if len(self._power_samples) >= 2:
            ts = np.array([s[0] for s in self._power_samples])
            ps = np.array([s[1] for s in self._power_samples])
            energy_j = float(_trapezoid(ps, ts))
        elif self.nvml_handle is not None:
            p_now = max(0.0, pynvml.nvmlDeviceGetPowerUsage(self.nvml_handle) / 1000.0 - self.idle_power_w)
            energy_j = p_now * total_time_s
        else:
            # CPU 전용 환경 폴백: CPU 사용률 기반 간이 추정 (TDP 45W 가정)
            cpu_frac = psutil.cpu_percent(interval=None) / 100.0
            energy_j = 45.0 * max(cpu_frac, 0.25) * total_time_s

        peak_vram_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            if self.is_cuda else 0.0
        )

        return {
            "total_time_s": total_time_s,
            "avg_latency_ms": (total_time_s * 1000.0) / max(1, num_frames),
            "peak_vram_mb": peak_vram_mb,
            "peak_rss_mb": self._peak_rss_mb,
            "delta_rss_mb": self._peak_rss_mb - self._base_rss_mb,
            "energy_total_j": energy_j,
            "energy_per_frame_mj": (energy_j * 1000.0) / max(1, num_frames),
            "nvml_active": self.nvml_handle is not None,
        }


# ==============================================================================
# 2. 부분 연산 재사용이 가능한 공통 백본 래퍼 (CachedConv2d + VGG16/AlexNet)
# ==============================================================================
def propagate_mask(
    mask: torch.Tensor,
    dy: int,
    dx: int,
    kernel_size,
    stride,
    padding,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Conv/MaxPool 통과 시 재사용 영역 침식(Cache Erosion) 및 오프셋 전파"""
    k = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    s = (stride, stride) if isinstance(stride, int) else stride
    p = (padding, padding) if isinstance(padding, int) else padding

    # count_include_pad=True로 패딩(0)이 닿는 경계도 안전하게 침식 처리
    mask_f = mask.float().unsqueeze(0).unsqueeze(0)
    next_mask = F.avg_pool2d(mask_f, kernel_size=k, stride=s, padding=p, count_include_pad=True) >= (1.0 - 1e-6)
    next_mask = next_mask.squeeze(0).squeeze(0)

    new_dy = int(round(dy / s[0]))
    new_dx = int(round(dx / s[1]))

    h_out, w_out = next_mask.shape
    ys = torch.arange(h_out, device=next_mask.device).unsqueeze(1)
    xs = torch.arange(w_out, device=next_mask.device).unsqueeze(0)
    valid = (ys + new_dy >= 0) & (ys + new_dy < h_out) & (xs + new_dx >= 0) & (xs + new_dx < w_out)
    next_mask = next_mask & valid
    return next_mask, (new_dy, new_dx)


class CachedConv2d(nn.Module):
    """Unfold + Sparse Matmul로 캐시 미스 픽셀만 실제 연산하는 Conv2d"""
    def __init__(self, orig_conv: nn.Conv2d):
        super().__init__()
        self.in_channels = orig_conv.in_channels
        self.out_channels = orig_conv.out_channels
        self.kernel_size = orig_conv.kernel_size
        self.stride = orig_conv.stride
        self.padding = orig_conv.padding
        self.register_buffer("weight_2d", orig_conv.weight.detach().view(self.out_channels, -1))
        if orig_conv.bias is not None:
            self.register_buffer("bias", orig_conv.bias.detach())
        else:
            self.bias = None
        self.cached_output: Optional[torch.Tensor] = None

    def clear_cache(self):
        self.cached_output = None

    def forward(
        self,
        x: torch.Tensor,
        reuse_mask: Optional[torch.Tensor] = None,
        offset: Tuple[int, int] = (0, 0),
        store_cache: bool = False,
    ) -> torch.Tensor:
        _, _, h_in, w_in = x.shape
        k_h, k_w = self.kernel_size
        s_h, s_w = self.stride
        p_h, p_w = self.padding
        h_out = (h_in + 2 * p_h - k_h) // s_h + 1
        w_out = (w_in + 2 * p_w - k_w) // s_w + 1

        use_cache = (
            reuse_mask is not None
            and self.cached_output is not None
            and reuse_mask.any().item()
        )

        if not use_cache:
            cols = F.unfold(x, self.kernel_size, padding=self.padding, stride=self.stride)
            out_flat = self.weight_2d @ cols[0]
            if self.bias is not None:
                out_flat = out_flat + self.bias[:, None]
            out = out_flat.view(1, self.out_channels, h_out, w_out)
        else:
            out = torch.empty((1, self.out_channels, h_out, w_out), device=x.device, dtype=x.dtype)
            dy, dx = offset
            ys, xs = torch.where(reuse_mask)
            out[0, :, ys, xs] = self.cached_output[0, :, ys + dy, xs + dx]

            compute_flat = (~reuse_mask).view(-1)
            if compute_flat.any().item():
                cols = F.unfold(x, self.kernel_size, padding=self.padding, stride=self.stride)
                sel_cols = cols[0, :, compute_flat]
                computed = self.weight_2d @ sel_cols
                if self.bias is not None:
                    computed = computed + self.bias[:, None]
                out.view(self.out_channels, -1)[:, compute_flat] = computed

        if store_cache:
            self.cached_output = out.detach()
        return out


class CachedCNNBackbone(nn.Module):
    def __init__(self, arch: str = "vgg16", device: torch.device = torch.device("cpu"),
                 base: Optional[nn.Module] = None):  # [추가] base: 가중치 공유용
        super().__init__()
        if base is not None:
            base = copy.deepcopy(base).float().cpu()
        elif arch == "vgg16":
            base = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        elif arch == "alexnet":
            base = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

        layers = []
        for layer in base.features:
            if isinstance(layer, nn.Conv2d):
                layers.append(CachedConv2d(layer))
            else:
                layers.append(layer)
        self.features = nn.ModuleList(layers)
        self.avgpool = base.avgpool
        self.classifier = base.classifier
        self.to(device).eval()

        # ImageNet 정규화 상수
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def clear_cache(self):
        for layer in self.features:
            if isinstance(layer, CachedConv2d):
                layer.clear_cache()

    def preprocess(self, frame_rgb_224: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(frame_rgb_224).to(self.mean.device, dtype=torch.float32)
        t = t.permute(2, 0, 1).unsqueeze(0) / 255.0
        return (t - self.mean) / self.std

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        init_mask: Optional[torch.Tensor] = None,
        init_offset: Tuple[int, int] = (0, 0),
        max_cache_conv: int = 0,
        store_cache: bool = False,
    ) -> Tuple[int, float]:
        mask = init_mask
        dy, dx = init_offset
        conv_idx = 0

        for layer in self.features:
            if isinstance(layer, CachedConv2d):
                if mask is not None and conv_idx < max_cache_conv:
                    mask, (dy, dx) = propagate_mask(mask, dy, dx, layer.kernel_size, layer.stride, layer.padding)
                    x = layer(x, reuse_mask=mask, offset=(dy, dx), store_cache=store_cache)
                else:
                    mask = None
                    x = layer(x, reuse_mask=None, store_cache=(store_cache and conv_idx < max_cache_conv))
                conv_idx += 1
            elif isinstance(layer, nn.MaxPool2d):
                if mask is not None:
                    mask, (dy, dx) = propagate_mask(mask, dy, dx, layer.kernel_size, layer.stride, layer.padding)
                x = layer(x)
            else:
                x = layer(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        probs = F.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
        return int(pred.item()), float(conf.item())


# ==============================================================================
# 3. 논문별 단순화 구현체
# ==============================================================================

# --- (A) DeepMon: 8x8 고정 그리드 + 16-bin 컬러 히스토그램 Chi-square 캐싱 ---
class DeepMonRunner:
    def __init__(self, backbone: CachedCNNBackbone, grid_n: int = 8, bins: int = 16,
                 chi2_thresh: float = 0.005, max_cache_conv: int = 4, expire_frames: int = 10):
        self.backbone = backbone
        self.grid_n = grid_n
        self.bins = bins
        self.chi2_thresh = chi2_thresh
        self.max_cache_conv = max_cache_conv
        self.expire_frames = expire_frames
        self.prev_hists: Optional[np.ndarray] = None
        self.frame_since_reset = 0
        self.hit_ratios: List[float] = []
        self.hit_ratios_noreset: List[float] = []  # [추가] 측정용
        self.lookup_ms: List[float] = []           # [추가] 측정용

    def _compute_grid_hists(self, frame_rgb: np.ndarray) -> np.ndarray:
        h, w, _ = frame_rgb.shape
        bh, bw = h // self.grid_n, w // self.grid_n
        quant = (frame_rgb.astype(np.int32) * self.bins) // 256  # [0, bins-1]
        hists = np.zeros((self.grid_n, self.grid_n, 3 * self.bins), dtype=np.float32)
        for r in range(self.grid_n):
            for c in range(self.grid_n):
                patch = quant[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw]
                for ch in range(3):
                    counts = np.bincount(patch[:, :, ch].ravel(), minlength=self.bins)
                    hists[r, c, ch * self.bins:(ch + 1) * self.bins] = counts
        hists /= (hists.sum(axis=-1, keepdims=True) + 1e-8)
        return hists

    def run_frame(self, frame_rgb: np.ndarray) -> int:
        x = self.backbone.preprocess(frame_rgb)
        t0 = time.perf_counter()  # [추가] 매칭 시간 측정
        curr_hists = self._compute_grid_hists(frame_rgb)

        if self.prev_hists is None or self.frame_since_reset >= self.expire_frames:
            self.backbone.clear_cache()
            pred, _ = self.backbone(x, init_mask=None, max_cache_conv=self.max_cache_conv, store_cache=True)
            self.prev_hists = curr_hists
            self.frame_since_reset = 1
            self.hit_ratios.append(0.0)
            return pred

        # Chi-square 거리 계산 (동일 위치 블록 비교)
        diff = curr_hists - self.prev_hists
        chi2 = 0.5 * np.sum((diff * diff) / (curr_hists + self.prev_hists + 1e-8), axis=-1)
        block_hits = chi2 < self.chi2_thresh
        self.hit_ratios.append(float(block_hits.mean()))
        self.hit_ratios_noreset.append(float(block_hits.mean()))  # [추가]

        bh, bw = frame_rgb.shape[0] // self.grid_n, frame_rgb.shape[1] // self.grid_n
        mask_np = np.repeat(np.repeat(block_hits, bh, axis=0), bw, axis=1)
        init_mask = torch.from_numpy(mask_np).to(x.device)
        self.lookup_ms.append((time.perf_counter() - t0) * 1000.0)  # [추가]

        pred, _ = self.backbone(
            x, init_mask=init_mask, init_offset=(0, 0),
            max_cache_conv=self.max_cache_conv, store_cache=True
        )
        self.prev_hists = curr_hists
        self.frame_since_reset += 1
        return pred


# --- (B) DeepCache: Diamond Search(PSNR) + 전역 모션 보상 + 레이어 전파 ---
class DeepCacheRunner:
    LDSP = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    SDSP = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]

    def __init__(self, backbone: CachedCNNBackbone, block_size: int = 10, psnr_thresh: float = 20.0,
                 k_skip: int = 2, max_cache_conv: int = 13, expire_frames: int = 10):
        self.backbone = backbone
        self.bs = block_size
        self.psnr_thresh = psnr_thresh
        self.k_skip = k_skip
        self.max_cache_conv = max_cache_conv
        self.expire_frames = expire_frames
        self.prev_frame: Optional[np.ndarray] = None
        self.frame_since_reset = 0
        self.hit_ratios: List[float] = []
        self.hit_ratios_noreset: List[float] = []  # [추가] 측정용
        self.lookup_ms: List[float] = []           # [추가] 측정용

    @staticmethod
    def _psnr(b1: np.ndarray, b2: np.ndarray) -> float:
        mse = float(np.mean((b1 - b2) ** 2))
        if mse < 1e-6:
            return 100.0
        return 10.0 * np.log10((255.0 ** 2) / mse)

    def _diamond_search(self, curr: np.ndarray, prev: np.ndarray, y: int, x: int, max_step: int = 4) -> Tuple[int, int, float]:
        h, w, _ = prev.shape
        bs = self.bs
        target = curr[y:y + bs, x:x + bs]
        cy, cx = y, x
        best_psnr = self._psnr(target, prev[cy:cy + bs, cx:cx + bs])

        for _ in range(max_step):
            moved = False
            next_cy, next_cx = cy, cx
            for dy, dx in self.LDSP:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny <= h - bs and 0 <= nx <= w - bs:
                    p = self._psnr(target, prev[ny:ny + bs, nx:nx + bs])
                    if p > best_psnr:
                        best_psnr = p
                        next_cy, next_cx = ny, nx
                        moved = (dy != 0 or dx != 0)
            cy, cx = next_cy, next_cx
            if not moved:
                break

        for dy, dx in self.SDSP:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny <= h - bs and 0 <= nx <= w - bs:
                p = self._psnr(target, prev[ny:ny + bs, nx:nx + bs])
                if p > best_psnr:
                    best_psnr = p
                    cy, cx = ny, nx
        return cy - y, cx - x, best_psnr

    def _match_blocks(self, curr_f: np.ndarray, prev_f: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        h, w, _ = curr_f.shape
        bs = self.bs
        ny_blocks, nx_blocks = h // bs, w // bs

        # Step 2 & 3: k-skip Diamond Search로 전역 모션 벡터 (My, Mx) 추정
        dys, dxs = [], []
        for r in range(0, ny_blocks, self.k_skip):
            for c in range(0, nx_blocks, self.k_skip):
                dy, dx, psnr = self._diamond_search(curr_f, prev_f, r * bs, c * bs)
                if psnr > self.psnr_thresh:
                    dys.append(dy)
                    dxs.append(dx)

        if not dys:
            return np.zeros((h, w), dtype=bool), (0, 0)

        my, mx = int(round(np.mean(dys))), int(round(np.mean(dxs)))

        # Step 4 & 5: 전역 이동 벡터 적용 후 통과 블록 병합 (벡터화 PSNR)
        mask = np.zeros((h, w), dtype=bool)
        for r in range(ny_blocks):
            y = r * bs
            py = y + my
            if py < 0 or py + bs > h:
                continue
            for c in range(nx_blocks):
                x = c * bs
                px = x + mx
                if px < 0 or px + bs > w:
                    continue
                if self._psnr(curr_f[y:y + bs, x:x + bs], prev_f[py:py + bs, px:px + bs]) > self.psnr_thresh:
                    mask[y:y + bs, x:x + bs] = True
        return mask, (my, mx)

    def run_frame(self, frame_rgb: np.ndarray) -> int:
        x = self.backbone.preprocess(frame_rgb)
        curr_f = frame_rgb.astype(np.float32)

        if self.prev_frame is None or self.frame_since_reset >= self.expire_frames:
            self.backbone.clear_cache()
            pred, _ = self.backbone(x, init_mask=None, max_cache_conv=self.max_cache_conv, store_cache=True)
            self.prev_frame = curr_f
            self.frame_since_reset = 1
            self.hit_ratios.append(0.0)
            return pred

        t0 = time.perf_counter()  # [추가] 매칭 시간 측정
        mask_np, offset = self._match_blocks(curr_f, self.prev_frame)
        self.hit_ratios.append(float(mask_np.mean()))
        self.hit_ratios_noreset.append(float(mask_np.mean()))  # [추가]
        init_mask = torch.from_numpy(mask_np).to(x.device)
        self.lookup_ms.append((time.perf_counter() - t0) * 1000.0)  # [추가]

        pred, _ = self.backbone(
            x, init_mask=init_mask, init_offset=offset,
            max_cache_conv=self.max_cache_conv, store_cache=True
        )
        self.prev_frame = curr_f
        self.frame_since_reset += 1
        return pred


# --- (C) Potluck: Downsamp 특징 + 1-NN + Random Dropout + 적응형 임계값 + Importance 교체 ---
class PotluckRunner:
    def __init__(self, backbone: CachedCNNBackbone, max_cache_size: int = 300,
                 dropout_p: float = 0.1, k_tighten: float = 4.0, alpha: float = 0.8, warmup_z: int = 32):
        self.backbone = backbone
        self.max_cache_size = max_cache_size
        self.dropout_p = dropout_p
        self.k_tighten = k_tighten
        self.alpha = alpha
        self.warmup_z = warmup_z

        self.threshold = 0.0
        self.keys: List[np.ndarray] = []
        self.vals: List[int] = []
        self.comp_times: List[float] = []
        self.freqs: List[int] = []
        self.rng = np.random.default_rng(42)
        self.hits = 0
        self.total = 0

    @staticmethod
    def _extract_key(frame_rgb: np.ndarray) -> np.ndarray:
        # Downsamp (16x16 RGB -> 768차원 정규화 벡터)
        small = cv2.resize(frame_rgb, (16, 16), interpolation=cv2.INTER_AREA)
        return (small.astype(np.float32) / 255.0).ravel()

    def _nearest(self, key: np.ndarray) -> Tuple[int, float]:
        mat = np.stack(self.keys, axis=0)
        dists = np.linalg.norm(mat - key, axis=1)
        idx = int(np.argmin(dists))
        return idx, float(dists[idx])

    def run_frame(self, frame_rgb: np.ndarray) -> int:
        self.total += 1
        key = self._extract_key(frame_rgb)

        # Lookup (Random Dropout으로 주기적 임계값 재보정 유도)
        if len(self.keys) > 0 and self.rng.random() >= self.dropout_p:
            idx, dist = self._nearest(key)
            if dist <= self.threshold:
                self.freqs[idx] += 1
                self.hits += 1
                return self.vals[idx]

        # Cache Miss -> 원본 추론 실행
        t0 = time.perf_counter()
        x = self.backbone.preprocess(frame_rgb)
        pred, _ = self.backbone(x, store_cache=False)
        comp_time = max(1e-5, time.perf_counter() - t0)

        # Put & Algorithm 1: NN 기반 동적 임계값 튜닝
        if len(self.keys) >= self.warmup_z:
            idx, dist = self._nearest(key)
            val_near = self.vals[idx]
            if dist <= self.threshold and val_near != pred:
                self.threshold = self.threshold / self.k_tighten
            elif dist > self.threshold and val_near == pred:
                self.threshold = (1.0 - self.alpha) * dist + self.alpha * self.threshold

        # 캐시 가득 참 -> Importance(연산시간 * 빈도 / 크기) 최저 항목 제거
        if len(self.keys) >= self.max_cache_size:
            importances = [ct * fr for ct, fr in zip(self.comp_times, self.freqs)]
            evict_idx = int(np.argmin(importances))
            self.keys.pop(evict_idx)
            self.vals.pop(evict_idx)
            self.comp_times.pop(evict_idx)
            self.freqs.pop(evict_idx)

        self.keys.append(key)
        self.vals.append(pred)
        self.comp_times.append(comp_time)
        self.freqs.append(1)
        return pred


# --- (D) InFi: 경량 SepConv Siamese 특징망 + InFi-Skip / InFi-Reuse ---
class SepConvStep(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.relu = nn.ReLU(inplace=False)
        self.dw = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=True)
        self.ln = nn.GroupNorm(1, out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.pw(self.dw(self.relu(x))))


class InFiConvRes(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.c1 = SepConvStep(in_c, out_c, stride=1)
        self.c2 = SepConvStep(out_c, out_c, stride=1)
        self.pool = nn.MaxPool2d(2)
        self.shortcut = SepConvStep(in_c, out_c, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.c2(self.c1(x))) + self.shortcut(x)


class InFiFilterNet(nn.Module):
    """논문 Section 5.1~5.2의 g_image (32, 64, Dense 200) + g_cls"""
    def __init__(self, emb_dim: int = 200):
        super().__init__()
        self.block1 = InFiConvRes(3, 32)
        self.block2 = InFiConvRes(32, 64)
        self.fc = nn.Linear(64, emb_dim)
        self.drop = nn.Dropout(0.5)
        self.cls = nn.Linear(emb_dim, 1)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block2(self.block1(x))
        h = h.amax(dim=(2, 3))  # Global MaxPooling
        return self.drop(torch.sigmoid(self.fc(h)))

    def distance(self, e1: torch.Tensor, e2: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.cls(torch.abs(e1 - e2))).squeeze(-1)

    def forward_skip(self, x: torch.Tensor) -> torch.Tensor:
        # SKIP = REUSE with zero reference embedding
        e = self.embed(x)
        return torch.sigmoid(self.cls(torch.abs(e))).squeeze(-1)


def prep_infi_tensor(frame_rgb: np.ndarray, device: torch.device, size: int = 112) -> torch.Tensor:
    img = cv2.resize(frame_rgb, (size, size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(img).to(device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0


class InFiSkipRunner:
    def __init__(self, backbone: CachedCNNBackbone, target_classes: set, threshold: float = 0.5):
        self.backbone = backbone
        self.device = backbone.mean.device
        self.target_classes = target_classes
        self.threshold = threshold
        self.net = InFiFilterNet().to(self.device)
        self.skipped = 0
        self.total = 0

    def train_filter(self, frames: List[np.ndarray], labels: List[int], epochs: int = 15, batch_size: int = 32):
        xs = torch.cat([prep_infi_tensor(f, self.device) for f in frames], dim=0)
        # 1: 실행 필요(비중복), 0: 스킵 가능(중복)
        zs = torch.tensor([1.0 if y in self.target_classes else 0.0 for y in labels], device=self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.net.train()
        n = len(frames)
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                pred = self.net.forward_skip(xs[idx])
                loss = F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), zs[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()

    @torch.no_grad()
    def run_frame(self, frame_rgb: np.ndarray) -> Optional[int]:
        self.total += 1
        score = float(self.net.forward_skip(prep_infi_tensor(frame_rgb, self.device)).item())
        if score <= self.threshold:
            self.skipped += 1
            return None  # SKIP -> NONE 반환
        x = self.backbone.preprocess(frame_rgb)
        pred, _ = self.backbone(x, store_cache=False)
        return pred


class InFiReuseRunner:
    def __init__(self, backbone: CachedCNNBackbone, cache_size: int = 100, k_nn: int = 5, theta_t: float = 0.5):
        self.backbone = backbone
        self.device = backbone.mean.device
        self.cache_size = cache_size
        self.k_nn = k_nn
        self.theta_t = theta_t
        self.net = InFiFilterNet().to(self.device)
        self.cache_embs: List[torch.Tensor] = []
        self.cache_vals: List[int] = []
        self.cache_freqs: List[int] = []
        self.hits = 0
        self.total = 0

    def train_filter(self, frames: List[np.ndarray], labels: List[int], epochs: int = 15, batch_size: int = 32):
        xs = torch.cat([prep_infi_tensor(f, self.device) for f in frames], dim=0)
        n = len(frames)
        rng = np.random.default_rng(42)
        pairs_i, pairs_j, pairs_y = [], [], []
        for _ in range(max(n * 4, 256)):
            i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
            pairs_i.append(i)
            pairs_j.append(j)
            pairs_y.append(0.0 if labels[i] == labels[j] else 1.0)

        ti = torch.tensor(pairs_i, device=self.device)
        tj = torch.tensor(pairs_j, device=self.device)
        ty = torch.tensor(pairs_y, device=self.device)

        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.net.train()
        m = len(pairs_y)
        for _ in range(epochs):
            perm = torch.randperm(m, device=self.device)
            for k in range(0, m, batch_size):
                idx = perm[k:k + batch_size]
                e1 = self.net.embed(xs[ti[idx]])
                e2 = self.net.embed(xs[tj[idx]])
                d = self.net.distance(e1, e2)
                # Contrastive Loss (margin = 1.0)
                loss = ((1.0 - ty[idx]) * (d ** 2) + ty[idx] * (F.relu(1.0 - d) ** 2)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()

    @torch.no_grad()
    def run_frame(self, frame_rgb: np.ndarray) -> int:
        self.total += 1
        emb = self.net.embed(prep_infi_tensor(frame_rgb, self.device))  # (1, 200)

        # 캐시 워밍업 구간
        if len(self.cache_embs) < self.k_nn:
            x = self.backbone.preprocess(frame_rgb)
            pred, _ = self.backbone(x, store_cache=False)
            self.cache_embs.append(emb.squeeze(0))
            self.cache_vals.append(pred)
            self.cache_freqs.append(1)
            return pred

        # H-KNN 조회 (학습된 g_cls를 거리 함수로 사용)
        mat = torch.stack(self.cache_embs, dim=0)
        dists = self.net.distance(mat, emb.expand_as(mat))
        _, topk_idx = torch.topk(dists, k=self.k_nn, largest=False)
        topk_list = topk_idx.tolist()
        nn_vals = [self.cache_vals[i] for i in topk_list]
        maj_val, maj_cnt = Counter(nn_vals).most_common(1)[0]
        theta = maj_cnt / self.k_nn

        if theta >= self.theta_t:
            self.hits += 1
            for i in topk_list:
                if self.cache_vals[i] == maj_val:
                    self.cache_freqs[i] += 1
            return maj_val

        # Cache Miss -> 추론 후 LFU 교체
        x = self.backbone.preprocess(frame_rgb)
        pred, _ = self.backbone(x, store_cache=False)
        if len(self.cache_embs) >= self.cache_size:
            evict_idx = int(np.argmin(self.cache_freqs))
            self.cache_embs[evict_idx] = emb.squeeze(0)
            self.cache_vals[evict_idx] = pred
            self.cache_freqs[evict_idx] = 1
        else:
            self.cache_embs.append(emb.squeeze(0))
            self.cache_vals.append(pred)
            self.cache_freqs.append(1)
        return pred


# ==============================================================================
# 4. [커널 버전] DeepMon / DeepCache 전용 커널 (Triton)
#    알고리즘은 위 원본 코드와 같고, 계산 방식만 전용 커널로 바꿨다.
# ==============================================================================
CONV_TILE = 8        # 출력 타일 한 변 (캐시 미스 판단 단위)
CONV_BLOCK_CO = 64   # 프로그램 하나가 계산하는 출력 채널 수
CONV_BLOCK_K = 32    # K(=kh*kw*Cin) 방향 한 번에 읽는 길이

if HAS_TRITON:
    @triton.jit(do_not_specialize=["DY", "DX"])
    def _conv_kernel(
        x_ptr, w_ptr, b_ptr, out_ptr, src_ptr, mask_ptr, flag_ptr,
        H, W, CIN, HO, WO, COUT, K, NTX, KW, DY, DX,
        SH: tl.constexpr, SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
        TILE: tl.constexpr, BLOCK_CO: tl.constexpr, BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr, CACHED: tl.constexpr, SHIFT: tl.constexpr, F16_DOT: tl.constexpr,
    ):
        """unfold 없는 직접 conv (implicit GEMM). 입력·출력은 NHWC([H x W x C]) 배치.
        CACHED=True면 DeepMon 캐싱 커널: 미스 타일(flag=1)만 계산하고, 재사용 픽셀(mask=1)은 건드리지 않는다.
        SHIFT=True면 출력이 새 버퍼라서 재사용 픽셀에 이전 출력(src)의 (y+DY, x+DX) 값을 복사한다."""
        tid = tl.program_id(0)
        cob = tl.program_id(1)
        ty = tid // NTX
        tx = tid - ty * NTX
        p = tl.arange(0, TILE * TILE)
        oy = ty * TILE + p // TILE
        ox = tx * TILE + p % TILE
        pvalid = (oy < HO) & (ox < WO)
        co = cob * BLOCK_CO + tl.arange(0, BLOCK_CO)
        covalid = co < COUT
        pix = oy * WO + ox
        out_off = pix[:, None] * COUT + co[None, :]
        smask = pvalid[:, None] & covalid[None, :]

        if CACHED:
            reuse = tl.load(mask_ptr + pix, mask=pvalid, other=0) != 0
            if SHIFT:
                cm = smask & reuse[:, None]
                spix = (oy + DY) * WO + (ox + DX)
                v = tl.load(src_ptr + spix[:, None] * COUT + co[None, :], mask=cm, other=0.0)
                tl.store(out_ptr + out_off, v, mask=cm)
            active = tl.load(flag_ptr + tid)
        else:
            active = 1

        if active != 0:
            acc = tl.zeros((TILE * TILE, BLOCK_CO), dtype=tl.float32)
            iy0 = oy * SH - PH
            ix0 = ox * SW - PW
            for k0 in range(0, K, BLOCK_K):
                k = k0 + tl.arange(0, BLOCK_K)
                kvalid = k < K
                ci = k % CIN
                kk = k // CIN
                kx = kk % KW
                ky = kk // KW
                iy = iy0[:, None] + ky[None, :]
                ix = ix0[:, None] + kx[None, :]
                am = pvalid[:, None] & kvalid[None, :] & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
                a = tl.load(x_ptr + (iy * W + ix) * CIN + ci[None, :], mask=am, other=0.0)
                b = tl.load(w_ptr + k[:, None] * COUT + co[None, :],
                            mask=kvalid[:, None] & covalid[None, :], other=0.0)
                if F16_DOT:
                    acc += tl.dot(a, b)
                else:
                    acc += tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")
            if HAS_BIAS:
                acc += tl.load(b_ptr + co, mask=covalid, other=0.0)[None, :]
            wm = smask
            if CACHED:
                wm = wm & (reuse[:, None] == 0)
            tl.store(out_ptr + out_off, acc.to(out_ptr.dtype.element_ty), mask=wm)

    @triton.jit
    def _deepmon_hist_kernel(f_ptr, hist_ptr, prev_ptr, hits_ptr, mask_ptr, W, BH, BW, G, thresh,
                             BINS: tl.constexpr, BLOCK: tl.constexpr, HAS_PREV: tl.constexpr):
        """DeepMon 매칭: 그리드 칸 하나당 프로그램 하나. 16-bin 컬러 히스토그램 → chi-square → 히트 판정 →
        픽셀 마스크까지 한 번에 계산 (원본 _compute_grid_hists + chi2 + np.repeat 과 같은 결과)."""
        cid = tl.program_id(0)
        r = cid // G
        c = cid - r * G
        n = BH * BW
        offs = tl.arange(0, BLOCK)
        valid = offs < n
        py = r * BH + offs // BW
        px = c * BW + offs % BW
        base = (py * W + px) * 3
        bins = tl.arange(0, BINS)
        total = 3.0 * n + 1e-8
        chi = 0.0
        for ch in tl.static_range(3):
            v = tl.load(f_ptr + base + ch, mask=valid, other=0).to(tl.int32)
            q = (v * BINS) // 256
            q = tl.where(valid, q, BINS)
            cnt = tl.sum((q[:, None] == bins[None, :]).to(tl.float32), axis=0)
            h = cnt / total
            tl.store(hist_ptr + cid * (3 * BINS) + ch * BINS + bins, h)
            if HAS_PREV:
                pv = tl.load(prev_ptr + cid * (3 * BINS) + ch * BINS + bins)
                d = h - pv
                chi += tl.sum(d * d / (h + pv + 1e-8), axis=0)
        if HAS_PREV:
            hit = ((0.5 * chi) < thresh).to(tl.uint8)
            tl.store(hits_ptr + cid, hit)
            tl.store(mask_ptr + py * W + px, tl.zeros([BLOCK], dtype=tl.uint8) + hit, mask=valid)

    @triton.jit
    def _sse_tgt(tgt, p_ptr, y, x, W, r, c, ch, valid):
        v = tl.load(p_ptr + ((y + r) * W + (x + c)) * 3 + ch, mask=valid, other=0).to(tl.int32)
        d = tgt - v
        return tl.sum(d * d, axis=0)

    @triton.jit
    def _diamond_kernel(curr_ptr, prev_ptr, ys_ptr, xs_ptr, ldsp_ptr, sdsp_ptr, dy_ptr, dx_ptr, ok_ptr,
                        H, W, thr, MAX_STEP: tl.constexpr, BS: tl.constexpr, BLOCK: tl.constexpr):
        """DeepCache 매처 (논문의 RenderScript 커널에 해당): 블록 하나당 프로그램 하나가 다이아몬드 탐색 전체를 수행.
        PSNR 비교는 같은 순서를 유지하는 오차제곱합(SSE, 정수)으로 해서 원본과 같은 결정을 내린다."""
        pid = tl.program_id(0)
        y0 = tl.load(ys_ptr + pid)
        x0 = tl.load(xs_ptr + pid)
        idx = tl.arange(0, BLOCK)
        valid = idx < 3 * BS * BS
        ch = idx % 3
        pix = idx // 3
        r = pix // BS
        c = pix % BS
        tgt = tl.load(curr_ptr + ((y0 + r) * W + (x0 + c)) * 3 + ch, mask=valid, other=0).to(tl.int32)
        cy = y0
        cx = x0
        best = _sse_tgt(tgt, prev_ptr, cy, cx, W, r, c, ch, valid)
        done = 0
        for _s in range(MAX_STEP):
            if done == 0:
                moved = 0
                ncy = cy
                ncx = cx
                for i in range(9):
                    dyv = tl.load(ldsp_ptr + 2 * i)
                    dxv = tl.load(ldsp_ptr + 2 * i + 1)
                    ny = cy + dyv
                    nx = cx + dxv
                    if (ny >= 0) & (ny <= H - BS) & (nx >= 0) & (nx <= W - BS):
                        s = _sse_tgt(tgt, prev_ptr, ny, nx, W, r, c, ch, valid)
                        if s < best:
                            best = s
                            ncy = ny
                            ncx = nx
                            moved = ((dyv != 0) | (dxv != 0)).to(tl.int32)
                cy = ncy
                cx = ncx
                if moved == 0:
                    done = 1
        # SDSP: 원본 코드와 같은 순서·같은 갱신 방식
        for i in range(5):
            dyv = tl.load(sdsp_ptr + 2 * i)
            dxv = tl.load(sdsp_ptr + 2 * i + 1)
            ny = cy + dyv
            nx = cx + dxv
            if (ny >= 0) & (ny <= H - BS) & (nx >= 0) & (nx <= W - BS):
                s = _sse_tgt(tgt, prev_ptr, ny, nx, W, r, c, ch, valid)
                if s < best:
                    best = s
                    cy = ny
                    cx = nx
        tl.store(dy_ptr + pid, cy - y0)
        tl.store(dx_ptr + pid, cx - x0)
        tl.store(ok_ptr + pid, (best.to(tl.float32) < thr).to(tl.int32))

    @triton.jit(do_not_specialize=["MY", "MX"])
    def _block_match_kernel(curr_ptr, prev_ptr, mask_ptr, H, W, NXB, MY, MX, thr,
                            BS: tl.constexpr, BLOCK: tl.constexpr, PBLOCK: tl.constexpr):
        """DeepCache Step 4~5: 전역 이동 벡터 (MY, MX)로 모든 블록을 비교하고 통과한 블록의 픽셀 마스크를 기록."""
        pid = tl.program_id(0)
        rb = pid // NXB
        cb = pid - rb * NXB
        y = rb * BS
        x = cb * BS
        py = y + MY
        px = x + MX
        idx = tl.arange(0, BLOCK)
        valid = idx < 3 * BS * BS
        ch = idx % 3
        pix = idx // 3
        r = pix // BS
        c = pix % BS
        hit = 0
        if (py >= 0) & (py + BS <= H) & (px >= 0) & (px + BS <= W):
            a = tl.load(curr_ptr + ((y + r) * W + (x + c)) * 3 + ch, mask=valid, other=0).to(tl.int32)
            s = _sse_tgt(a, prev_ptr, py, px, W, r, c, ch, valid)
            hit = (s.to(tl.float32) < thr).to(tl.int32)
        if hit != 0:
            q = tl.arange(0, PBLOCK)
            tl.store(mask_ptr + (y + q // BS) * W + (x + q % BS), tl.full([PBLOCK], 1, tl.uint8), mask=q < BS * BS)


def _np2(n: int) -> int:
    return 1 << max(0, int(n - 1).bit_length())


class GpuTimer:
    """매칭 시간 측정. CUDA에서는 이벤트로 GPU 시간을 재서 추가 동기화를 만들지 않는다."""
    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"
        self.pairs, self.cpu_ms = [], []

    def start(self):
        if self.cuda:
            self._s = torch.cuda.Event(enable_timing=True)
            self._s.record()
        else:
            self._t = time.perf_counter()

    def stop(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.pairs.append((self._s, e))
        else:
            self.cpu_ms.append((time.perf_counter() - self._t) * 1000.0)

    def values(self) -> List[float]:
        return [s.elapsed_time(e) for s, e in self.pairs] if self.cuda else self.cpu_ms


class KConv2d(nn.Module):
    """전용 커널 conv 레이어. 가중치는 [K = kh*kw*Cin, Cout] 배치로 미리 바꿔 둔다 (DeepMon의 데이터 배치)."""
    def __init__(self, conv: nn.Conv2d, dtype: torch.dtype, tile: int, f16_dot: bool, keep_4d: bool):
        super().__init__()
        assert conv.groups == 1 and tuple(conv.dilation) == (1, 1)
        self.cin, self.cout = conv.in_channels, conv.out_channels
        self.kernel_size, self.stride, self.padding = conv.kernel_size, conv.stride, conv.padding
        kh, kw = self.kernel_size
        self.K = self.cin * kh * kw
        w = conv.weight.detach().float()
        self.register_buffer("wk", w.permute(2, 3, 1, 0).reshape(self.K, self.cout).contiguous().to(dtype))
        self.register_buffer("bias", conv.bias.detach().float().clone() if conv.bias is not None else None)
        if keep_4d:  # --dense-backend cudnn 용
            self.register_buffer("w4d", w.to(dtype).contiguous(memory_format=torch.channels_last))
        self.tile, self.f16_dot = tile, f16_dot
        self.dense_backend = "cudnn" if keep_4d else "triton"
        self.macs_per_px = self.K * self.cout
        self.full_macs = 0
        self.cached_output: Optional[torch.Tensor] = None

    def clear_cache(self):
        self.cached_output = None

    def _out_hw(self, h: int, w: int) -> Tuple[int, int]:
        (kh, kw), (sh, sw), (ph, pw) = self.kernel_size, self.stride, self.padding
        return (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1

    def _launch(self, x, out, mask_u8=None, flags=None, src=None, dy=0, dx=0, shift=False):
        _, _, h, w = x.shape
        ho, wo = out.shape[-2:]
        t = self.tile
        ntx = math.ceil(wo / t)
        grid = (math.ceil(ho / t) * ntx, math.ceil(self.cout / CONV_BLOCK_CO))
        cached = mask_u8 is not None
        _conv_kernel[grid](
            x, self.wk, self.bias if self.bias is not None else out, out,
            src if shift else out, mask_u8 if cached else out, flags if cached else out,
            h, w, self.cin, ho, wo, self.cout, self.K, ntx, self.kernel_size[1], dy, dx,
            SH=self.stride[0], SW=self.stride[1], PH=self.padding[0], PW=self.padding[1],
            TILE=t, BLOCK_CO=CONV_BLOCK_CO, BLOCK_K=CONV_BLOCK_K,
            HAS_BIAS=self.bias is not None, CACHED=cached, SHIFT=shift, F16_DOT=self.f16_dot,
            num_warps=4 if t == 8 else 8,
        )

    def forward_dense(self, x: torch.Tensor) -> torch.Tensor:
        ho, wo = self._out_hw(x.shape[-2], x.shape[-1])
        self.full_macs = self.macs_per_px * ho * wo
        if self.dense_backend == "cudnn":
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.conv2d(x, self.w4d, b, self.stride, self.padding).contiguous(memory_format=torch.channels_last)
        out = torch.empty((1, self.cout, ho, wo), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
        self._launch(x, out)
        return out

    def forward_cached(self, x: torch.Tensor, mask: torch.Tensor, offset: Tuple[int, int]):
        """DeepMon 캐싱 커널: 이전 출력 버퍼에서 미스 타일만 다시 계산. (실행 MAC 수는 GPU 텐서로 반환)"""
        ho, wo = mask.shape
        self.full_macs = self.macs_per_px * ho * wo
        t = self.tile
        nty, ntx = math.ceil(ho / t), math.ceil(wo / t)
        miss = (~mask).to(torch.float32)[None, None]
        miss = F.pad(miss, (0, ntx * t - wo, 0, nty * t - ho))
        flags = F.max_pool2d(miss, t, t).reshape(-1).to(torch.uint8)
        dy, dx = offset
        cached = self.cached_output
        shift = not (dy == 0 and dx == 0)
        out = torch.empty_like(cached) if shift else cached  # 오프셋 0이면 캐시 버퍼에 그대로 덮어씀
        self._launch(x, out, mask.contiguous().view(torch.uint8), flags, cached, dy, dx, shift)
        executed = flags.sum() * float(t * t * self.macs_per_px)
        return out, executed


class KernelBackbone(nn.Module):
    """전용 커널 백본. 활성값은 NHWC(channels_last)로 유지. fp16=True면 DeepMon HF."""
    def __init__(self, base: nn.Module, device: torch.device, fp16: bool = False, f16_dot: bool = False,
                 tile: int = CONV_TILE, dense_backend: str = "triton", name: str = ""):
        super().__init__()
        base = copy.deepcopy(base).float().cpu()
        self.name = name
        self.dtype = torch.float16 if fp16 else torch.float32
        layers = []
        for layer in base.features:
            if isinstance(layer, nn.Conv2d):
                layers.append(KConv2d(layer, self.dtype, tile, f16_dot and fp16, dense_backend == "cudnn"))
            else:
                layers.append(layer)
        self.features = nn.ModuleList(layers)
        self.avgpool = base.avgpool
        self.classifier = base.classifier.to(self.dtype)
        self.to(device).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        self.compiled = False
        self.reset_stats()

    @property
    def device(self) -> torch.device:
        return self.mean.device

    def reset_stats(self):
        self.macs_host, self.macs_dev = 0.0, None

    def macs_total(self) -> float:
        return self.macs_host + (float(self.macs_dev.item()) if self.macs_dev is not None else 0.0)

    def full_macs_total(self) -> float:
        return float(sum(l.full_macs for l in self.features if isinstance(l, KConv2d)))

    def clear_cache(self):
        for layer in self.features:
            if isinstance(layer, KConv2d):
                layer.clear_cache()

    def upload(self, frame_rgb: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(frame_rgb)).to(self.device)  # (H, W, 3) uint8

    def preprocess_gpu(self, f_u8: torch.Tensor) -> torch.Tensor:
        x = f_u8.permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
        x = (x - self.mean) / self.std
        return x.to(self.dtype).contiguous(memory_format=torch.channels_last)

    def preprocess(self, frame_rgb_224: np.ndarray) -> torch.Tensor:
        return self.preprocess_gpu(self.upload(frame_rgb_224))

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        init_mask: Optional[torch.Tensor] = None,
        init_offset: Tuple[int, int] = (0, 0),
        max_cache_conv: int = 0,
        store_cache: bool = False,
    ) -> Tuple[int, float]:
        # 원본 CachedCNNBackbone.forward 와 같은 흐름 (마스크 전파·캐시 저장 규칙 동일)
        mask = init_mask
        dy, dx = init_offset
        conv_idx = 0
        for layer in self.features:
            if isinstance(layer, KConv2d):
                if not x.is_contiguous(memory_format=torch.channels_last):
                    x = x.contiguous(memory_format=torch.channels_last)
                if mask is not None and conv_idx < max_cache_conv:
                    mask, (dy, dx) = propagate_mask(mask, dy, dx, layer.kernel_size, layer.stride, layer.padding)
                    if layer.cached_output is not None:
                        x, executed = layer.forward_cached(x, mask, (dy, dx))
                        self.macs_dev = executed if self.macs_dev is None else self.macs_dev + executed
                    else:
                        x = layer.forward_dense(x)
                        self.macs_host += layer.full_macs
                    if store_cache:
                        layer.cached_output = x
                else:
                    mask = None
                    x = layer.forward_dense(x)
                    self.macs_host += layer.full_macs
                    if store_cache and conv_idx < max_cache_conv:
                        layer.cached_output = x
                conv_idx += 1
            elif isinstance(layer, nn.MaxPool2d):
                if mask is not None:
                    mask, (dy, dx) = propagate_mask(mask, dy, dx, layer.kernel_size, layer.stride, layer.padding)
                x = layer(x)
            else:
                x = layer(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x).float()
        probs = F.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
        return int(pred.item()), float(conf.item())

    @torch.no_grad()
    def precompile(self, frame_rgb: np.ndarray) -> float:
        """DeepMon의 '커널 사전 컴파일': 측정 전에 모든 레이어의 dense / 캐싱(제자리) / 캐싱(오프셋 이동) 커널과
        매처 커널을 한 번씩 실행해 컴파일을 끝내 둔다."""
        t0 = time.perf_counter()
        x = self.preprocess(frame_rgb)
        for layer in self.features:
            if isinstance(layer, KConv2d):
                x = x.contiguous(memory_format=torch.channels_last)
                out = layer.forward_dense(x)
                m = torch.ones(out.shape[-2:], dtype=torch.bool, device=out.device)
                m[0, 0] = False
                m[-1, :] = False  # 오프셋 (1,1) 시험에서 범위 밖을 읽지 않도록 (실제로는 propagate_mask가 보장)
                m[:, -1] = False
                layer.cached_output = out.clone()
                layer.forward_cached(x, m, (0, 0))
                layer.forward_cached(x, m, (1, 1))
                layer.cached_output = None
                x = out
            else:
                x = layer(x)
        DeepMonKernelRunner(self).precompile(frame_rgb)
        DeepCacheKernelRunner(self).precompile(frame_rgb)
        self(self.preprocess(frame_rgb))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.compiled = True
        return time.perf_counter() - t0


# --- (A') DeepMon (kernel): 히스토그램 매칭 커널 + 캐싱 conv 커널 ---
class DeepMonKernelRunner:
    def __init__(self, backbone: KernelBackbone, grid_n: int = 8, bins: int = 16,
                 chi2_thresh: float = 0.005, max_cache_conv: int = 4, expire_frames: int = 10):
        self.backbone = backbone
        self.grid_n = grid_n
        self.bins = bins
        self.chi2_thresh = chi2_thresh
        self.max_cache_conv = max_cache_conv
        self.expire_frames = expire_frames
        dev = backbone.device
        self.hist = [torch.zeros(grid_n * grid_n * 3 * bins, dtype=torch.float32, device=dev) for _ in range(2)]
        self.cur = 0
        self.hits = torch.zeros(grid_n * grid_n, dtype=torch.uint8, device=dev)
        self.has_prev = False
        self.frame_since_reset = 0
        self.timer = GpuTimer(dev)
        self.hit_list: List[torch.Tensor] = []
        self.hit_list_noreset: List[torch.Tensor] = []

    def _hist(self, f_u8: torch.Tensor, with_prev: bool) -> Optional[torch.Tensor]:
        h, w, _ = f_u8.shape
        g = self.grid_n
        bh, bw = h // g, w // g
        mask = torch.zeros((h, w), dtype=torch.uint8, device=f_u8.device) if with_prev else None
        cur, prev = self.hist[self.cur], self.hist[1 - self.cur]
        _deepmon_hist_kernel[(g * g,)](
            f_u8, cur, prev, self.hits, mask if with_prev else cur, w, bh, bw, g, float(self.chi2_thresh),
            BINS=self.bins, BLOCK=_np2(bh * bw), HAS_PREV=with_prev, num_warps=4)
        self.cur = 1 - self.cur  # 이번 히스토그램이 다음 프레임의 '이전'이 됨
        return mask

    def precompile(self, frame_rgb: np.ndarray):
        f = self.backbone.upload(frame_rgb)
        self._hist(f, False)
        self._hist(f, True)

    def run_frame(self, frame_rgb: np.ndarray) -> int:
        bb = self.backbone
        f = bb.upload(frame_rgb)
        x = bb.preprocess_gpu(f)

        if not self.has_prev or self.frame_since_reset >= self.expire_frames:
            self._hist(f, False)
            bb.clear_cache()
            pred, _ = bb(x, init_mask=None, max_cache_conv=self.max_cache_conv, store_cache=True)
            self.has_prev = True
            self.frame_since_reset = 1
            self.hit_list.append(torch.zeros((), device=bb.device))
            return pred

        self.timer.start()
        mask = self._hist(f, True)
        self.timer.stop()
        hr = self.hits.float().mean()
        self.hit_list.append(hr)
        self.hit_list_noreset.append(hr)
        pred, _ = bb(x, init_mask=mask.view(torch.bool), init_offset=(0, 0),
                     max_cache_conv=self.max_cache_conv, store_cache=True)
        self.frame_since_reset += 1
        return pred


# --- (B') DeepCache (kernel): 다이아몬드 탐색 매처 커널 + 캐싱 conv 커널 ---
class DeepCacheKernelRunner:
    LDSP = DeepCacheRunner.LDSP
    SDSP = DeepCacheRunner.SDSP

    def __init__(self, backbone: KernelBackbone, block_size: int = 10, psnr_thresh: float = 20.0,
                 k_skip: int = 2, max_cache_conv: int = 13, expire_frames: int = 10, max_step: int = 4):
        self.backbone = backbone
        self.bs = block_size
        self.psnr_thresh = psnr_thresh
        self.k_skip = k_skip
        self.max_cache_conv = max_cache_conv
        self.expire_frames = expire_frames
        self.max_step = max_step
        dev = backbone.device
        self.ldsp = torch.tensor(self.LDSP, dtype=torch.int32, device=dev).flatten()
        self.sdsp = torch.tensor(self.SDSP, dtype=torch.int32, device=dev).flatten()
        # PSNR > T  <=>  SSE < 3*bs*bs * 255^2 / 10^(T/10)
        self.thr_sse = float(3 * block_size * block_size * (255.0 ** 2) / (10.0 ** (psnr_thresh / 10.0)))
        self.prev_u8: Optional[torch.Tensor] = None
        self.frame_since_reset = 0
        self._grid_hw = None
        self.timer = GpuTimer(dev)
        self.hit_list: List[torch.Tensor] = []
        self.hit_list_noreset: List[torch.Tensor] = []
        self.offsets: List[Tuple[int, int]] = []

    def _setup(self, h: int, w: int):
        bs, dev = self.bs, self.backbone.device
        nyb, nxb = h // bs, w // bs
        ys = [r * bs for r in range(0, nyb, self.k_skip) for _ in range(0, nxb, self.k_skip)]
        xs = [c * bs for _ in range(0, nyb, self.k_skip) for c in range(0, nxb, self.k_skip)]
        self.ys = torch.tensor(ys, dtype=torch.int32, device=dev)
        self.xs = torch.tensor(xs, dtype=torch.int32, device=dev)
        n = len(ys)
        self.dy_buf = torch.zeros(n, dtype=torch.int32, device=dev)
        self.dx_buf = torch.zeros(n, dtype=torch.int32, device=dev)
        self.ok_buf = torch.zeros(n, dtype=torch.int32, device=dev)
        self._grid_hw = (h, w)

    def _match(self, curr: torch.Tensor, prev: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w, _ = curr.shape
        if self._grid_hw != (h, w):
            self._setup(h, w)
        bs = self.bs
        nyb, nxb = h // bs, w // bs
        _diamond_kernel[(self.ys.numel(),)](
            curr, prev, self.ys, self.xs, self.ldsp, self.sdsp, self.dy_buf, self.dx_buf, self.ok_buf,
            h, w, self.thr_sse, MAX_STEP=self.max_step, BS=bs, BLOCK=_np2(3 * bs * bs), num_warps=4)
        ok = self.ok_buf
        cnt, sdy, sdx = torch.stack([ok.sum(), (self.dy_buf * ok).sum(), (self.dx_buf * ok).sum()]).tolist()
        mask = torch.zeros((h, w), dtype=torch.uint8, device=curr.device)
        if cnt == 0:
            return mask, (0, 0)
        my, mx = int(round(sdy / cnt)), int(round(sdx / cnt))  # 원본의 round(np.mean(...))과 같음
        _block_match_kernel[(nyb * nxb,)](
            curr, prev, mask, h, w, nxb, my, mx, self.thr_sse,
            BS=bs, BLOCK=_np2(3 * bs * bs), PBLOCK=_np2(bs * bs), num_warps=4)
        return mask, (my, mx)

    def precompile(self, frame_rgb: np.ndarray):
        f = self.backbone.upload(frame_rgb)
        self._match(f, f)

    def run_frame(self, frame_rgb: np.ndarray) -> int:
        bb = self.backbone
        f = bb.upload(frame_rgb)
        x = bb.preprocess_gpu(f)

        if self.prev_u8 is None or self.frame_since_reset >= self.expire_frames:
            bb.clear_cache()
            pred, _ = bb(x, init_mask=None, max_cache_conv=self.max_cache_conv, store_cache=True)
            self.prev_u8 = f
            self.frame_since_reset = 1
            self.hit_list.append(torch.zeros((), device=bb.device))
            return pred

        self.timer.start()
        mask, offset = self._match(f, self.prev_u8)
        self.timer.stop()
        hr = mask.float().mean()
        self.hit_list.append(hr)
        self.hit_list_noreset.append(hr)
        self.offsets.append(offset)
        pred, _ = bb(x, init_mask=mask.view(torch.bool), init_offset=offset,
                     max_cache_conv=self.max_cache_conv, store_cache=True)
        self.prev_u8 = f
        self.frame_since_reset += 1
        return pred


class CudnnBackbone(nn.Module):
    """참고용: torchvision 모델을 cuDNN으로 그대로 실행 (캐시 없음)"""
    def __init__(self, base: nn.Module, device: torch.device):
        super().__init__()
        base = copy.deepcopy(base).float().cpu()
        self.features, self.avgpool, self.classifier = base.features, base.avgpool, base.classifier
        self.to(device).eval()
        self.to(memory_format=torch.channels_last)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def clear_cache(self):
        pass

    def preprocess(self, frame_rgb_224: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(frame_rgb_224).to(self.mean.device, dtype=torch.float32)
        t = t.permute(2, 0, 1).unsqueeze(0) / 255.0
        return ((t - self.mean) / self.std).contiguous(memory_format=torch.channels_last)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, **_) -> Tuple[int, float]:
        x = torch.flatten(self.avgpool(self.features(x)), 1)
        probs = F.softmax(self.classifier(x), dim=1)
        conf, pred = torch.max(probs, dim=1)
        return int(pred.item()), float(conf.item())


class NoCacheRunner:
    """캐시 없이 전체 추론 (원본 memory.py의 No-Cache 측정과 같은 방식)"""
    def __init__(self, backbone):
        self.backbone = backbone

    def run_frame(self, frame_rgb: np.ndarray) -> int:
        return self.backbone(self.backbone.preprocess(frame_rgb), store_cache=False)[0]


# ==============================================================================
# 5. 비디오 로더 (Charades-Ego 쌍·분할 CSV 지원, 입력 영상이 없으면 원본과 같은 합성 영상)
# ==============================================================================
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv", ".webm")


def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def is_ego(path_or_name: str) -> bool:
    """Charades-Ego 규칙: id가 'EGO'로 끝나면 1인칭 영상 (005BU = 3인칭, 005BUEGO = 같은 각본의 1인칭)"""
    return _stem(path_or_name).endswith("EGO")


def pair_id(path_or_name: str) -> str:
    s = _stem(path_or_name)
    return s[:-3] if s.endswith("EGO") else s


def view_of(path_or_name: str) -> str:
    return "ego" if is_ego(path_or_name) else "third"


def read_split_ids(csv_path: str) -> set:
    """Charades-Ego 주석 CSV(CharadesEgo_v1_train/test*.csv)의 'id' 열 → 쌍 id 집합.
    CSV에 1인칭 id만 있어도(…_only1st.csv) 짝인 3인칭 영상까지 함께 선택된다."""
    with open(csv_path, newline="", encoding="utf-8-sig") as fp:
        rd = csv.DictReader(fp)
        key = next((k for k in (rd.fieldnames or []) if k and k.strip().lower() == "id"), None)
        if key is None:
            raise ValueError(f"'{csv_path}'에 id 열이 없습니다 (열: {rd.fieldnames})")
        return {pair_id(row[key].strip()) for row in rd if (row.get(key) or "").strip()}


def list_videos(path: Optional[str], max_videos: int = 0, view: str = "all",
                split_csv: Optional[str] = None, pairs_only: bool = False) -> List[Optional[str]]:
    """파일이면 그 파일 하나, 폴더면 하위 폴더까지 포함한 모든 영상. 없으면 [None] → 합성 영상.
    view: all / ego(1인칭만) / third(3인칭만), split_csv: 이 CSV의 id만 사용,
    pairs_only: 3인칭·1인칭이 모두 있는 쌍만 사용. 정렬은 쌍끼리 붙여서(3인칭 → 1인칭)."""
    if not path:
        return [None]
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        print(f"[경고] '{path}'를 찾지 못해 합성 테스트 영상을 사용합니다.")
        return [None]

    vids = []
    for root, _, files in os.walk(path):
        vids += [os.path.join(root, f) for f in files if f.lower().endswith(VIDEO_EXTS)]
    n_found = len(vids)
    if split_csv:
        ids = read_split_ids(split_csv)
        vids = [v for v in vids if pair_id(v) in ids]
    if pairs_only:
        views: Dict[str, set] = {}
        for v in vids:
            views.setdefault(pair_id(v), set()).add(is_ego(v))
        vids = [v for v in vids if len(views[pair_id(v)]) == 2]
    if view == "ego":
        vids = [v for v in vids if is_ego(v)]
    elif view == "third":
        vids = [v for v in vids if not is_ego(v)]
    vids.sort(key=lambda v: (pair_id(v), is_ego(v), v))
    if max_videos > 0:
        n = max_videos
        if pairs_only and view == "all":
            n = max(2, n - n % 2)  # 쌍이 깨지지 않게 짝수로
        vids = vids[:n]
    print(f"영상 검색: {n_found}개 발견 → 조건에 맞는 {len(vids)}개 사용"
          + (f" (3인칭 {sum(not is_ego(v) for v in vids)}, 1인칭 {sum(is_ego(v) for v in vids)})" if vids else ""))
    if vids:
        return vids
    print(f"[경고] '{path}'에서 조건에 맞는 영상을 찾지 못해 합성 테스트 영상을 사용합니다.")
    return [None]


def load_video_frames(video_path: str, max_frames: int = 200, size: int = 224,
                      start_sec: float = 0.0, stride: int = 1) -> Tuple[List[np.ndarray], float]:
    """start_sec초 지점부터 stride 프레임마다 하나씩, 최대 max_frames개를 읽는다. (프레임 목록, 원본 fps) 반환"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 0.0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    skip = int(round(start_sec * (fps if fps > 0 else 30.0)))
    stride = max(1, stride)
    frames, idx = [], 0
    while len(frames) < max_frames:
        if not cap.grab():
            break
        if idx >= skip and (idx - skip) % stride == 0:
            ok, bgr = cap.retrieve()
            if not ok:
                break
            frames.append(cv2.cvtColor(cv2.resize(bgr, (size, size)), cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return frames, fps


def load_or_create_frames(video_path: Optional[str], max_frames: int = 200, size: int = 224) -> List[np.ndarray]:
    frames = []
    if video_path:
        frames, _ = load_video_frames(video_path, max_frames, size)
        if frames:
            return frames
        print(f"[경고] '{video_path}'를 열 수 없어 합성 테스트 영상을 생성합니다.")

    # 정적 배경 + 천천히 움직이는 객체 + 중간 장면 전환이 있는 합성 영상
    for i in range(max_frames):
        bg_val = 210 if (i // 50) % 2 == 0 else 45
        img = np.full((size, size, 3), bg_val, dtype=np.uint8)
        shift = (i % 10) // 3
        cv2.rectangle(img, (20 + shift, 20), (80 + shift, 80), (120, 170, 90), -1)
        cx = 40 + (i * 2) % 140
        cy = 112 + int(25 * np.sin(i / 10.0))
        color = (220, 50, 50) if (i // 50) % 2 == 0 else (50, 140, 230)
        cv2.circle(img, (cx, cy), 22, color, -1)
        frames.append(img)
    return frames




# ==============================================================================
# 6. 메인 벤치마크: 원본(orig) vs 전용 커널(kernel) 비교
# ==============================================================================
def load_base_model(arch: str, weights_path: Optional[str] = None) -> nn.Module:
    """torchvision 사전학습 모델. weights_path: None=기본 가중치 자동 다운로드, 'none'=랜덤(테스트용), 그 외=로컬 .pth"""
    ctor = {"vgg16": (models.vgg16, models.VGG16_Weights.DEFAULT),
            "alexnet": (models.alexnet, models.AlexNet_Weights.DEFAULT)}
    fn, default_w = ctor[arch]
    if weights_path is None:
        return fn(weights=default_w)
    model = fn(weights=None)
    if weights_path.lower() != "none":
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return model


METHOD_ORDER = [
    "No-Cache (orig)", "DeepMon (orig)", "DeepCache (orig)",
    "No-Cache (kernel)", "DeepMon (kernel)", "DeepCache (kernel)",
    "No-Cache (kernel+HF)", "DeepMon (kernel+HF)",
    "No-Cache (cuDNN 참고)",
    "Potluck", "InFi-Skip", "InFi-Reuse",
]
METRIC_FIELDS = ["avg_latency_ms", "peak_vram_mb", "delta_rss_mb", "energy_per_frame_mj",
                 "hit", "hit_noreset", "lookup_ms", "mac_pct", "acc"]
CSV_FIELDS = ["video", "view", "method"] + METRIC_FIELDS + ["nvml_active"]


class BackbonePool:
    """측정 중인 백본만 GPU에 올려 Peak VRAM을 방법별로 비교할 수 있게 한다"""
    def __init__(self, device: torch.device):
        self.device = device
        self.items: Dict[str, nn.Module] = {}

    def add(self, key: str, bb: nn.Module):
        bb.clear_cache()
        if self.device.type == "cuda":
            bb.to("cpu")
        self.items[key] = bb

    def activate(self, key: str) -> nn.Module:
        if self.device.type == "cuda":
            for k, bb in self.items.items():
                if k != key:
                    bb.clear_cache()
                    bb.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
        bb = self.items[key]
        bb.to(self.device)
        bb.clear_cache()
        return bb


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure(make_runner, test_frames, warm_frames, monitor, backbone, device):
    """워밍업(같은 방법으로 몇 프레임) 후 새 러너로 측정. 원본과 커널 버전에 똑같이 적용한다."""
    if warm_frames:
        r = make_runner()
        for f in warm_frames:
            r.run_frame(f)
        backbone.clear_cache()
        _sync(device)
    if hasattr(backbone, "reset_stats"):
        backbone.reset_stats()
    runner = make_runner()
    monitor.start()
    preds = [runner.run_frame(f) for f in test_frames]
    res = monitor.stop(len(test_frames))
    backbone.clear_cache()
    return preds, res, runner


def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _gpu_mean(ts: List[torch.Tensor]) -> Optional[float]:
    return float(torch.stack([t.float() for t in ts]).mean().item()) if ts else None


def run_video(args, frames, device, pool: BackbonePool, monitor, opts):
    split_idx = max(30, int(len(frames) * 0.3))
    train_frames, test_frames = frames[:split_idx], frames[split_idx:]
    warm = train_frames[:args.warmup_frames]
    results: Dict[str, dict] = {}
    preds: Dict[str, list] = {}
    info: Dict[str, float] = {}
    ref_macs = {"v": None}

    def record(name, p, res, hit=None, hit_nr=None, lookup=None, macs=None):
        preds[name] = p
        mac_pct = None
        if macs is not None and ref_macs["v"]:
            mac_pct = 100.0 * macs / ref_macs["v"]
        results[name] = dict(res, hit=hit, hit_noreset=hit_nr, lookup_ms=lookup, mac_pct=mac_pct)

    # ---------------- 원본 memory.py (orig) ----------------
    orig = pool.activate("orig")
    for _ in range(3):  # 원본과 같은 워밍업
        orig(orig.preprocess(train_frames[0]), store_cache=False)
    p, res, _ = measure(lambda: NoCacheRunner(orig), test_frames, warm, monitor, orig, device)
    record("No-Cache (orig)", p, res, hit=0.0)
    gt_preds = p  # 원본 memory.py와 같은 정답 기준

    p, res, r = measure(lambda: DeepMonRunner(orig, grid_n=8, chi2_thresh=0.005, max_cache_conv=args.deepmon_layers),
                        test_frames, warm, monitor, orig, device)
    record("DeepMon (orig)", p, res, 100 * np.mean(r.hit_ratios), 100 * (_mean(r.hit_ratios_noreset) or 0),
           _mean(r.lookup_ms))
    p, res, r = measure(lambda: DeepCacheRunner(orig, block_size=10, psnr_thresh=20.0, k_skip=2,
                                                max_cache_conv=args.deepcache_layers),
                        test_frames, warm, monitor, orig, device)
    record("DeepCache (orig)", p, res, 100 * np.mean(r.hit_ratios), 100 * (_mean(r.hit_ratios_noreset) or 0),
           _mean(r.lookup_ms))

    target_classes: set = set()
    if not args.skip_others:
        train_labels = [orig(orig.preprocess(f), store_cache=False)[0] for f in train_frames]
        uniq_counts = Counter(train_labels).most_common()
        top_k = max(1, len(uniq_counts) // 2)
        target_classes = {cls for cls, _ in uniq_counts[:top_k]}
        infi_skip = InFiSkipRunner(orig, target_classes=target_classes, threshold=0.5)
        infi_skip.train_filter(train_frames, train_labels, epochs=15)
        infi_reuse = InFiReuseRunner(orig, cache_size=100, k_nn=5, theta_t=0.5)
        infi_reuse.train_filter(train_frames, train_labels, epochs=15)

        p, res, r = measure(lambda: PotluckRunner(orig, max_cache_size=300, warmup_z=30),
                            test_frames, [], monitor, orig, device)
        record("Potluck", p, res, hit=100.0 * r.hits / r.total)
        monitor.start()
        p = [infi_skip.run_frame(f) for f in test_frames]
        res = monitor.stop(len(test_frames))
        record("InFi-Skip", p, res, hit=100.0 * infi_skip.skipped / infi_skip.total)
        monitor.start()
        p = [infi_reuse.run_frame(f) for f in test_frames]
        res = monitor.stop(len(test_frames))
        record("InFi-Reuse", p, res, hit=100.0 * infi_reuse.hits / infi_reuse.total)
        del infi_skip, infi_reuse

    # ---------------- 전용 커널 버전 (kernel) ----------------
    def kernel_rows(key, suffix, with_deepcache):
        bb = pool.activate(key)
        if not bb.compiled:
            info[f"precompile_{key}"] = bb.precompile(train_frames[0])
        p, res, r = measure(lambda: NoCacheRunner(bb), test_frames, warm, monitor, bb, device)
        if ref_macs["v"] is None:
            ref_macs["v"] = bb.full_macs_total()
        record(f"No-Cache ({suffix})", p, res, hit=0.0, macs=bb.macs_total() / len(test_frames))
        p, res, r = measure(lambda: DeepMonKernelRunner(bb, grid_n=8, chi2_thresh=0.005,
                                                        max_cache_conv=args.deepmon_layers),
                            test_frames, warm, monitor, bb, device)
        record(f"DeepMon ({suffix})", p, res, 100 * _gpu_mean(r.hit_list),
               100 * (_gpu_mean(r.hit_list_noreset) or 0), _mean(r.timer.values()),
               bb.macs_total() / len(test_frames))
        if with_deepcache:
            p, res, r = measure(lambda: DeepCacheKernelRunner(bb, block_size=10, psnr_thresh=20.0, k_skip=2,
                                                              max_cache_conv=args.deepcache_layers),
                                test_frames, warm, monitor, bb, device)
            record(f"DeepCache ({suffix})", p, res, 100 * _gpu_mean(r.hit_list),
                   100 * (_gpu_mean(r.hit_list_noreset) or 0), _mean(r.timer.values()),
                   bb.macs_total() / len(test_frames))

    if opts["kernel"]:
        kernel_rows("k32", "kernel", True)
        if opts["hf"]:
            kernel_rows("k16", "kernel+HF", False)
    if opts["cudnn_ref"]:
        ref = pool.activate("cudnn")
        p, res, _ = measure(lambda: NoCacheRunner(ref), test_frames, warm, monitor, ref, device)
        record("No-Cache (cuDNN 참고)", p, res, hit=0.0)

    # ---------------- 정확도: No-Cache (orig) 대비 top-1 일치율 (원본 memory.py와 같은 기준) ----------------
    def acc(ps):
        return 100.0 * sum(a == g for a, g in zip(ps, gt_preds)) / len(gt_preds)

    def acc_skip(ps):
        return 100.0 * sum(a == (g if g in target_classes else None) for a, g in zip(ps, gt_preds)) / len(gt_preds)

    for name, ps in preds.items():
        results[name]["acc"] = acc_skip(ps) if name == "InFi-Skip" else acc(ps)
    return results, info, len(train_frames), len(test_frames)


def _fmt(v, spec, width):
    return f"{'-':>{width}}" if v is None else f"{v:>{width}{spec}}"


def print_table(results: Dict[str, dict], title: str):
    print(f"\n### {title}")
    hdr = (f"{'Method':<22} | {'Lat(ms)':>8} | {'VRAM(MB)':>8} | {'dRSS(MB)':>8} | {'E(mJ/f)':>8} | "
           f"{'Hit(%)':>6} | {'Hit*(%)':>7} | {'Lookup':>7} | {'MAC(%)':>6} | {'Acc(%)':>6}")
    print(hdr)
    print("-" * len(hdr))
    for name in METHOD_ORDER:
        r = results.get(name)
        if r is None:
            continue
        print(f"{name:<22} | {_fmt(r['avg_latency_ms'], '.2f', 8)} | {_fmt(r['peak_vram_mb'], '.0f', 8)} | "
              f"{_fmt(r['delta_rss_mb'], '.0f', 8)} | {_fmt(r['energy_per_frame_mj'], '.1f', 8)} | "
              f"{_fmt(r['hit'], '.1f', 6)} | {_fmt(r['hit_noreset'], '.1f', 7)} | "
              f"{_fmt(r['lookup_ms'], '.2f', 7)} | {_fmt(r['mac_pct'], '.1f', 6)} | {_fmt(r['acc'], '.1f', 6)}")


def print_kernel_effect(results: Dict[str, dict], title: str):
    """보고서용 요약: 같은 알고리즘을 원본 코드 → 전용 커널로 바꿨을 때의 변화"""
    pairs = [("No-Cache", "No-Cache (orig)", "No-Cache (kernel)"),
             ("DeepMon", "DeepMon (orig)", "DeepMon (kernel)"),
             ("DeepCache", "DeepCache (orig)", "DeepCache (kernel)"),
             ("DeepMon+HF", "DeepMon (orig)", "DeepMon (kernel+HF)")]
    rows = [(n, results[a], results[b]) for n, a, b in pairs if a in results and b in results]
    if not rows:
        return
    base_o = results.get("No-Cache (orig)", {}).get("avg_latency_ms")
    base_k = results.get("No-Cache (kernel)", {}).get("avg_latency_ms")
    print(f"\n### 커널 효과 요약: {title}  (같은 알고리즘, 원본 코드 → 전용 커널)")
    hdr = (f"{'Method':<11} | {'Lat orig':>8} | {'Lat kern':>8} | {'속도향상':>6} | {'Lookup orig':>11} | "
           f"{'Lookup kern':>11} | {'E orig':>7} | {'E kern':>7} | {'Acc orig':>8} | {'Acc kern':>8} | {'기준선 대비':>9}")
    print(hdr)
    print("-" * (len(hdr) + 6))
    for n, o, k in rows:
        sp = o["avg_latency_ms"] / k["avg_latency_ms"] if k["avg_latency_ms"] else None
        vs = None
        if n != "No-Cache" and base_o and base_k:
            # 각 구현 안에서 No-Cache 대비 지연시간 비율 (orig → kernel)
            vs = f"{o['avg_latency_ms'] / base_o:.2f}→{k['avg_latency_ms'] / base_k:.2f}"
        print(f"{n:<11} | {_fmt(o['avg_latency_ms'], '.2f', 8)} | {_fmt(k['avg_latency_ms'], '.2f', 8)} | "
              f"{_fmt(sp, '.2f', 5)}x | {_fmt(o.get('lookup_ms'), '.2f', 11)} | {_fmt(k.get('lookup_ms'), '.2f', 11)} | "
              f"{_fmt(o['energy_per_frame_mj'], '.0f', 7)} | {_fmt(k['energy_per_frame_mj'], '.0f', 7)} | "
              f"{_fmt(o['acc'], '.1f', 8)} | {_fmt(k['acc'], '.1f', 8)} | {vs if vs else '-':>9}")
    print("* 기준선 대비: 각 구현의 No-Cache 대비 지연시간 비율 (1 미만이면 캐싱이 기준선보다 빠름)")


def aggregate(results_list: List[Dict[str, dict]]) -> Dict[str, dict]:
    agg: Dict[str, dict] = {}
    for name in METHOD_ORDER:
        rows = [r[name] for r in results_list if name in r]
        if rows:
            agg[name] = {k: _mean([row.get(k) for row in rows]) for k in METRIC_FIELDS}
    return agg


def main():
    parser = argparse.ArgumentParser(description="원본 memory.py vs DeepMon/DeepCache 전용 커널 비교")
    parser.add_argument("--video", type=str, default=None, help="영상 파일 또는 폴더 (하위 폴더 포함). 없으면 합성 영상")
    parser.add_argument("--model", type=str, default="vgg16", choices=["vgg16", "alexnet"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--weights", type=str, default=None, help="로컬 가중치 .pth 경로 (생략 시 자동 다운로드)")
    parser.add_argument("--max-frames", type=int, default=200, help="영상당 최대 프레임 수")
    parser.add_argument("--max-videos", type=int, default=0, help="폴더 입력 시 최대 영상 수 (0=전부)")
    parser.add_argument("--view", type=str, default="all", choices=["all", "ego", "third"], help="Charades-Ego 시점 필터")
    parser.add_argument("--split-csv", type=str, default=None, help="Charades-Ego 주석 CSV (이 id만 사용)")
    parser.add_argument("--pairs-only", action="store_true", help="3인칭·1인칭 쌍이 모두 있는 영상만")
    parser.add_argument("--start-sec", type=float, default=0.0, help="앞부분 건너뛸 초")
    parser.add_argument("--frame-stride", type=int, default=1, help="N프레임마다 1장 사용")
    parser.add_argument("--deepmon-layers", type=int, default=4, help="DeepMon이 캐시할 앞쪽 conv 수 (원본: 4)")
    parser.add_argument("--deepcache-layers", type=int, default=13, help="DeepCache가 캐시할 앞쪽 conv 수 (원본: 13)")
    parser.add_argument("--no-hf", action="store_true", help="(kernel+HF) 측정 생략")
    parser.add_argument("--f16-dot", action="store_true",
                        help="HF에서 곱셈까지 FP16으로 (기본: FP16 저장·FP32 계산. GTX 16 시리즈는 FP16 결함 주의)")
    parser.add_argument("--tile", type=int, default=8, choices=[8, 16], help="캐싱 커널의 출력 타일 크기")
    parser.add_argument("--dense-backend", type=str, default="triton", choices=["triton", "cudnn"],
                        help="커널 버전에서 캐시하지 않는 conv를 무엇으로 계산할지 (기본: 전용 커널)")
    parser.add_argument("--no-cudnn-ref", action="store_true", help="No-Cache (cuDNN 참고) 행 생략")
    parser.add_argument("--skip-others", action="store_true", help="Potluck·InFi 측정 생략 (시간 단축)")
    parser.add_argument("--warmup-frames", type=int, default=5, help="방법별 측정 전 워밍업 프레임 수")
    parser.add_argument("--csv", type=str, default=None, help="영상별 결과 CSV 경로")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.allow_tf32 = False      # FP32 비교를 위해 TF32 끔 (원본과 같은 정밀도)
    torch.backends.cuda.matmul.allow_tf32 = False

    interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
    kernel_ok = HAS_TRITON and (device.type == "cuda" or interp)
    if not kernel_ok:
        why = "Triton이 설치되어 있지 않습니다" if not HAS_TRITON else "CPU에서는 TRITON_INTERPRET=1일 때만 커널을 실행합니다"
        print(f"[알림] 커널 버전을 건너뜁니다: {why}")
    opts = {"kernel": kernel_ok, "hf": kernel_ok and not args.no_hf and (device.type == "cuda" or interp),
            "cudnn_ref": not args.no_cudnn_ref and device.type == "cuda"}

    videos = list_videos(args.video, args.max_videos, args.view, args.split_csv, args.pairs_only)
    print(f"=== 환경: Device={device}, Model={args.model}, NVML={HAS_NVML and device.type == 'cuda'}, "
          f"Triton={triton.__version__ if HAS_TRITON else '없음'}, tile={args.tile}, dense={args.dense_backend}, "
          f"HF={opts['hf']}{' (FP16 dot)' if args.f16_dot else ''} ===")

    base = load_base_model(args.model, args.weights).eval()
    pool = BackbonePool(device)
    pool.add("orig", CachedCNNBackbone(args.model, device, base=base))
    if opts["kernel"]:
        pool.add("k32", KernelBackbone(base, device, tile=args.tile, dense_backend=args.dense_backend, name="k32"))
        if opts["hf"]:
            pool.add("k16", KernelBackbone(base, device, fp16=True, f16_dot=args.f16_dot, tile=args.tile,
                                           dense_backend=args.dense_backend, name="k16"))
    if opts["cudnn_ref"]:
        pool.add("cudnn", CudnnBackbone(base, device))
    del base
    monitor = ResourceMonitor(device)

    all_results: List[Tuple[str, str, Dict[str, dict]]] = []
    for vi, vpath in enumerate(videos):
        vname = os.path.basename(vpath) if vpath else "synthetic"
        if vpath:
            frames, fps = load_video_frames(vpath, args.max_frames, start_sec=args.start_sec, stride=args.frame_stride)
        else:
            frames, fps = load_or_create_frames(None, args.max_frames), 0.0
        if len(frames) < 45:
            print(f"[건너뜀] {vname}: 프레임 {len(frames)}개 (최소 45개 필요)")
            continue
        results, info, n_tr, n_te = run_video(args, frames, device, pool, monitor, opts)
        for k, v in info.items():
            print(f"[커널 사전 컴파일] {k.replace('precompile_', '')}: {v:.1f}s (처음 한 번만)")
        view = view_of(vname)
        print(f"\n[{vi + 1}/{len(videos)}] {vname} ({'1인칭' if view == 'ego' else '3인칭'}"
              f"{f', {fps:.1f}fps' if fps else ''}): 프레임 {len(frames)} (학습 {n_tr}, 측정 {n_te})")
        print_table(results, vname)
        if len(videos) == 1:
            print_kernel_effect(results, vname)
        all_results.append((vname, view, results))

    if not all_results:
        return
    if len(all_results) > 1:
        agg = aggregate([r for _, _, r in all_results])
        print_table(agg, f"평균: 전체 ({len(all_results)}개 영상)")
        views_present = {v for _, v, _ in all_results}
        if views_present == {"ego", "third"}:
            for view, label in (("third", "3인칭"), ("ego", "1인칭 (EGO)")):
                sub = [r for _, v, r in all_results if v == view]
                print_table(aggregate(sub), f"평균: {label} ({len(sub)}개 영상)")
        print_kernel_effect(agg, f"전체 평균 ({len(all_results)}개 영상)")

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as fp:
            wr = csv.DictWriter(fp, fieldnames=CSV_FIELDS)
            wr.writeheader()
            for vname, view, results in all_results:
                for name in METHOD_ORDER:
                    if name in results:
                        row = {k: results[name].get(k) for k in METRIC_FIELDS + ["nvml_active"]}
                        wr.writerow({"video": vname, "view": view, "method": name, **row})
        print(f"\nCSV 저장: {args.csv}")

    nvml = all_results[0][2]["No-Cache (orig)"]["nvml_active"]
    print("\n* (orig) = 원본 memory.py 코드 그대로, (kernel) = 같은 알고리즘을 전용 커널(Triton)로 실행")
    print("* Lat: 프레임당 평균 지연시간 / VRAM: 해당 방법의 백본만 GPU에 올린 상태의 최대 할당량")
    print("* Hit: 리셋 프레임 포함 평균 (원본과 같은 정의) / Hit*: 리셋 프레임 제외")
    print("* Lookup: 매칭 시간(ms). orig = CPU 시간, kernel = GPU 커널 시간 (CUDA 이벤트)")
    print("* MAC: 실행한 conv 연산량 (커널 버전만, 미스 타일 단위) / Acc: No-Cache (orig) 대비 top-1 일치율")
    print(f"* 에너지: {'GPU NVML 실측' if nvml else 'CPU 간이 추정'} (Idle 차감, CPU에서 도는 원본 매처 전력은 미포함)")


if __name__ == "__main__":
    main()
