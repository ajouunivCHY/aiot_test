"""
DeepMon / DeepCache GPU 최적화 벤치마크 (원본 memory.py 확장판)

원본 구현(unfold + CPU 매처)은 그대로 남겨 두고, 아래 GPU 최적화 버전을 추가했다.

[DeepMon 논문 GPU 최적화 → 이 코드의 대응]
  - CA (Convolutional Layer Caching): GPU 히스토그램 매처 + 타일 단위 희소 conv
        캐시된 출력 버퍼를 그대로 두고, 캐시 미스가 있는 타일만 모아 cuDNN conv 1회로 계산해 덮어씀
  - HF (Half Floating-point): 모델 전체 FP16
  - DC (Tucker-2 분해): 3x3 conv → 1x1 / kxk / 1x1 (랭크는 특이값 에너지 비율로 선택, 파인튜닝 없음)
  - unfold 없는 conv / [H x W x C] 레이아웃: cuDNN F.conv2d (+ 선택적으로 --channels-last)
  - GPU local memory 커널, 커널 사전 컴파일: cuDNN 자체 최적화 + 워밍업으로 대체

[DeepCache 논문 GPU 최적화 → 이 코드의 대응]
  - 이미지 매처 GPU 오프로드: 모든 블록에 대해 다이아몬드 탐색을 동시에 수행 (배치 다이아몬드 서치)
  - 재사용 영역 전파 + 타일 단위 희소 conv (DeepMon-GPU와 같은 엔진)

실행 예:
  python memory_gpu.py --video data/videos/v_Billiards_g01_c01.avi --model vgg16
  python memory_gpu.py --video data/videos --model vgg16 --tucker-energy 0.9 --csv results/vgg16.csv

Charades-Ego (3인칭 005BU.mp4 ↔ 1인칭 005BUEGO.mp4 쌍):
  python memory_gpu.py --video data/CharadesEgo/CharadesEgo_v1_480 \\
      --split-csv data/CharadesEgo/CharadesEgo/CharadesEgo_v1_test.csv --pairs-only --max-videos 20 \\
      --csv results/charadesego_vgg16.csv
  → 영상별 표 + 전체 평균 + 3인칭 평균 + 1인칭 평균이 출력된다.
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

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x 호환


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
        psutil.cpu_percent(interval=None)  # CPU 폴백용 기준점 초기화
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
# 2. [원본] 부분 연산 재사용이 가능한 공통 백본 래퍼 (CachedConv2d + VGG16/AlexNet)
#    ※ 비교 기준(DeepMon 논문의 Basic-GPU에 해당)으로 그대로 유지
# ==============================================================================
def load_base_model(arch: str, weights_path: Optional[str] = None) -> nn.Module:
    """torchvision 사전학습 모델 로드.
    weights_path: None → torchvision 기본 가중치(자동 다운로드/캐시), 'none' → 랜덤 초기화(테스트용),
                  그 외 → 로컬 .pth(state_dict) 파일 경로"""
    ctor = {"vgg16": (models.vgg16, models.VGG16_Weights.DEFAULT),
            "alexnet": (models.alexnet, models.AlexNet_Weights.DEFAULT)}
    if arch not in ctor:
        raise ValueError(f"Unsupported arch: {arch}")
    fn, default_w = ctor[arch]
    if weights_path is None:
        return fn(weights=default_w)
    model = fn(weights=None)
    if weights_path.lower() != "none":
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
    return model


def propagate_mask(
    mask: torch.Tensor,
    dy: int,
    dx: int,
    kernel_size,
    stride,
    padding,
    pad_reusable: bool = False,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Conv/MaxPool 통과 시 재사용 영역 침식(Cache Erosion) 및 오프셋 전파
    pad_reusable=True: 오프셋이 0이면 zero-padding은 두 프레임에서 똑같으므로 재사용 가능으로 취급
                       (논문·원본에는 없는 추가 최적화. 기본값 False = 원본과 동일)"""
    k = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    s = (stride, stride) if isinstance(stride, int) else stride
    p = (padding, padding) if isinstance(padding, int) else padding

    mask_f = mask.float().unsqueeze(0).unsqueeze(0)
    if pad_reusable and dy == 0 and dx == 0 and (p[0] > 0 or p[1] > 0):
        mask_f = F.pad(mask_f, (p[1], p[1], p[0], p[0]), value=1.0)
        next_mask = F.avg_pool2d(mask_f, kernel_size=k, stride=s, padding=0) >= (1.0 - 1e-6)
    else:
        # count_include_pad=True로 패딩(0)이 닿는 경계도 안전하게 침식 처리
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
    """[원본] Unfold + Sparse Matmul로 캐시 미스 픽셀만 실제 연산하는 Conv2d"""
    def __init__(self, orig_conv: nn.Conv2d):
        super().__init__()
        self.in_channels = orig_conv.in_channels
        self.out_channels = orig_conv.out_channels
        self.kernel_size = orig_conv.kernel_size
        self.stride = orig_conv.stride
        self.padding = orig_conv.padding
        self.register_buffer("weight_2d", orig_conv.weight.detach().reshape(self.out_channels, -1).clone())
        if orig_conv.bias is not None:
            self.register_buffer("bias", orig_conv.bias.detach().clone())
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
    """[원본] unfold 기반 백본. base를 주면 해당 모델의 가중치를 복사해 사용"""
    def __init__(self, arch: str = "vgg16", device: torch.device = torch.device("cpu"),
                 base: Optional[nn.Module] = None):
        super().__init__()
        base = copy.deepcopy(base) if base is not None else load_base_model(arch)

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
# 2-B. [GPU 최적화] 타일 단위 희소 conv + 단일 동기화 재사용 계획 + FP16 + Tucker-2
# ==============================================================================
def _rank_for_energy(s: torch.Tensor, energy: float) -> int:
    e = torch.cumsum(s ** 2, 0) / torch.sum(s ** 2)
    return int(torch.searchsorted(e, torch.tensor(energy, dtype=e.dtype)).item()) + 1


def tucker2_decompose(conv: nn.Conv2d, energy: float, min_saving: float = 0.1):
    """DeepMon 6.4절: Tucker-2 분해 (HOSVD). 1x1(Cin→R_in) → kxk(R_in→R_out) → 1x1(R_out→Cout).
    랭크는 모드별 특이값 에너지 비율(energy)을 만족하는 최소값 (논문의 '분산 기준 이분 탐색'과 같은 결과).
    연산량이 min_saving 이상 줄지 않으면 분해하지 않고 None 반환. (논문과 달리 파인튜닝 없음)"""
    w = conv.weight.detach().double().cpu()
    cout, cin, kh, kw = w.shape
    if (kh == 1 and kw == 1) or cin <= 3 or conv.groups != 1:
        return None
    u_out, s_out, _ = torch.linalg.svd(w.reshape(cout, -1), full_matrices=False)
    u_in, s_in, _ = torch.linalg.svd(w.permute(1, 0, 2, 3).reshape(cin, -1), full_matrices=False)
    r_out = min(_rank_for_energy(s_out, energy), cout)
    r_in = min(_rank_for_energy(s_in, energy), cin)

    sh, sw = conv.stride
    macs_orig = cin * cout * kh * kw
    macs_new = cin * r_in * sh * sw + r_in * r_out * kh * kw + r_out * cout
    if macs_new > (1.0 - min_saving) * macs_orig:
        return None

    u_out, u_in = u_out[:, :r_out], u_in[:, :r_in]
    core = torch.einsum("oikl,or,is->rskl", w, u_out, u_in)
    first = nn.Conv2d(cin, r_in, 1, bias=False)
    mid = nn.Conv2d(r_in, r_out, (kh, kw), stride=conv.stride, padding=conv.padding, bias=False)
    last = nn.Conv2d(r_out, cout, 1, bias=conv.bias is not None)
    dtype = conv.weight.dtype
    first.weight.data.copy_(u_in.t()[:, :, None, None].to(dtype))
    mid.weight.data.copy_(core.to(dtype))
    last.weight.data.copy_(u_out[:, :, None, None].to(dtype))
    if conv.bias is not None:
        last.bias.data.copy_(conv.bias.detach())
    return [first, mid, last], (r_in, r_out)


def _pick_tile(h: int, w: int, candidates=(16, 14, 11, 9, 8, 7)) -> int:
    """출력 맵을 나눌 타일 크기. 맵 크기를 나누어떨어지게 하면서 한 변에 4개 이상 타일이 생기는 최대값"""
    divs = [t for t in candidates if h % t == 0 and w % t == 0]
    good = [t for t in divs if h // t >= 4 and w // t >= 4]
    if good:
        return max(good)
    if divs:
        return min(divs)
    return 8


class _PlanEntry:
    __slots__ = ("mask", "mask_full", "offset", "h", "w", "t", "nty", "ntx",
                 "n_tiles", "n_active", "n_reuse", "ty", "tx")


class GPUCachedConv2d(nn.Module):
    """cuDNN conv + 타일 단위 희소 연산.
    DeepMon 6.3절처럼 출력 버퍼를 캐시 값으로 채워 두고, 캐시 미스가 있는 타일만 (halo 포함) 모아
    배치 conv 한 번으로 계산해 덮어쓴다. 재사용 가능한 픽셀에는 항상 캐시 값을 쓰므로
    결과는 원본(픽셀 단위) 구현과 같고, 타일 크기는 속도에만 영향을 준다."""
    def __init__(self, conv: nn.Conv2d, group: int):
        super().__init__()
        assert conv.groups == 1 and tuple(conv.dilation) == (1, 1)
        self.conv = conv
        self.group = group  # 원본 모델에서 몇 번째 conv인지 (Tucker 분해 시 3개가 같은 group)
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.out_channels = conv.out_channels
        self.macs_per_px = conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1] * conv.out_channels
        self.full_macs = 0
        self.dense_threshold = 0.6
        self.channels_last = False
        self.cached_output: Optional[torch.Tensor] = None

    def clear_cache(self):
        self.cached_output = None

    def forward_dense(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        y = self.conv(x)
        self.full_macs = self.macs_per_px * y.shape[-2] * y.shape[-1]
        return y, float(self.full_macs)

    def _fmt(self):
        return torch.channels_last if self.channels_last else torch.contiguous_format

    def _base_buffer(self, e: _PlanEntry) -> torch.Tensor:
        """출력 버퍼 = 이전 프레임 출력(오프셋만큼 이동). 오프셋 0이고 패딩이 없으면 캐시 버퍼를 그대로 덮어씀"""
        cached = self.cached_output
        hp, wp = e.nty * e.t, e.ntx * e.t
        dy, dx = e.offset
        if dy == 0 and dx == 0 and hp == e.h and wp == e.w:
            return cached
        buf = torch.empty((1, self.out_channels, hp, wp), device=cached.device, dtype=cached.dtype,
                          memory_format=self._fmt())
        h, w = e.h, e.w
        y0, y1 = max(0, -dy), h - max(0, dy)
        x0, x1 = max(0, -dx), w - max(0, dx)
        if y1 > y0 and x1 > x0:
            buf[..., y0:y1, x0:x1] = cached[..., y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        return buf

    def _tile_conv(self, x: torch.Tensor, e: _PlanEntry) -> torch.Tensor:
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        t = e.t
        patch_h, patch_w = (t - 1) * sh + kh, (t - 1) * sw + kw
        need_h, need_w = (e.nty * t - 1) * sh + kh, (e.ntx * t - 1) * sw + kw
        h_in, w_in = x.shape[-2:]
        extra_h = max(0, need_h - (h_in + 2 * ph))
        extra_w = max(0, need_w - (w_in + 2 * pw))
        xp = F.pad(x, (pw, pw + extra_w, ph, ph + extra_h))
        patches = xp.unfold(2, patch_h, t * sh).unfold(3, patch_w, t * sw)  # (1, C, nTy, nTx, Ph, Pw) view
        sel = patches[0, :, e.ty, e.tx].permute(1, 0, 2, 3)               # (N, C, Ph, Pw)
        sel = sel.contiguous(memory_format=self._fmt())
        return F.conv2d(sel, self.conv.weight, self.conv.bias, stride=self.stride, padding=0)  # (N, Cout, T, T)

    def forward_cached(self, x: torch.Tensor, e: _PlanEntry) -> Tuple[torch.Tensor, float]:
        if e.n_reuse == 0 or self.cached_output is None:
            return self.forward_dense(x)

        base = self._base_buffer(e)
        h, w, t = e.h, e.w, e.t
        if e.n_active > 0 and e.n_active >= self.dense_threshold * e.n_tiles:
            # 미스 타일이 많으면 전체 conv 후 마스크 합성이 더 빠름
            y = self.conv(x)
            out = torch.where(e.mask[None, None], base[..., :h, :w], y)
            self.full_macs = self.macs_per_px * h * w
            return out, float(self.full_macs)

        executed = 0.0
        if e.n_active > 0:
            y = self._tile_conv(x, e)
            out5 = base[0].view(self.out_channels, e.nty, t, e.ntx, t)
            old = out5[:, e.ty, :, e.tx, :]                                   # (N, C, T, T)
            m = e.mask_full.view(e.nty, t, e.ntx, t)[e.ty, :, e.tx, :]         # (N, T, T)
            out5[:, e.ty, :, e.tx, :] = torch.where(m[:, None], old, y)
            executed = float(self.macs_per_px * e.n_active * t * t)
        if base.shape[-2] != h or base.shape[-1] != w:
            base = base[..., :h, :w].contiguous(memory_format=self._fmt())
        self.full_macs = self.macs_per_px * h * w
        return base, executed


class GPUCachedBackbone(nn.Module):
    """GPU 최적화 백본. fp16=True → DeepMon HF, tucker_energy → DeepMon DC.
    재사용 마스크가 주어지면 모든 레이어의 마스크·타일 목록을 미리 계산하고
    CPU-GPU 동기화는 프레임당 한 번만 한다 (원본은 캐시 레이어마다 약 5회)."""
    def __init__(self, base: nn.Module, device: torch.device, fp16: bool = False,
                 channels_last: bool = False, tucker_energy: Optional[float] = None,
                 dense_threshold: float = 0.6, reuse_border: bool = False, name: str = ""):
        super().__init__()
        base = copy.deepcopy(base).float().cpu()
        self.name = name
        self.reuse_border = reuse_border
        self.tucker_ranks: List[Tuple[int, int, int]] = []
        layers, group = [], 0
        for layer in base.features:
            if isinstance(layer, nn.Conv2d):
                parts = [layer]
                if tucker_energy is not None:
                    dec = tucker2_decompose(layer, tucker_energy)
                    if dec is not None:
                        parts, (r_in, r_out) = dec
                        self.tucker_ranks.append((group, r_in, r_out))
                for p in parts:
                    m = GPUCachedConv2d(p, group)
                    m.dense_threshold = dense_threshold
                    m.channels_last = channels_last
                    layers.append(m)
                group += 1
            else:
                layers.append(layer)
        self.features = nn.ModuleList(layers)
        self.avgpool = base.avgpool
        self.classifier = base.classifier
        self.dtype = torch.float16 if fp16 else torch.float32
        self.channels_last = channels_last
        self.to(device=device, dtype=self.dtype)
        if channels_last:
            self.to(memory_format=torch.channels_last)
        self.eval()
        # 정규화 상수는 FP32로 유지 (전처리 후 dtype 변환)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        self.last_macs = 0.0
        self.last_plan_done_t = 0.0

    @property
    def device(self) -> torch.device:
        return self.mean.device

    def full_macs_total(self) -> float:
        return float(sum(l.full_macs for l in self.features if isinstance(l, GPUCachedConv2d)))

    def clear_cache(self):
        for layer in self.features:
            if isinstance(layer, GPUCachedConv2d):
                layer.clear_cache()

    def upload(self, frame_rgb: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(frame_rgb)).to(self.device)  # (H, W, 3) uint8

    def preprocess_gpu(self, f_u8: torch.Tensor) -> torch.Tensor:
        x = f_u8.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        x = ((x - self.mean) / self.std).to(self.dtype)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def preprocess(self, frame_rgb_224: np.ndarray) -> torch.Tensor:
        return self.preprocess_gpu(self.upload(frame_rgb_224))

    def _build_plan(self, init_mask: torch.Tensor, init_offset: Tuple[int, int],
                    max_cache_conv: int) -> Dict[int, _PlanEntry]:
        mask, (dy, dx) = init_mask, init_offset
        entries: Dict[int, _PlanEntry] = {}
        for i, layer in enumerate(self.features):
            if isinstance(layer, GPUCachedConv2d):
                if mask is not None and layer.group < max_cache_conv:
                    mask, (dy, dx) = propagate_mask(mask, dy, dx, layer.kernel_size, layer.stride, layer.padding,
                                                    pad_reusable=self.reuse_border)
                    e = _PlanEntry()
                    e.mask, e.offset = mask, (dy, dx)
                    entries[i] = e
                else:
                    mask = None
            elif isinstance(layer, nn.MaxPool2d):
                if mask is not None:
                    mask, (dy, dx) = propagate_mask(mask, dy, dx, layer.kernel_size, layer.stride, layer.padding,
                                                    pad_reusable=self.reuse_border)
        if not entries:
            return entries

        flag_parts, counts = [], []
        for e in entries.values():
            e.h, e.w = e.mask.shape
            e.t = _pick_tile(e.h, e.w)
            e.nty, e.ntx = math.ceil(e.h / e.t), math.ceil(e.w / e.t)
            e.n_tiles = e.nty * e.ntx
            if e.nty * e.t == e.h and e.ntx * e.t == e.w:
                e.mask_full = e.mask
            else:  # 패딩 영역은 '재사용 가능'으로 취급 (어차피 잘려 나감)
                e.mask_full = torch.ones((e.nty * e.t, e.ntx * e.t), dtype=torch.bool, device=e.mask.device)
                e.mask_full[:e.h, :e.w] = e.mask
            miss = (~e.mask_full).view(e.nty, e.t, e.ntx, e.t).any(dim=3).any(dim=1)
            flag_parts.append(miss.flatten().to(torch.int32))
            counts.append(e.mask.sum().to(torch.int32).view(1))
        packed = torch.cat(flag_parts + counts).cpu().numpy()  # ← 프레임당 유일한 동기화
        self.last_plan_done_t = time.perf_counter()

        off, idx_chunks, ents = 0, [], list(entries.values())
        for e in ents:
            act = np.flatnonzero(packed[off:off + e.n_tiles])
            off += e.n_tiles
            e.n_active = int(act.size)
            idx_chunks += [act // e.ntx, act % e.ntx]
        for e, c in zip(ents, packed[off:]):
            e.n_reuse = int(c)
        all_idx = torch.from_numpy(np.concatenate(idx_chunks).astype(np.int64)).to(self.device)
        p = 0
        for e in ents:
            e.ty = all_idx[p:p + e.n_active]
            e.tx = all_idx[p + e.n_active:p + 2 * e.n_active]
            p += 2 * e.n_active
        return entries

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        init_mask: Optional[torch.Tensor] = None,
        init_offset: Tuple[int, int] = (0, 0),
        max_cache_conv: int = 0,
        store_cache: bool = False,
    ) -> Tuple[int, float]:
        plan = self._build_plan(init_mask, init_offset, max_cache_conv) if init_mask is not None else {}
        macs = 0.0
        for i, layer in enumerate(self.features):
            if isinstance(layer, GPUCachedConv2d):
                e = plan.get(i)
                if e is not None and layer.cached_output is not None:
                    x, executed = layer.forward_cached(x, e)
                else:
                    x, executed = layer.forward_dense(x)
                macs += executed
                if store_cache and layer.group < max_cache_conv:
                    layer.cached_output = x  # 원본과 동일: 이후 in-place ReLU가 적용된 값이 캐시됨
            else:
                x = layer(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x).float()
        probs = F.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
        self.last_macs = macs
        return int(pred.item()), float(conf.item())


# ==============================================================================
# 3. 논문별 단순화 구현체
# ==============================================================================

# --- (A) DeepMon: 8x8 고정 그리드 + 16-bin 컬러 히스토그램 Chi-square 캐싱 [원본, CPU 매처] ---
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
        self.hit_ratios_noreset: List[float] = []
        self.lookup_ms: List[float] = []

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
        t0 = time.perf_counter()
        x = self.backbone.preprocess(frame_rgb)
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
        self.hit_ratios_noreset.append(float(block_hits.mean()))

        bh, bw = frame_rgb.shape[0] // self.grid_n, frame_rgb.shape[1] // self.grid_n
        mask_np = np.repeat(np.repeat(block_hits, bh, axis=0), bw, axis=1)
        init_mask = torch.from_numpy(mask_np).to(x.device)
        self.lookup_ms.append((time.perf_counter() - t0) * 1000.0)

        pred, _ = self.backbone(
            x, init_mask=init_mask, init_offset=(0, 0),
            max_cache_conv=self.max_cache_conv, store_cache=True
        )
        self.prev_hists = curr_hists
        self.frame_since_reset += 1
        return pred


# --- (A') DeepMon-GPU: 히스토그램·Chi-square를 GPU에서 계산 + 타일 희소 conv ---
class DeepMonGPURunner:
    def __init__(self, backbone: GPUCachedBackbone, grid_n: int = 8, bins: int = 16,
                 chi2_thresh: float = 0.005, max_cache_conv: int = 4, expire_frames: int = 10):
        self.backbone = backbone
        self.grid_n = grid_n
        self.bins = bins
        self.chi2_thresh = chi2_thresh
        self.max_cache_conv = max_cache_conv
        self.expire_frames = expire_frames
        self.prev_hists: Optional[torch.Tensor] = None
        self.frame_since_reset = 0
        self._cell_idx: Optional[torch.Tensor] = None
        self.hit_list: List[torch.Tensor] = []
        self.hit_list_noreset: List[torch.Tensor] = []
        self.lookup_ms: List[float] = []
        self.macs: List[float] = []

    def _grid_hists(self, f_u8: torch.Tensor) -> torch.Tensor:
        h, w, _ = f_u8.shape
        g, b = self.grid_n, self.bins
        bh, bw = h // g, w // g
        if self._cell_idx is None or self._cell_idx.shape[:2] != (g * bh, g * bw):
            ry = torch.arange(g * bh, device=f_u8.device) // bh
            rx = torch.arange(g * bw, device=f_u8.device) // bw
            cell = ry[:, None] * g + rx[None, :]
            ch = torch.arange(3, device=f_u8.device)
            self._cell_idx = (cell[:, :, None] * 3 + ch) * b  # (gh, gw, 3)
        q = (f_u8[:g * bh, :g * bw].to(torch.int64) * b) // 256
        hist = torch.bincount((self._cell_idx + q).flatten(), minlength=g * g * 3 * b)
        hist = hist.float().view(g, g, 3 * b)
        return hist / (hist.sum(dim=-1, keepdim=True) + 1e-8)

    def run_frame(self, frame_rgb: np.ndarray) -> int:
        t0 = time.perf_counter()
        bb = self.backbone
        f = bb.upload(frame_rgb)
        x = bb.preprocess_gpu(f)
        curr = self._grid_hists(f)

        if self.prev_hists is None or self.frame_since_reset >= self.expire_frames:
            bb.clear_cache()
            pred, _ = bb(x, init_mask=None, max_cache_conv=self.max_cache_conv, store_cache=True)
            self.prev_hists = curr
            self.frame_since_reset = 1
            self.hit_list.append(torch.zeros((), device=bb.device))
            self.macs.append(bb.last_macs)
            return pred

        diff = curr - self.prev_hists
        chi2 = 0.5 * torch.sum(diff * diff / (curr + self.prev_hists + 1e-8), dim=-1)
        hits = chi2 < self.chi2_thresh
        hr = hits.float().mean()
        self.hit_list.append(hr)
        self.hit_list_noreset.append(hr)

        h, w = f.shape[:2]
        bh, bw = h // self.grid_n, w // self.grid_n
        mask = hits.repeat_interleave(bh, 0).repeat_interleave(bw, 1)
        if mask.shape != (h, w):
            full = torch.zeros((h, w), dtype=torch.bool, device=mask.device)
            full[:mask.shape[0], :mask.shape[1]] = mask
            mask = full

        pred, _ = bb(x, init_mask=mask, init_offset=(0, 0),
                     max_cache_conv=self.max_cache_conv, store_cache=True)
        self.lookup_ms.append((bb.last_plan_done_t - t0) * 1000.0)
        self.macs.append(bb.last_macs)
        self.prev_hists = curr
        self.frame_since_reset += 1
        return pred


# --- (B) DeepCache: Diamond Search(PSNR) + 전역 모션 보상 + 레이어 전파 [원본, CPU 매처] ---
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
        self.hit_ratios_noreset: List[float] = []
        self.lookup_ms: List[float] = []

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

        # SDSP: 같은 중심 주변 5점 중 최고점 선택 (원본은 루프 중간에 중심이 바뀌던 것을 수정)
        next_cy, next_cx = cy, cx
        for dy, dx in self.SDSP:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny <= h - bs and 0 <= nx <= w - bs:
                p = self._psnr(target, prev[ny:ny + bs, nx:nx + bs])
                if p > best_psnr:
                    best_psnr = p
                    next_cy, next_cx = ny, nx
        cy, cx = next_cy, next_cx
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

        # Step 4 & 5: 전역 이동 벡터 적용 후 통과 블록 병합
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
        t0 = time.perf_counter()
        x = self.backbone.preprocess(frame_rgb)
        curr_f = frame_rgb.astype(np.float32)

        if self.prev_frame is None or self.frame_since_reset >= self.expire_frames:
            self.backbone.clear_cache()
            pred, _ = self.backbone(x, init_mask=None, max_cache_conv=self.max_cache_conv, store_cache=True)
            self.prev_frame = curr_f
            self.frame_since_reset = 1
            self.hit_ratios.append(0.0)
            return pred

        mask_np, offset = self._match_blocks(curr_f, self.prev_frame)
        self.hit_ratios.append(float(mask_np.mean()))
        self.hit_ratios_noreset.append(float(mask_np.mean()))
        init_mask = torch.from_numpy(mask_np).to(x.device)
        self.lookup_ms.append((time.perf_counter() - t0) * 1000.0)

        pred, _ = self.backbone(
            x, init_mask=init_mask, init_offset=offset,
            max_cache_conv=self.max_cache_conv, store_cache=True
        )
        self.prev_frame = curr_f
        self.frame_since_reset += 1
        return pred


# --- (B') DeepCache-GPU: 모든 블록의 다이아몬드 탐색을 GPU에서 동시에 + 타일 희소 conv ---
class DeepCacheGPURunner:
    LDSP = DeepCacheRunner.LDSP
    SDSP = DeepCacheRunner.SDSP

    def __init__(self, backbone: GPUCachedBackbone, block_size: int = 10, psnr_thresh: float = 20.0,
                 k_skip: int = 2, max_cache_conv: int = 13, expire_frames: int = 10, max_step: int = 4):
        self.backbone = backbone
        self.bs = block_size
        self.psnr_thresh = psnr_thresh
        self.k_skip = k_skip
        self.max_cache_conv = max_cache_conv
        self.expire_frames = expire_frames
        self.max_step = max_step
        dev = backbone.device
        self.ldsp = torch.tensor(self.LDSP, device=dev, dtype=torch.int64)
        self.sdsp = torch.tensor(self.SDSP, device=dev, dtype=torch.int64)
        self.ar = torch.arange(block_size, device=dev)
        self.prev_frame: Optional[torch.Tensor] = None
        self.frame_since_reset = 0
        self.hit_list: List[torch.Tensor] = []
        self.hit_list_noreset: List[torch.Tensor] = []
        self.lookup_ms: List[float] = []
        self.macs: List[float] = []
        self.offsets: List[Tuple[int, int]] = []

    @staticmethod
    def _psnr_from_mse(mse: torch.Tensor) -> torch.Tensor:
        p = 10.0 * torch.log10((255.0 ** 2) / mse.clamp_min(1e-12))
        return torch.where(mse < 1e-6, torch.full_like(p, 100.0), p)

    def _gather_blocks(self, img: torch.Tensor, py: torch.Tensor, px: torch.Tensor) -> torch.Tensor:
        rows = py[..., None] + self.ar  # (..., bs)
        cols = px[..., None] + self.ar
        return img[:, rows[..., :, None], cols[..., None, :]]  # (3, ..., bs, bs)

    def _psnr_at(self, prev: torch.Tensor, target: torch.Tensor, py: torch.Tensor, px: torch.Tensor) -> torch.Tensor:
        """target (3, N, bs, bs) 와 prev의 (py, px) 위치 블록들 (N, K) 사이 PSNR. 범위 밖은 -inf"""
        h, w = prev.shape[-2:]
        bs = self.bs
        valid = (py >= 0) & (py <= h - bs) & (px >= 0) & (px <= w - bs)
        cand = self._gather_blocks(prev, py.clamp(0, h - bs), px.clamp(0, w - bs))  # (3, N, K, bs, bs)
        mse = ((cand - target[:, :, None]) ** 2).mean(dim=(0, 3, 4))                # (N, K)
        psnr = self._psnr_from_mse(mse)
        return torch.where(valid, psnr, torch.full_like(psnr, float("-inf")))

    def _diamond_search(self, curr: torch.Tensor, prev: torch.Tensor,
                        ys: torch.Tensor, xs: torch.Tensor):
        target = self._gather_blocks(curr, ys, xs)  # (3, N, bs, bs)
        cy, cx = ys.clone(), xs.clone()
        # LDSP: 모든 블록 동시에. 중심(인덱스 0)이 최고면 제자리 → 원본의 '이동 없으면 종료'와 같음
        for _ in range(self.max_step):
            py = cy[:, None] + self.ldsp[:, 0]
            px = cx[:, None] + self.ldsp[:, 1]
            arg = torch.argmax(self._psnr_at(prev, target, py, px), dim=1)
            cy = cy + self.ldsp[arg, 0]
            cx = cx + self.ldsp[arg, 1]
        py = cy[:, None] + self.sdsp[:, 0]
        px = cx[:, None] + self.sdsp[:, 1]
        p = self._psnr_at(prev, target, py, px)
        arg = torch.argmax(p, dim=1)
        best = p.gather(1, arg[:, None])[:, 0]
        cy = cy + self.sdsp[arg, 0]
        cx = cx + self.sdsp[arg, 1]
        return cy - ys, cx - xs, best

    def _match_blocks(self, curr: torch.Tensor, prev: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        _, h, w = curr.shape
        bs = self.bs
        nyb, nxb = h // bs, w // bs
        dev = curr.device

        # Step 2 & 3: k-skip 블록들에 대해 배치 다이아몬드 탐색 → 전역 이동 벡터
        rs = torch.arange(0, nyb, self.k_skip, device=dev) * bs
        cs = torch.arange(0, nxb, self.k_skip, device=dev) * bs
        ys = rs[:, None].expand(-1, cs.numel()).reshape(-1)
        xs = cs[None, :].expand(rs.numel(), -1).reshape(-1)
        dy, dx, psnr = self._diamond_search(curr, prev, ys, xs)
        ok = psnr > self.psnr_thresh
        cnt, sdy, sdx = torch.stack([ok.sum(), (dy * ok).sum(), (dx * ok).sum()]).tolist()  # 동기화 1회
        if cnt == 0:
            return torch.zeros((h, w), dtype=torch.bool, device=dev), (0, 0)
        my, mx = int(round(sdy / cnt)), int(round(sdx / cnt))

        # Step 4 & 5: 전역 이동 벡터로 모든 블록 PSNR을 한 번에 계산
        pad = max(abs(my), abs(mx))
        prev_p = F.pad(prev, (pad, pad, pad, pad)) if pad > 0 else prev
        shifted = prev_p[:, pad + my:pad + my + nyb * bs, pad + mx:pad + mx + nxb * bs]
        cur_c = curr[:, :nyb * bs, :nxb * bs]
        mse = ((cur_c - shifted) ** 2).view(3, nyb, bs, nxb, bs).mean(dim=(0, 2, 4))
        psnr_b = self._psnr_from_mse(mse)
        r = torch.arange(nyb, device=dev) * bs + my
        c = torch.arange(nxb, device=dev) * bs + mx
        valid = ((r >= 0) & (r + bs <= h))[:, None] & ((c >= 0) & (c + bs <= w))[None, :]
        hit = valid & (psnr_b > self.psnr_thresh)
        mask = torch.zeros((h, w), dtype=torch.bool, device=dev)
        mask[:nyb * bs, :nxb * bs] = hit.repeat_interleave(bs, 0).repeat_interleave(bs, 1)
        return mask, (my, mx)

    def run_frame(self, frame_rgb: np.ndarray) -> int:
        t0 = time.perf_counter()
        bb = self.backbone
        f = bb.upload(frame_rgb)
        x = bb.preprocess_gpu(f)
        curr = f.permute(2, 0, 1).float()  # (3, H, W), 0~255

        if self.prev_frame is None or self.frame_since_reset >= self.expire_frames:
            bb.clear_cache()
            pred, _ = bb(x, init_mask=None, max_cache_conv=self.max_cache_conv, store_cache=True)
            self.prev_frame = curr
            self.frame_since_reset = 1
            self.hit_list.append(torch.zeros((), device=bb.device))
            self.macs.append(bb.last_macs)
            return pred

        mask, offset = self._match_blocks(curr, self.prev_frame)
        hr = mask.float().mean()
        self.hit_list.append(hr)
        self.hit_list_noreset.append(hr)
        self.offsets.append(offset)

        pred, _ = bb(x, init_mask=mask, init_offset=offset,
                     max_cache_conv=self.max_cache_conv, store_cache=True)
        self.lookup_ms.append((bb.last_plan_done_t - t0) * 1000.0)
        self.macs.append(bb.last_macs)
        self.prev_frame = curr
        self.frame_since_reset += 1
        return pred


class NoCacheRunner:
    """캐시 없이 전체 추론 (기준선, HF/DC 단독 측정용)"""
    def __init__(self, backbone):
        self.backbone = backbone
        self.macs: List[float] = []

    def run_frame(self, frame_rgb: np.ndarray) -> int:
        pred, _ = self.backbone(self.backbone.preprocess(frame_rgb), store_cache=False)
        if isinstance(self.backbone, GPUCachedBackbone):
            self.macs.append(self.backbone.last_macs)
        return pred


# --- (C) Potluck: Downsamp 특징 + 1-NN + Random Dropout + 적응형 임계값 + Importance 교체 ---
class PotluckRunner:
    def __init__(self, backbone, max_cache_size: int = 300,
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
    def __init__(self, backbone, target_classes: set, threshold: float = 0.5):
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
    def __init__(self, backbone, cache_size: int = 100, k_nn: int = 5, theta_t: float = 0.5):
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
# 4. 비디오 로더 (입력 영상이 없으면 합성 테스트 영상 생성)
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
# 5. 메인 벤치마크 파이프라인
# ==============================================================================
METHOD_ORDER = [
    "No-Cache (unfold)", "No-Cache (cuDNN)",
    "DeepMon (orig)", "DeepMon-GPU CA", "DeepMon-GPU HF", "DeepMon-GPU DC",
    "DeepMon-GPU CA+HF", "DeepMon-GPU CA+HF+DC",
    "DeepCache (orig)", "DeepCache-GPU",
    "Potluck", "InFi-Skip", "InFi-Reuse",
]


class BackbonePool:
    """측정 중인 백본만 GPU에 올려 Peak VRAM이 방법별로 비교되게 한다"""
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


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure(make_runner, test_frames, warm_frames, monitor, backbone, device):
    """워밍업(커널 선택·메모리 풀 준비) 후 새 러너로 측정"""
    if warm_frames:
        r = make_runner()
        for f in warm_frames:
            r.run_frame(f)
        backbone.clear_cache()
        _sync(device)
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
    return float(torch.stack(ts).float().mean().item()) if ts else None


def run_video(args, frames, device, pool: BackbonePool, monitor, has_legacy, has_fp16, has_tucker):
    split_idx = max(30, int(len(frames) * 0.3))
    train_frames, test_frames = frames[:split_idx], frames[split_idx:]
    warm = train_frames[:args.warmup_frames]
    results: Dict[str, dict] = {}
    preds: Dict[str, list] = {}

    # ---- FP32 cuDNN 백본: GT, DeepMon-GPU CA, DeepCache-GPU, Potluck, InFi ----
    gpu32 = pool.activate("gpu32")
    for _ in range(3):
        gpu32(gpu32.preprocess(train_frames[0]), store_cache=False)
    ref_macs = gpu32.full_macs_total()

    train_labels = [gpu32(gpu32.preprocess(f), store_cache=False)[0] for f in train_frames]
    uniq_counts = Counter(train_labels).most_common()
    top_k = max(1, len(uniq_counts) // 2)
    target_classes = {cls for cls, _ in uniq_counts[:top_k]}

    t_s = time.perf_counter()
    infi_skip = InFiSkipRunner(gpu32, target_classes=target_classes, threshold=0.5)
    infi_skip.train_filter(train_frames, train_labels, epochs=15)
    t_r = time.perf_counter()
    infi_reuse = InFiReuseRunner(gpu32, cache_size=100, k_nn=5, theta_t=0.5)
    infi_reuse.train_filter(train_frames, train_labels, epochs=15)
    train_info = (t_r - t_s, time.perf_counter() - t_r)

    def record(name, p, res, hit=None, hit_nr=None, lookup=None, macs=None):
        preds[name] = p
        results[name] = dict(res, hit=hit, hit_noreset=hit_nr, lookup_ms=lookup,
                             mac_pct=(100.0 * macs / ref_macs) if (macs is not None and ref_macs) else None)

    p, res, r = measure(lambda: NoCacheRunner(gpu32), test_frames, warm, monitor, gpu32, device)
    record("No-Cache (cuDNN)", p, res, hit=0.0, macs=_mean(r.macs))
    gt_preds = p

    p, res, r = measure(lambda: DeepMonGPURunner(gpu32, grid_n=8, chi2_thresh=0.005,
                                                 max_cache_conv=args.deepmon_layers),
                        test_frames, warm, monitor, gpu32, device)
    record("DeepMon-GPU CA", p, res, 100 * _gpu_mean(r.hit_list), 100 * (_gpu_mean(r.hit_list_noreset) or 0),
           _mean(r.lookup_ms), _mean(r.macs))

    p, res, r = measure(lambda: DeepCacheGPURunner(gpu32, block_size=10, psnr_thresh=20.0, k_skip=2,
                                                   max_cache_conv=args.deepcache_layers),
                        test_frames, warm, monitor, gpu32, device)
    record("DeepCache-GPU", p, res, 100 * _gpu_mean(r.hit_list), 100 * (_gpu_mean(r.hit_list_noreset) or 0),
           _mean(r.lookup_ms), _mean(r.macs))

    p, res, r = measure(lambda: PotluckRunner(gpu32, max_cache_size=300, warmup_z=30),
                        test_frames, [], monitor, gpu32, device)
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

    # ---- 원본 unfold 백본 (비교 기준) ----
    if has_legacy:
        legacy = pool.activate("legacy")
        for _ in range(3):
            legacy(legacy.preprocess(train_frames[0]), store_cache=False)
        p, res, _ = measure(lambda: NoCacheRunner(legacy), test_frames, warm, monitor, legacy, device)
        record("No-Cache (unfold)", p, res, hit=0.0)
        p, res, r = measure(lambda: DeepMonRunner(legacy, grid_n=8, chi2_thresh=0.005,
                                                  max_cache_conv=args.deepmon_layers),
                            test_frames, warm, monitor, legacy, device)
        record("DeepMon (orig)", p, res, 100 * np.mean(r.hit_ratios), 100 * (_mean(r.hit_ratios_noreset) or 0),
               _mean(r.lookup_ms))
        p, res, r = measure(lambda: DeepCacheRunner(legacy, block_size=10, psnr_thresh=20.0, k_skip=2,
                                                    max_cache_conv=args.deepcache_layers),
                            test_frames, warm, monitor, legacy, device)
        record("DeepCache (orig)", p, res, 100 * np.mean(r.hit_ratios), 100 * (_mean(r.hit_ratios_noreset) or 0),
               _mean(r.lookup_ms))

    # ---- DeepMon HF (FP16) ----
    if has_fp16:
        gpu16 = pool.activate("gpu16")
        for _ in range(3):
            gpu16(gpu16.preprocess(train_frames[0]), store_cache=False)
        p, res, r = measure(lambda: NoCacheRunner(gpu16), test_frames, warm, monitor, gpu16, device)
        record("DeepMon-GPU HF", p, res, hit=0.0, macs=_mean(r.macs))
        p, res, r = measure(lambda: DeepMonGPURunner(gpu16, grid_n=8, chi2_thresh=0.005,
                                                     max_cache_conv=args.deepmon_layers),
                            test_frames, warm, monitor, gpu16, device)
        record("DeepMon-GPU CA+HF", p, res, 100 * _gpu_mean(r.hit_list),
               100 * (_gpu_mean(r.hit_list_noreset) or 0), _mean(r.lookup_ms), _mean(r.macs))

    # ---- DeepMon DC (Tucker-2) ----
    if has_tucker:
        dc32 = pool.activate("dc32")
        for _ in range(3):
            dc32(dc32.preprocess(train_frames[0]), store_cache=False)
        p, res, r = measure(lambda: NoCacheRunner(dc32), test_frames, warm, monitor, dc32, device)
        record("DeepMon-GPU DC", p, res, hit=0.0, macs=_mean(r.macs))
        if has_fp16:
            dc16 = pool.activate("dc16")
            for _ in range(3):
                dc16(dc16.preprocess(train_frames[0]), store_cache=False)
            p, res, r = measure(lambda: DeepMonGPURunner(dc16, grid_n=8, chi2_thresh=0.005,
                                                         max_cache_conv=args.deepmon_layers),
                                test_frames, warm, monitor, dc16, device)
            record("DeepMon-GPU CA+HF+DC", p, res, 100 * _gpu_mean(r.hit_list),
                   100 * (_gpu_mean(r.hit_list_noreset) or 0), _mean(r.lookup_ms), _mean(r.macs))

    # ---- 정확도 (No-Cache cuDNN FP32 대비 top-1 일치율) ----
    def acc(ps):
        return 100.0 * sum(a == g for a, g in zip(ps, gt_preds)) / len(gt_preds)

    def acc_skip(ps):
        return 100.0 * sum(a == (g if g in target_classes else None) for a, g in zip(ps, gt_preds)) / len(gt_preds)

    for name, ps in preds.items():
        results[name]["acc"] = acc_skip(ps) if name == "InFi-Skip" else acc(ps)
    return results, train_info, len(train_frames), len(test_frames)


def _fmt(v, spec, width):
    return f"{'-':>{width}}" if v is None else f"{v:>{width}{spec}}"


def print_table(results: Dict[str, dict], title: str):
    print(f"\n### {title}")
    hdr = (f"{'Method':<21} | {'Lat(ms)':>8} | {'VRAM(MB)':>8} | {'dRSS(MB)':>8} | {'E(mJ/f)':>8} | "
           f"{'Hit(%)':>6} | {'Hit*(%)':>7} | {'Lookup':>7} | {'MAC(%)':>6} | {'Acc(%)':>6}")
    print(hdr)
    print("-" * len(hdr))
    for name in METHOD_ORDER:
        r = results.get(name)
        if r is None:
            continue
        print(f"{name:<21} | {_fmt(r['avg_latency_ms'], '.2f', 8)} | {_fmt(r['peak_vram_mb'], '.0f', 8)} | "
              f"{_fmt(r['delta_rss_mb'], '.0f', 8)} | {_fmt(r['energy_per_frame_mj'], '.1f', 8)} | "
              f"{_fmt(r['hit'], '.1f', 6)} | {_fmt(r['hit_noreset'], '.1f', 7)} | "
              f"{_fmt(r['lookup_ms'], '.2f', 7)} | {_fmt(r['mac_pct'], '.1f', 6)} | {_fmt(r['acc'], '.1f', 6)}")


METRIC_FIELDS = ["avg_latency_ms", "peak_vram_mb", "delta_rss_mb", "energy_per_frame_mj",
                 "hit", "hit_noreset", "lookup_ms", "mac_pct", "acc"]
CSV_FIELDS = ["video", "view", "method"] + METRIC_FIELDS + ["nvml_active"]


def aggregate(results_list: List[Dict[str, dict]]) -> Dict[str, dict]:
    agg: Dict[str, dict] = {}
    for name in METHOD_ORDER:
        rows = [r[name] for r in results_list if name in r]
        if rows:
            agg[name] = {k: _mean([row.get(k) for row in rows]) for k in METRIC_FIELDS}
    return agg


def main():
    parser = argparse.ArgumentParser(description="DeepMon / DeepCache GPU 최적화 벤치마크")
    parser.add_argument("--video", type=str, default=None,
                        help="영상 파일 또는 영상들이 든 폴더 (하위 폴더 포함). 없으면 합성 영상")
    parser.add_argument("--model", type=str, default="vgg16", choices=["vgg16", "alexnet"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--weights", type=str, default=None,
                        help="로컬 가중치(.pth state_dict) 경로. 생략 시 torchvision 기본 가중치 자동 다운로드")
    parser.add_argument("--max-frames", type=int, default=200, help="영상당 사용할 최대 프레임 수")
    parser.add_argument("--max-videos", type=int, default=0,
                        help="폴더 입력 시 최대 영상 수 (0=전부). --pairs-only면 쌍이 깨지지 않게 짝수로 맞춤")
    parser.add_argument("--view", type=str, default="all", choices=["all", "ego", "third"],
                        help="Charades-Ego: all=둘 다, ego=1인칭(id가 EGO로 끝남)만, third=3인칭만")
    parser.add_argument("--split-csv", type=str, default=None,
                        help="Charades-Ego 주석 CSV (예: CharadesEgo_v1_test.csv). 이 CSV의 id 영상만 사용")
    parser.add_argument("--pairs-only", action="store_true", help="3인칭·1인칭 영상이 모두 있는 쌍만 사용")
    parser.add_argument("--start-sec", type=float, default=0.0, help="영상 앞부분을 이 초만큼 건너뛰고 읽기")
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="N프레임마다 1장씩 사용 (예: 30fps 영상에 2 → 15fps 효과, 프레임 간 움직임이 커짐)")
    parser.add_argument("--deepmon-layers", type=int, default=4, help="DeepMon이 캐시할 앞쪽 conv 수")
    parser.add_argument("--deepcache-layers", type=int, default=13, help="DeepCache가 캐시할 앞쪽 conv 수")
    parser.add_argument("--tucker-energy", type=float, default=None,
                        help="Tucker-2 분해 특이값 에너지 비율 (예: 0.9). 생략 시 DC 측정 안 함")
    parser.add_argument("--dense-threshold", type=float, default=0.6,
                        help="미스 타일 비율이 이 값 이상이면 전체 conv 후 합성")
    parser.add_argument("--reuse-border", action="store_true",
                        help="[논문 외 추가] 오프셋 0일 때 zero-padding 경계를 재사용 가능으로 취급 (경계 타일 재계산 제거)")
    parser.add_argument("--channels-last", action="store_true", help="NHWC 메모리 레이아웃 사용")
    parser.add_argument("--tf32", action="store_true", help="FP32 conv/matmul에 TF32 허용 (기본: 끔)")
    parser.add_argument("--no-fp16", action="store_true", help="HF(FP16) 측정 생략")
    parser.add_argument("--skip-legacy", action="store_true", help="원본(unfold/CPU 매처) 측정 생략")
    parser.add_argument("--warmup-frames", type=int, default=5, help="방법별 측정 전 워밍업 프레임 수")
    parser.add_argument("--csv", type=str, default=None, help="영상별 결과를 저장할 CSV 경로")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.benchmark = False  # 타일 배치 크기가 매번 달라 벤치마크 모드는 역효과

    has_fp16 = (not args.no_fp16) and device.type == "cuda"
    has_tucker = args.tucker_energy is not None
    has_legacy = not args.skip_legacy
    videos = list_videos(args.video, args.max_videos, args.view, args.split_csv, args.pairs_only)

    print(f"=== 벤치마크 환경: Device={device}, Model={args.model}, NVML={HAS_NVML and device.type == 'cuda'}, "
          f"FP16={has_fp16}, Tucker={args.tucker_energy}, channels_last={args.channels_last}, TF32={args.tf32}, "
          f"reuse_border={args.reuse_border} ===")
    print(f"영상 {len(videos)}개: " + ", ".join(os.path.basename(v) if v else "(합성)" for v in videos[:5])
          + (" ..." if len(videos) > 5 else ""))

    base = load_base_model(args.model, args.weights).eval()
    pool = BackbonePool(device)
    pool.add("gpu32", GPUCachedBackbone(base, device, channels_last=args.channels_last,
                                        dense_threshold=args.dense_threshold, reuse_border=args.reuse_border, name="gpu32"))
    if has_legacy:
        pool.add("legacy", CachedCNNBackbone(args.model, device, base=base))
    if has_fp16:
        pool.add("gpu16", GPUCachedBackbone(base, device, fp16=True, channels_last=args.channels_last,
                                            dense_threshold=args.dense_threshold, reuse_border=args.reuse_border, name="gpu16"))
    if has_tucker:
        dc32 = GPUCachedBackbone(base, device, tucker_energy=args.tucker_energy, channels_last=args.channels_last,
                                 dense_threshold=args.dense_threshold, reuse_border=args.reuse_border, name="dc32")
        print(f"[Tucker-2] 분해된 conv (원본 conv 번호, R_in, R_out): {dc32.tucker_ranks}")
        pool.add("dc32", dc32)
        if has_fp16:
            pool.add("dc16", GPUCachedBackbone(base, device, fp16=True, tucker_energy=args.tucker_energy,
                                               channels_last=args.channels_last,
                                               dense_threshold=args.dense_threshold, reuse_border=args.reuse_border, name="dc16"))
    del base
    monitor = ResourceMonitor(device)

    all_results: List[Tuple[str, str, Dict[str, dict]]] = []
    for vi, vpath in enumerate(videos):
        vname = os.path.basename(vpath) if vpath else "synthetic"
        if vpath:
            frames, fps = load_video_frames(vpath, args.max_frames, start_sec=args.start_sec,
                                            stride=args.frame_stride)
        else:
            frames, fps = load_or_create_frames(None, args.max_frames), 0.0
        if len(frames) < 45:
            print(f"[건너뜀] {vname}: 프레임 {len(frames)}개 (최소 45개 필요. --start-sec/--frame-stride를 줄여 보세요)")
            continue
        results, (t_skip, t_reuse), n_tr, n_te = run_video(args, frames, device, pool, monitor,
                                                            has_legacy, has_fp16, has_tucker)
        view = view_of(vname)
        fps_txt = f"{fps:.1f}fps" + (f"/{args.frame_stride} → {fps / args.frame_stride:.1f}fps" if args.frame_stride > 1 else "")
        print(f"\n[{vi + 1}/{len(videos)}] {vname} ({'1인칭' if view == 'ego' else '3인칭'}, {fps_txt}): "
              f"프레임 {len(frames)} (InFi 학습 {n_tr}, 측정 {n_te}) | "
              f"InFi 학습 시간 Skip {t_skip:.2f}s, Reuse {t_reuse:.2f}s")
        print_table(results, vname)
        all_results.append((vname, view, results))

    if not all_results:
        return

    if len(all_results) > 1:
        print_table(aggregate([r for _, _, r in all_results]), f"평균: 전체 ({len(all_results)}개 영상)")
    views_present = {v for _, v, _ in all_results}
    if views_present == {"ego", "third"}:
        for view, label in (("third", "3인칭"), ("ego", "1인칭 (EGO)")):
            sub = [r for _, v, r in all_results if v == view]
            print_table(aggregate(sub), f"평균: {label} ({len(sub)}개 영상)")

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

    nvml = all_results[0][2]["No-Cache (cuDNN)"]["nvml_active"]
    print("\n* Lat: 프레임당 평균 지연시간 (매칭 포함, 순차 실행)")
    print("* VRAM: 측정 중 GPU 최대 할당량 (해당 방법의 백본만 GPU에 올린 상태)")
    print("* Hit: 캐시 리셋 프레임(0%) 포함 평균 / Hit*: 리셋 프레임 제외 (논문의 매칭률과 비교용)")
    print("* Lookup: 프레임 시작 ~ 재사용 계획 완료까지(ms). MAC: FP32 원본 모델 대비 실제 실행한 conv 연산량")
    print("* Acc: No-Cache (cuDNN, FP32) 대비 top-1 일치율 (InFi-Skip은 관심 클래스 필터 기준)")
    print(f"* 에너지: {'GPU NVML 실측' if nvml else 'CPU 간이 추정'} (Idle 전력 차감, CPU에서 도는 매처 전력은 미포함)")


if __name__ == "__main__":
    main()
