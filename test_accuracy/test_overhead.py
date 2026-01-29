"""
Overhead 测试脚本 - 测试不同量化方法的计算开销和传输延迟

测试内容:
1. INT4 AffDelta Mix-group topk 的离群值搜索开销（Outlier Detect Time）
2. INT4 AffDelta Mix-global topk 的离群值搜索开销
3. 仿射变换的计算时间开销
4. 在不同带宽下的传输延迟（1.0G, 5.0G, 10.0G）

使用方法:
    # 测试所有模型
    python test_overhead.py
    
    # 测试特定模型
    python test_overhead.py --model glm
    python test_overhead.py --model qwen_moe
    python test_overhead.py --model phi
    
    # 自定义请求数
    python test_overhead.py --num_requests 100
"""
import json
import time
import torch
import argparse
from datetime import datetime
from tqdm import tqdm

try:
    from tabulate import tabulate
except ImportError:
    print("Installing tabulate...")
    import subprocess
    subprocess.check_call(["pip", "install", "tabulate"])
    from tabulate import tabulate

from module.engine import BaseEngineMulti
from module.loader import WikitextLoader
from module.edit_tools import EditTools


# ============== 配置区域 ==============
CONFIG = {
    "glm": {
        "model_path": "/root/share/models/glm-4-9b-chat-1m",
        "target_layers": [4, 34],
        "wiki_path": "/root/share/datasets/wikitext-2-raw-v1/test-00000-of-00001.parquet",
    },
    "qwen_moe": {
        "model_path": "/root/share/models/Qwen3-30B-A3B",
        "target_layers": [4, 42],
        "wiki_path": "/root/share/datasets/wikitext-2-raw-v1/test-00000-of-00001.parquet",
    },
    "phi": {
        "model_path": "/root/share/models/Phi-3.5-MoE-instruct",
        "target_layers": [4, 26],
        "wiki_path": "/root/share/datasets/wikitext-2-raw-v1/test-00000-of-00001.parquet",
    }
}

# 测试参数
SEQ_LEN = 1024
NUM_REQUESTS = 300  # 测试的请求/样本数量
NUM_SAMPLES = 300   # 实际采样的数据条数
GROUP_SIZE = 128
OUTLIER_K = 2  # group topk 的 k 值
GLOBAL_RATIO = 2 / 128  # global topk 的 ratio，与 k=2 对齐

# 带宽配置 (Gbps)
BANDWIDTH_LIST = [1.0, 5.0, 10.0]
# =====================================


def parse_size_to_bytes(size_str):
    """将大小字符串解析为字节数"""
    if isinstance(size_str, (int, float)):
        return size_str
    if size_str is None or size_str == 'N/A':
        return 0
    size_str = str(size_str).strip()
    if 'MB' in size_str:
        return float(size_str.replace(' MB', '').replace('MB', '')) * 1024 * 1024
    elif 'KB' in size_str:
        return float(size_str.replace(' KB', '').replace('KB', '')) * 1024
    elif 'B' in size_str:
        return float(size_str.replace(' B', '').replace('B', ''))
    return 0


def calculate_transfer_latency(size_bytes, bandwidth_gbps):
    """
    计算传输时延
    Args:
        size_bytes: 传输数据大小（字节）
        bandwidth_gbps: 带宽（Gbps）
    Returns:
        float: 传输时延（秒）
    """
    if size_bytes <= 0 or bandwidth_gbps <= 0:
        return 0.0
    # 将 Gbps 转换为 Bytes/s: 1 Gbps = 1e9 / 8 Bytes/s
    bandwidth_bytes_per_sec = bandwidth_gbps * 1e9 / 8
    return size_bytes / bandwidth_bytes_per_sec


def bytes_to_readable(size_bytes):
    """将字节数转换为可读字符串"""
    if size_bytes < 1024:
        return f"{size_bytes:.2f} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.2f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.2f} MB"


class OverheadTester:
    """Overhead 测试器"""
    
    def __init__(self, engine, loader, model_name="model", seq_len=1024, num_requests=300):
        self.engine = engine
        self.loader = loader
        self.model_name = model_name
        self.seq_len = seq_len
        self.num_requests = num_requests
        self.results = {}
        
        # 创建独立的 EditTools 用于测试
        self.edit_tools = EditTools(
            outlier_method="group_topk",
            group_size=GROUP_SIZE,
            k=OUTLIER_K,
            ratio=GLOBAL_RATIO
        )
        
    def _get_test_tensors(self, target_layers, num_samples=300):
        """
        获取测试用的张量样本
        Args:
            target_layers: 目标层配置
            num_samples: 要采样的数据条数（默认300）
        Returns:
            list: 包含 (hid1, hid2) 元组的列表
        """
        print(f"  获取 {num_samples} 个测试样本...")
        tensors = []
        
        edit_config = {
            target_layers[0]: "Base",
            target_layers[1]: "Base"
        }
        self.engine.register_layer_hooks(edit_config)
        
        data_iter = self.loader.get_batches()
        for i in range(num_samples):
            try:
                input_ids = next(data_iter)
                _ = self.engine.generate(input_ids, 1)
                tensors.append((
                    self.engine.hid1.clone(),
                    self.engine.hid2.clone()
                ))
                if (i + 1) % 50 == 0:
                    print(f"    已采样 {i + 1}/{num_samples} 条数据")
            except StopIteration:
                print(f"  警告: 数据集只有 {len(tensors)} 条，少于请求的 {num_samples} 条")
                break
        
        self.engine.remove_hooks()
        return tensors
    
    def test_group_topk_overhead(self, test_tensors):
        """
        测试 Group Top-K 离群值检测的开销
        对每条数据测试1次，串行测试所有数据
        """
        print(f"\n>>> 测试 Group Top-K 离群值检测开销 ({len(test_tensors)} 条数据串行)...")
        
        self.edit_tools.outlier_method = "group_topk"
        self.edit_tools.k = OUTLIER_K
        
        stage1_times = []
        stage2_times = []
        
        for idx, (hid1, hid2) in enumerate(test_tensors):
            # Stage 1: 第一跳
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = self.edit_tools.extract_outliers_group_topk(
                hid1, GROUP_SIZE, OUTLIER_K
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage1_times.append(time.perf_counter() - start)
            
            # Stage 2: 第二跳 (delta 张量)
            delta = hid2 - hid1  # 模拟 delta
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = self.edit_tools.extract_outliers_group_topk(
                delta, GROUP_SIZE, OUTLIER_K
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage2_times.append(time.perf_counter() - start)
            
            if (idx + 1) % 100 == 0:
                print(f"    Group TopK: 已测试 {idx + 1}/{len(test_tensors)} 条")
        
        # 计算统计量
        avg_stage1 = sum(stage1_times) / len(stage1_times) * 1000  # ms
        avg_stage2 = sum(stage2_times) / len(stage2_times) * 1000  # ms
        total_stage1 = sum(stage1_times)  # 总时间 (s)
        total_stage2 = sum(stage2_times)  # 总时间 (s)
        
        return {
            "method": "Group Top-K",
            "k_value": OUTLIER_K,
            "num_samples": len(test_tensors),
            "stage1_outlier_detect_ms": avg_stage1,
            "stage2_outlier_detect_ms": avg_stage2,
            "total_outlier_detect_ms": avg_stage1 + avg_stage2,
            "total_stage1_time_s": total_stage1,
            "total_stage2_time_s": total_stage2,
            "total_all_requests_s": total_stage1 + total_stage2,
        }
    
    def test_global_topk_overhead(self, test_tensors):
        """
        测试 Global Top-K 离群值检测的开销
        对每条数据测试1次，串行测试所有数据
        """
        print(f"\n>>> 测试 Global Top-K 离群值检测开销 ({len(test_tensors)} 条数据串行)...")
        
        self.edit_tools.outlier_method = "global_topk"
        self.edit_tools.ratio = GLOBAL_RATIO
        
        stage1_times = []
        stage2_times = []
        
        for idx, (hid1, hid2) in enumerate(test_tensors):
            # Stage 1: 第一跳
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = self.edit_tools.extract_outliers_global_topk(
                hid1, GLOBAL_RATIO
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage1_times.append(time.perf_counter() - start)
            
            # Stage 2: 第二跳 (delta 张量)
            delta = hid2 - hid1
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = self.edit_tools.extract_outliers_global_topk(
                delta, GLOBAL_RATIO
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage2_times.append(time.perf_counter() - start)
            
            if (idx + 1) % 100 == 0:
                print(f"    Global TopK: 已测试 {idx + 1}/{len(test_tensors)} 条")
        
        # 计算统计量
        avg_stage1 = sum(stage1_times) / len(stage1_times) * 1000  # ms
        avg_stage2 = sum(stage2_times) / len(stage2_times) * 1000  # ms
        total_stage1 = sum(stage1_times)  # 总时间 (s)
        total_stage2 = sum(stage2_times)  # 总时间 (s)
        
        return {
            "method": "Global Top-K",
            "ratio": GLOBAL_RATIO,
            "num_samples": len(test_tensors),
            "stage1_outlier_detect_ms": avg_stage1,
            "stage2_outlier_detect_ms": avg_stage2,
            "total_outlier_detect_ms": avg_stage1 + avg_stage2,
            "total_stage1_time_s": total_stage1,
            "total_stage2_time_s": total_stage2,
            "total_all_requests_s": total_stage1 + total_stage2,
        }
    
    def test_affine_transform_overhead(self, test_tensors):
        """
        测试仿射变换的计算开销
        对每条数据测试1次，串行测试所有数据
        """
        print(f"\n>>> 测试仿射变换计算开销 ({len(test_tensors)} 条数据串行)...")
        
        fit_times = []
        apply_times = []
        
        for idx, (hid1, hid2) in enumerate(test_tensors):
            # 模拟量化后的 hid1_quant (使用 INT8 混合精度)
            hid1_quant_tensor, _ = self.edit_tools.simulate_quant_int8(
                hid1, mixed_precision=True, use_group=True
            )
            
            # 测试 _fit_channel_affine 时间
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            slope, intercept, _ = self.edit_tools._fit_channel_affine(hid1_quant_tensor, hid2)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            fit_times.append(time.perf_counter() - start)
            
            # 测试 _apply_channel_affine 时间
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = self.edit_tools._apply_channel_affine(hid1, slope, intercept)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            apply_times.append(time.perf_counter() - start)
            
            if (idx + 1) % 100 == 0:
                print(f"    Affine: 已测试 {idx + 1}/{len(test_tensors)} 条")
        
        # 计算统计量
        avg_fit = sum(fit_times) / len(fit_times) * 1000  # ms
        avg_apply = sum(apply_times) / len(apply_times) * 1000  # ms
        total_fit = sum(fit_times)  # 总时间 (s)
        total_apply = sum(apply_times)  # 总时间 (s)
        
        return {
            "method": "Affine Transform",
            "num_samples": len(test_tensors),
            "fit_channel_affine_ms": avg_fit,
            "apply_channel_affine_ms": avg_apply,
            "total_affine_ms": avg_fit + avg_apply,
            "total_fit_time_s": total_fit,
            "total_apply_time_s": total_apply,
            "total_all_requests_s": total_fit + total_apply,
        }
    
    def test_quantization_overhead(self, test_tensors):
        """
        测试 INT4 量化/反量化的计算开销
        对每条数据测试1次，串行测试所有数据
        """
        print(f"\n>>> 测试 INT4 量化/反量化计算开销 ({len(test_tensors)} 条数据串行)...")
        
        quant_times = []
        dequant_times = []
        
        for idx, (hid1, hid2) in enumerate(test_tensors):
            delta = hid2 - hid1
            
            # 测试量化时间
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            quantized_data, _ = self.edit_tools.quantize_fp16_int4(
                delta, mixed_precision=True, use_grouping=True
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            quant_times.append(time.perf_counter() - start)
            
            # 测试反量化时间
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = self.edit_tools.dequantize_int4_fp16(quantized_data)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            dequant_times.append(time.perf_counter() - start)
            
            if (idx + 1) % 100 == 0:
                print(f"    Quant: 已测试 {idx + 1}/{len(test_tensors)} 条")
        
        # 计算统计量
        avg_quant = sum(quant_times) / len(quant_times) * 1000  # ms
        avg_dequant = sum(dequant_times) / len(dequant_times) * 1000  # ms
        total_quant = sum(quant_times)  # 总时间 (s)
        total_dequant = sum(dequant_times)  # 总时间 (s)
        
        return {
            "method": "INT4 Quantization",
            "num_samples": len(test_tensors),
            "quantize_ms": avg_quant,
            "dequantize_ms": avg_dequant,
            "total_quant_ms": avg_quant + avg_dequant,
            "total_quant_time_s": total_quant,
            "total_dequant_time_s": total_dequant,
            "total_all_requests_s": total_quant + total_dequant,
        }
    
    def test_transfer_size_and_latency(self, test_tensors):
        """
        测试传输大小和不同带宽下的延迟
        """
        print("\n>>> 测试传输大小和延迟...")
        
        results = {}
        
        if not test_tensors:
            return results
            
        hid1, hid2 = test_tensors[0]
        delta = hid2 - hid1
        
        # INT8(第一跳) + INT4 AffDelta Mix Group - group topk
        self.edit_tools.outlier_method = "group_topk"
        self.edit_tools.k = OUTLIER_K
        
        # Stage 1: INT8 混合精度 (第一跳)
        _, stage1_size_str = self.edit_tools.simulate_quant_int8(
            hid1, mixed_precision=True, use_group=True
        )
        stage1_bytes = parse_size_to_bytes(stage1_size_str)
        
        # Stage 2: INT4 AffDelta Mix Group (第二跳)
        # 先获取 hid1 的 INT8 量化结果用于仿射变换
        hid1_quant_tensor, _ = self.edit_tools.simulate_quant_int8(
            hid1, mixed_precision=True, use_group=True
        )
        _, aff_size, slope, intercept = self.edit_tools.affine_transform(hid1_quant_tensor, hid2)
        
        hid1_trans = self.edit_tools._apply_channel_affine(hid1, slope, intercept)
        delta_aff = hid2 - hid1_trans
        _, stage2_size_str = self.edit_tools.quantize_fp16_int4(
            delta_aff, mixed_precision=True, use_grouping=True, add_bytes=aff_size
        )
        stage2_bytes = parse_size_to_bytes(stage2_size_str)
        
        total_bytes = stage1_bytes + stage2_bytes
        
        results["group_topk"] = {
            "method": "INT8(第一跳) + INT4 AffDelta Mix (Group TopK)",
            "stage1_size": bytes_to_readable(stage1_bytes),
            "stage2_size": bytes_to_readable(stage2_bytes),
            "total_size": bytes_to_readable(total_bytes),
            "stage1_bytes": stage1_bytes,
            "stage2_bytes": stage2_bytes,
            "total_bytes": total_bytes,
        }
        
        for bw in BANDWIDTH_LIST:
            bw_key = f"{bw}G"
            lat1 = calculate_transfer_latency(stage1_bytes, bw)
            lat2 = calculate_transfer_latency(stage2_bytes, bw)
            total_lat = lat1 + lat2
            
            results["group_topk"][f"stage1_lat@{bw_key}"] = f"{lat1:.6f} s"
            results["group_topk"][f"stage2_lat@{bw_key}"] = f"{lat2:.6f} s"
            results["group_topk"][f"total_lat@{bw_key}"] = f"{total_lat:.6f} s"
            results["group_topk"][f"total_{self.num_requests}_lat@{bw_key}"] = f"{total_lat * self.num_requests:.4f} s"
        
        # INT8(第一跳) + INT4 AffDelta Mix - global topk
        self.edit_tools.outlier_method = "global_topk"
        self.edit_tools.ratio = GLOBAL_RATIO
        
        _, stage1_size_str_global = self.edit_tools.simulate_quant_int8(
            hid1, mixed_precision=True, use_group=True
        )
        stage1_bytes_global = parse_size_to_bytes(stage1_size_str_global)
        
        _, stage2_size_str_global = self.edit_tools.quantize_fp16_int4(
            delta_aff, mixed_precision=True, use_grouping=True, add_bytes=aff_size
        )
        stage2_bytes_global = parse_size_to_bytes(stage2_size_str_global)
        
        total_bytes_global = stage1_bytes_global + stage2_bytes_global
        
        results["global_topk"] = {
            "method": "INT8(第一跳) + INT4 AffDelta Mix (Global TopK)",
            "stage1_size": bytes_to_readable(stage1_bytes_global),
            "stage2_size": bytes_to_readable(stage2_bytes_global),
            "total_size": bytes_to_readable(total_bytes_global),
            "stage1_bytes": stage1_bytes_global,
            "stage2_bytes": stage2_bytes_global,
            "total_bytes": total_bytes_global,
        }
        
        for bw in BANDWIDTH_LIST:
            bw_key = f"{bw}G"
            lat1 = calculate_transfer_latency(stage1_bytes_global, bw)
            lat2 = calculate_transfer_latency(stage2_bytes_global, bw)
            total_lat = lat1 + lat2
            
            results["global_topk"][f"stage1_lat@{bw_key}"] = f"{lat1:.6f} s"
            results["global_topk"][f"stage2_lat@{bw_key}"] = f"{lat2:.6f} s"
            results["global_topk"][f"total_lat@{bw_key}"] = f"{total_lat:.6f} s"
            results["global_topk"][f"total_{self.num_requests}_lat@{bw_key}"] = f"{total_lat * self.num_requests:.4f} s"
        
        return results
    
    def run_full_test(self, target_layers):
        """
        运行完整的 overhead 测试
        """
        print(f"\n{'='*60}")
        print(f"开始测试模型: {self.model_name}")
        print(f"seq_len={self.seq_len}, num_samples={NUM_SAMPLES}")
        print(f"{'='*60}")
        
        # 获取测试张量
        test_tensors = self._get_test_tensors(target_layers, num_samples=NUM_SAMPLES)
        
        if not test_tensors:
            print("错误: 无法获取测试张量")
            return None
        
        print(f"  获取了 {len(test_tensors)} 个测试样本")
        print(f"  张量形状: hid1={test_tensors[0][0].shape}, hid2={test_tensors[0][1].shape}")
        
        # 运行各项测试
        results = {
            "model": self.model_name,
            "seq_len": self.seq_len,
            "num_samples": len(test_tensors),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        
        # 1. Group TopK 开销测试
        results["group_topk_overhead"] = self.test_group_topk_overhead(test_tensors)
        
        # 2. Global TopK 开销测试
        results["global_topk_overhead"] = self.test_global_topk_overhead(test_tensors)
        
        # 3. 仿射变换开销测试
        results["affine_transform_overhead"] = self.test_affine_transform_overhead(test_tensors)
        
        # 4. 量化开销测试
        results["quantization_overhead"] = self.test_quantization_overhead(test_tensors)
        
        # 5. 传输大小和延迟测试
        results["transfer_latency"] = self.test_transfer_size_and_latency(test_tensors)
        
        return results
    
    def print_results(self, results):
        """
        打印测试结果
        """
        if not results:
            return
        
        num_samples = results['num_samples']
        
        print(f"\n{'='*80}")
        print(f"模型: {results['model']} | seq_len={results['seq_len']} | 测试样本数={num_samples}")
        print(f"{'='*80}")
        
        # 表1: 离群值检测开销对比
        print("\n【表1】离群值检测开销对比 (Outlier Detect Time)")
        outlier_table = [
            ["方法", "测试数", "Stage1 平均(ms)", "Stage2 平均(ms)", "单次Total (ms)", f"全部{num_samples}条 Total (s)"],
            [
                "Group Top-K (k=2)",
                f"{results['group_topk_overhead']['num_samples']}",
                f"{results['group_topk_overhead']['stage1_outlier_detect_ms']:.4f}",
                f"{results['group_topk_overhead']['stage2_outlier_detect_ms']:.4f}",
                f"{results['group_topk_overhead']['total_outlier_detect_ms']:.4f}",
                f"{results['group_topk_overhead']['total_all_requests_s']:.4f}",
            ],
            [
                f"Global Top-K (ratio={GLOBAL_RATIO:.4f})",
                f"{results['global_topk_overhead']['num_samples']}",
                f"{results['global_topk_overhead']['stage1_outlier_detect_ms']:.4f}",
                f"{results['global_topk_overhead']['stage2_outlier_detect_ms']:.4f}",
                f"{results['global_topk_overhead']['total_outlier_detect_ms']:.4f}",
                f"{results['global_topk_overhead']['total_all_requests_s']:.4f}",
            ],
        ]
        print(tabulate(outlier_table, headers="firstrow", tablefmt="grid"))
        
        # 表2: 仿射变换开销
        print("\n【表2】仿射变换计算开销")
        affine_table = [
            ["操作", "平均耗时 (ms)", f"全部{num_samples}条 Total (s)"],
            [
                "fit_channel_affine",
                f"{results['affine_transform_overhead']['fit_channel_affine_ms']:.4f}",
                f"{results['affine_transform_overhead']['total_fit_time_s']:.4f}",
            ],
            [
                "apply_channel_affine",
                f"{results['affine_transform_overhead']['apply_channel_affine_ms']:.4f}",
                f"{results['affine_transform_overhead']['total_apply_time_s']:.4f}",
            ],
            [
                "Total",
                f"{results['affine_transform_overhead']['total_affine_ms']:.4f}",
                f"{results['affine_transform_overhead']['total_all_requests_s']:.4f}",
            ],
        ]
        print(tabulate(affine_table, headers="firstrow", tablefmt="grid"))
        
        # 表3: 量化开销
        print("\n【表3】INT4 量化/反量化开销")
        quant_table = [
            ["操作", "平均耗时 (ms)", f"全部{num_samples}条 Total (s)"],
            [
                "Quantize",
                f"{results['quantization_overhead']['quantize_ms']:.4f}",
                f"{results['quantization_overhead']['total_quant_time_s']:.4f}",
            ],
            [
                "Dequantize",
                f"{results['quantization_overhead']['dequantize_ms']:.4f}",
                f"{results['quantization_overhead']['total_dequant_time_s']:.4f}",
            ],
            [
                "Total",
                f"{results['quantization_overhead']['total_quant_ms']:.4f}",
                f"{results['quantization_overhead']['total_all_requests_s']:.4f}",
            ],
        ]
        print(tabulate(quant_table, headers="firstrow", tablefmt="grid"))
        
        # 表4: 传输延迟
        print("\n【表4】传输大小与延迟 (单次请求)")
        transfer_results = results["transfer_latency"]
        
        for method_key in ["group_topk", "global_topk"]:
            if method_key in transfer_results:
                method_data = transfer_results[method_key]
                print(f"\n  >> {method_data['method']}")
                print(f"     Stage1 Size: {method_data['stage1_size']}")
                print(f"     Stage2 Size: {method_data['stage2_size']}")
                print(f"     Total Size:  {method_data['total_size']}")
                
                lat_table = [
                    ["带宽", "Stage1 Lat", "Stage2 Lat", "Total Lat", f"全部{num_samples}条 Lat"],
                ]
                for bw in BANDWIDTH_LIST:
                    bw_key = f"{bw}G"
                    # 传输延迟 * 样本数
                    stage1_lat = float(method_data[f"stage1_lat@{bw_key}"].replace(' s', ''))
                    stage2_lat = float(method_data[f"stage2_lat@{bw_key}"].replace(' s', ''))
                    total_lat = stage1_lat + stage2_lat
                    total_all = total_lat * num_samples
                    lat_table.append([
                        f"@{bw_key}",
                        method_data[f"stage1_lat@{bw_key}"],
                        method_data[f"stage2_lat@{bw_key}"],
                        f"{total_lat:.6f} s",
                        f"{total_all:.4f} s",
                    ])
                print(tabulate(lat_table, headers="firstrow", tablefmt="grid"))
        
        # 表5: 综合开销汇总
        print(f"\n【表5】综合开销汇总 (单次请求平均 / 全部{num_samples}条总计)")
        summary_table = [
            ["组件", "Group TopK 单次(ms)", "Global TopK 单次(ms)", "Group TopK 总计(s)", "Global TopK 总计(s)"],
            [
                "Outlier Detection",
                f"{results['group_topk_overhead']['total_outlier_detect_ms']:.4f}",
                f"{results['global_topk_overhead']['total_outlier_detect_ms']:.4f}",
                f"{results['group_topk_overhead']['total_all_requests_s']:.4f}",
                f"{results['global_topk_overhead']['total_all_requests_s']:.4f}",
            ],
            [
                "Affine Transform",
                f"{results['affine_transform_overhead']['total_affine_ms']:.4f}",
                f"{results['affine_transform_overhead']['total_affine_ms']:.4f}",
                f"{results['affine_transform_overhead']['total_all_requests_s']:.4f}",
                f"{results['affine_transform_overhead']['total_all_requests_s']:.4f}",
            ],
            [
                "Quantization",
                f"{results['quantization_overhead']['total_quant_ms']:.4f}",
                f"{results['quantization_overhead']['total_quant_ms']:.4f}",
                f"{results['quantization_overhead']['total_all_requests_s']:.4f}",
                f"{results['quantization_overhead']['total_all_requests_s']:.4f}",
            ],
        ]
        print(tabulate(summary_table, headers="firstrow", tablefmt="grid"))
    
    def save_results(self, results, output_dir="./output/overhead"):
        """
        保存测试结果到文件
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"{output_dir}/{self.model_name}_overhead_{datetime.now().strftime('%m-%d_%H%M')}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n结果已保存到: {filename}")
        return filename


def run_overhead_test(model_type):
    """
    运行单个模型的 overhead 测试
    """
    if model_type not in CONFIG:
        print(f"错误: 未知模型类型 '{model_type}'")
        return None
    
    config = CONFIG[model_type]
    
    print(f"\n{'#'*60}")
    print(f"# 加载模型: {model_type}")
    print(f"{'#'*60}")
    
    # 初始化引擎
    engine = BaseEngineMulti(config["model_path"], model_type=model_type)
    engine.target_layer1 = config["target_layers"][0]
    engine.target_layer2 = config["target_layers"][1]
    
    # 初始化数据加载器
    loader = WikitextLoader(
        engine.tokenizer,
        file_path=config["wiki_path"],
        seq_len=SEQ_LEN,
        model=model_type
    )
    
    # 创建测试器并运行测试
    tester = OverheadTester(
        engine=engine,
        loader=loader,
        model_name=model_type,
        seq_len=SEQ_LEN,
        num_requests=NUM_SAMPLES  # 使用 NUM_SAMPLES 作为测试数量
    )
    
    results = tester.run_full_test(config["target_layers"])
    
    if results:
        tester.print_results(results)
        tester.save_results(results)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Overhead 测试脚本")
    parser.add_argument("--model", type=str, default="all",
                       choices=["glm", "qwen_moe", "phi", "all"],
                       help="要测试的模型")
    parser.add_argument("--num_samples", type=int, default=NUM_SAMPLES,
                       help="实际测试的数据条数 (串行测试)")
    parser.add_argument("--seq_len", type=int, default=SEQ_LEN,
                       help="序列长度")
    
    args = parser.parse_args()
    
    global SEQ_LEN, NUM_SAMPLES
    SEQ_LEN = args.seq_len
    NUM_SAMPLES = args.num_samples
    
    print(f"="*60)
    print(f"Overhead 测试")
    print(f"参数: seq_len={SEQ_LEN}, num_samples={NUM_SAMPLES} (串行测试)")
    print(f"="*60)
    
    all_results = {}
    
    if args.model == "all":
        for model_type in ["phi", "glm", "qwen_moe"]:
            try:
                results = run_overhead_test(model_type)
                if results:
                    all_results[model_type] = results
            except Exception as e:
                print(f"测试 {model_type} 时出错: {e}")
                import traceback
                traceback.print_exc()
    else:
        results = run_overhead_test(args.model)
        if results:
            all_results[args.model] = results
    
    # 保存汇总结果
    if all_results:
        import os
        os.makedirs("./output/overhead", exist_ok=True)
        summary_file = f"./output/overhead/all_models_overhead_{datetime.now().strftime('%m-%d_%H%M')}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n汇总结果已保存到: {summary_file}")
    
    print("\n所有测试完成!")


if __name__ == "__main__":
    main()
