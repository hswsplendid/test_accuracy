"""
Group Top-K 超参数 k 值搜索测试脚本
用于评估不同 k 值对 GLM4 和 Qwen-MoE 模型的影响
评估指标: PPL, 通信/传输大小, 计算时间, Accuracy

使用方法:
    # 仅测试 GLM4 的 PPL、传输大小、计算时间
    python test_topk_sweep.py --model glm
    
    # 测试 Qwen-MoE
    python test_topk_sweep.py --model qwen_moe
    
    # 同时测试两个模型
    python test_topk_sweep.py --model both
    
    # 包含 Accuracy 测试（需要较长时间）
    python test_topk_sweep.py --model glm --with_accuracy
    
    # 自定义 k 值范围
    python test_topk_sweep.py --model glm --k_values 1 4 8 16 32
    
    # 测试不同量化位宽
    python test_topk_sweep.py --model glm --quant_bits 2 4 8
"""
import json
import time
import torch
from datetime import datetime
try:
    from tabulate import tabulate
except ImportError:
    print("Installing tabulate...")
    import subprocess
    subprocess.check_call(["pip", "install", "tabulate"])
    from tabulate import tabulate
from module.engine import BaseEngineMulti
from module.loader import WikitextLoader, LongChatLoader
from tqdm import tqdm


# ============== 配置区域 ==============
# 可以在这里修改默认配置

CONFIG = {
    "glm": {
        "model_path": "/root/share/models/glm-4-9b-chat-1m",
        "target_layers": [4, 34],
        "wiki_path": "datasets/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "longchat_path": "/root/share/datasets/L-eval/LEval/Exam/topic_retrieval_longchat.jsonl",
    },
    "qwen_moe": {
        "model_path": "/root/share/models/Qwen3-30B-A3B",
        "target_layers": [4, 42],
        "wiki_path": "/root/share/datasets/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "longchat_path": "/root/share/datasets/L-eval/LEval/Exam/topic_retrieval_longchat.jsonl",
    }
}

# 默认测试的 k 值范围
DEFAULT_K_VALUES = [1, 2, 4, 7, 8, 12, 16, 24, 32]

# 支持的量化位宽及对应的测试方法名
QUANT_METHODS = {
    2: "INT2_Delta_Mix_Group",
    4: "INT4_Delta_Mix_Group", 
    8: "INT8_Delta_Mix_Group",
}

# 通信带宽配置 (Gbps)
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


class TopKSweepTester:
    """Group Top-K 超参数 k 值搜索测试器"""
    
    def __init__(self, engine, loader, model_name="model", dataset="wiki", quant_bits=4):
        self.engine = engine
        self.loader = loader
        self.model_name = model_name
        self.dataset = dataset
        self.quant_bits = quant_bits
        self.quant_method = QUANT_METHODS.get(quant_bits, "INT4_Delta_Mix_Group")
        self.results = {}
        
        # 确保使用 group_topk 方法
        self.engine.edit_tools.outlier_method = "group_topk"
        print(f"  >> Outlier method set to: {self.engine.edit_tools.outlier_method}")
        
    def set_outlier_k(self, k_value):
        """动态设置 Group Top-K 的 k 值（两阶段共用同一个 k）"""
        self.engine.edit_tools.k = k_value
        print(f"  >> Set outlier k = {k_value} (applies to both stages)")
    
    def run_ppl_test(self, target_layers, max_length=2048):
        """
        计算困惑度（PPL）
        Returns:
            float: 困惑度值
        """
        edit_config = {
            target_layers[0]: "INT8_Mix_Group",
            target_layers[1]: self.quant_method
        }
        self.engine.register_layer_hooks(edit_config)
        
        ppl = self.engine.calculate_perplexity(self.loader.input_ids, max_length=max_length)
        
        self.engine.remove_hooks()
        return ppl
    
    def run_transfer_size_test(self, target_layers):
        """
        测量两阶段的传输大小
        Returns:
            dict: 包含两阶段传输大小的字典
        """
        data_iter = self.loader.get_batches()
        input_ids = next(data_iter)
        
        edit_config = {
            target_layers[0]: "INT8_Mix_Group",
            target_layers[1]: self.quant_method
        }
        self.engine.register_layer_hooks(edit_config)
        
        _ = self.engine.generate(input_ids, 1)  # 只测 prefill
        
        result = {
            "stage1_size": self.engine.hid1_size,  # 第一阶段传输大小
            "stage2_size": self.engine.hid2_size,  # 第二阶段传输大小
        }
        
        # 计算不同带宽下的通信时延
        stage1_bytes = parse_size_to_bytes(self.engine.hid1_size)
        stage2_bytes = parse_size_to_bytes(self.engine.hid2_size)
        total_bytes = stage1_bytes + stage2_bytes
        
        result["stage1_bytes"] = stage1_bytes
        result["stage2_bytes"] = stage2_bytes
        result["total_bytes"] = total_bytes
        
        # 计算不同带宽下的时延
        for bw in BANDWIDTH_LIST:
            bw_key = f"{bw}G"
            result[f"stage1_lat@{bw_key}"] = calculate_transfer_latency(stage1_bytes, bw)
            result[f"stage2_lat@{bw_key}"] = calculate_transfer_latency(stage2_bytes, bw)
            result[f"total_lat@{bw_key}"] = calculate_transfer_latency(total_bytes, bw)
        
        self.engine.remove_hooks()
        return result
    
    def run_timing_test(self, target_layers, num_iterations=5):
        """
        分别测量第一阶段和第二阶段的计算时间（离群点提取+量化+反量化）
        Returns:
            dict: 包含两阶段各项时间的字典
        """
        data_iter = self.loader.get_batches()
        input_ids = next(data_iter)
        
        # 获取样本 hidden state 用于时间测量
        edit_config = {
            target_layers[0]: "Base",
            target_layers[1]: "Base"
        }
        self.engine.register_layer_hooks(edit_config)
        _ = self.engine.generate(input_ids, 1)
        test_tensor_stage1 = self.engine.hid1.clone()  # 第一阶段的输入
        test_tensor_stage2 = self.engine.hid2.clone()  # 第二阶段的输入
        self.engine.remove_hooks()
        
        result = {}
        
        # ============ 第一阶段: INT8_Mix_Group ============
        print("    [Stage 1: INT8_Mix_Group]")
        
        # 离群值提取时间
        stage1_outlier_times = []
        for _ in range(num_iterations):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = self.engine.edit_tools.extract_outliers_group_topk(
                test_tensor_stage1, 
                self.engine.edit_tools.group_size, 
                self.engine.edit_tools.k
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage1_outlier_times.append(time.perf_counter() - start)
        
        # INT8 量化时间
        stage1_quant_times = []
        stage1_quantized_data = None
        for _ in range(num_iterations):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            stage1_quantized_data, _ = self.engine.edit_tools.quantize_fp16_int8(
                test_tensor_stage1, 
                mixed_precision=True, 
                use_grouping=True
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage1_quant_times.append(time.perf_counter() - start)
        
        # INT8 反量化时间
        stage1_dequant_times = []
        for _ in range(num_iterations):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = self.engine.edit_tools.dequantize_int8_fp16(stage1_quantized_data)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage1_dequant_times.append(time.perf_counter() - start)
        
        result["stage1_outlier_ms"] = sum(stage1_outlier_times) / len(stage1_outlier_times) * 1000
        result["stage1_quant_ms"] = sum(stage1_quant_times) / len(stage1_quant_times) * 1000
        result["stage1_dequant_ms"] = sum(stage1_dequant_times) / len(stage1_dequant_times) * 1000
        result["stage1_total_ms"] = result["stage1_outlier_ms"] + result["stage1_quant_ms"] + result["stage1_dequant_ms"]
        
        # ============ 第二阶段: INTx_Delta_Mix_Group ============
        print(f"    [Stage 2: {self.quant_method}]")
        
        # 根据量化位宽选择量化函数
        if self.quant_bits == 2:
            quant_func = self.engine.edit_tools.quantize_fp16_int2
            dequant_func = self.engine.edit_tools.dequantize_int2_fp16
        elif self.quant_bits == 4:
            quant_func = self.engine.edit_tools.quantize_fp16_int4
            dequant_func = self.engine.edit_tools.dequantize_int4_fp16
        else:  # 8
            quant_func = self.engine.edit_tools.quantize_fp16_int8
            dequant_func = self.engine.edit_tools.dequantize_int8_fp16
        
        # 计算 delta（模拟第二阶段的输入）
        # 注意：实际的 delta = hid2 - hid1_quant，这里用 test_tensor_stage2 模拟
        delta_tensor = test_tensor_stage2  # 简化：直接用 hid2 作为测试张量
        
        # 离群值提取时间
        stage2_outlier_times = []
        for _ in range(num_iterations):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = self.engine.edit_tools.extract_outliers_group_topk(
                delta_tensor, 
                self.engine.edit_tools.group_size, 
                self.engine.edit_tools.k
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage2_outlier_times.append(time.perf_counter() - start)
        
        # INTx 量化时间
        stage2_quant_times = []
        stage2_quantized_data = None
        for _ in range(num_iterations):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            stage2_quantized_data, _ = quant_func(
                delta_tensor, 
                mixed_precision=True, 
                use_grouping=True
            )
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage2_quant_times.append(time.perf_counter() - start)
        
        # INTx 反量化时间
        stage2_dequant_times = []
        for _ in range(num_iterations):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            _ = dequant_func(stage2_quantized_data)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            stage2_dequant_times.append(time.perf_counter() - start)
        
        result["stage2_outlier_ms"] = sum(stage2_outlier_times) / len(stage2_outlier_times) * 1000
        result["stage2_quant_ms"] = sum(stage2_quant_times) / len(stage2_quant_times) * 1000
        result["stage2_dequant_ms"] = sum(stage2_dequant_times) / len(stage2_dequant_times) * 1000
        result["stage2_total_ms"] = result["stage2_outlier_ms"] + result["stage2_quant_ms"] + result["stage2_dequant_ms"]
        
        # ============ 总计 ============
        result["total_outlier_ms"] = result["stage1_outlier_ms"] + result["stage2_outlier_ms"]
        result["total_quant_ms"] = result["stage1_quant_ms"] + result["stage2_quant_ms"]
        result["total_dequant_ms"] = result["stage1_dequant_ms"] + result["stage2_dequant_ms"]
        result["total_compute_ms"] = result["stage1_total_ms"] + result["stage2_total_ms"]
        
        return result
    
    def run_accuracy_test(self, target_layers, max_new_tokens=50, max_samples=None):
        """
        Accuracy 测试
        Returns:
            float: 准确率
        """
        edit_config = {
            target_layers[0]: "INT8_Mix_Group",
            target_layers[1]: self.quant_method
        }
        self.engine.register_layer_hooks(edit_config)
        
        hits = 0
        total = 0
        
        for i, sample in enumerate(self.loader):
            if max_samples and i >= max_samples:
                break
            
            prompt_length = len(sample["prompt"])
            
            try:
                generated_text = self.engine.generate(
                    sample["input_ids"], 
                    max_new_tokens=max_new_tokens
                )
                
                if len(generated_text) > prompt_length:
                    answer = generated_text[prompt_length:].strip()
                else:
                    answer = generated_text.strip()
                
                if not answer and "Answer:" in generated_text:
                    answer = generated_text.split("Answer:")[-1].strip()
                
                ground_truth = sample["ground_truth"]
                hit = ground_truth.lower() in answer.lower()
                
                if hit:
                    hits += 1
                total += 1
                
            except Exception as e:
                print(f"Error processing sample {i}: {e}")
                continue
        
        self.engine.remove_hooks()
        
        return hits / total if total > 0 else 0.0
    
    def run_k_sweep(self, k_values, target_layers, test_types=None, max_ppl_length=2048, max_acc_samples=None):
        """
        对不同的 k 值进行测试
        
        Args:
            k_values: 要测试的 k 值列表
            target_layers: 目标层 [layer1, layer2]
            test_types: 测试类型列表 ['ppl', 'size', 'timing', 'accuracy']
            max_ppl_length: PPL 测试的最大长度
            max_acc_samples: Accuracy 测试的最大样本数
        """
        if test_types is None:
            test_types = ['ppl', 'size', 'timing']
        
        print(f"\n{'='*60}")
        print(f"Starting Group Top-K Sweep Test for {self.model_name}")
        print(f"K values: {k_values}")
        print(f"Test types: {test_types}")
        print(f"Quant method: Stage1=INT8_Mix_Group, Stage2={self.quant_method}")
        print(f"Outlier method: {self.engine.edit_tools.outlier_method}")
        print(f"{'='*60}\n")
        
        for k in k_values:
            print(f"\n>>> Testing k = {k}")
            self.set_outlier_k(k)
            
            result = {"k": k}
            
            if 'ppl' in test_types:
                print("  Running PPL test...")
                ppl = self.run_ppl_test(target_layers, max_ppl_length)
                result["ppl"] = ppl
                print(f"    PPL: {ppl:.4f}")
            
            if 'size' in test_types:
                print("  Running transfer size test...")
                size_result = self.run_transfer_size_test(target_layers)
                result["transfer"] = size_result
                print(f"    Stage1 Size: {size_result['stage1_size']}")
                print(f"    Stage2 Size: {size_result['stage2_size']}")
                for bw in BANDWIDTH_LIST:
                    bw_key = f"{bw}G"
                    print(f"    Total Latency @{bw_key}: {size_result[f'total_lat@{bw_key}']:.6f} s")
            
            if 'timing' in test_types:
                print("  Running timing test...")
                timing = self.run_timing_test(target_layers)
                result["timing"] = timing
                print(f"    [Stage1] Outlier: {timing['stage1_outlier_ms']:.2f}ms, Quant: {timing['stage1_quant_ms']:.2f}ms, Dequant: {timing['stage1_dequant_ms']:.2f}ms, Total: {timing['stage1_total_ms']:.2f}ms")
                print(f"    [Stage2] Outlier: {timing['stage2_outlier_ms']:.2f}ms, Quant: {timing['stage2_quant_ms']:.2f}ms, Dequant: {timing['stage2_dequant_ms']:.2f}ms, Total: {timing['stage2_total_ms']:.2f}ms")
                print(f"    [Total]  Compute: {timing['total_compute_ms']:.2f}ms")
            
            if 'accuracy' in test_types:
                print("  Running accuracy test...")
                acc = self.run_accuracy_test(target_layers, max_samples=max_acc_samples)
                result["accuracy"] = acc
                print(f"    Accuracy: {acc:.4f}")
            
            self.results[k] = result
        
        return self.results
    
    def display_results_table(self):
        """以表格形式显示结果"""
        if not self.results:
            print("No results to display.")
            return
        
        # ========== 表1: PPL 和 Accuracy ==========
        print(f"\n{'='*80}")
        print(f"Group Top-K Sweep Results for {self.model_name} - PPL & Accuracy")
        print(f"{'='*80}")
        
        headers1 = ["k值", "PPL", "Accuracy"]
        rows1 = []
        for k, result in sorted(self.results.items()):
            row = [k]
            row.append(f"{result.get('ppl', 'N/A'):.4f}" if isinstance(result.get('ppl'), float) else 'N/A')
            row.append(f"{result.get('accuracy', 'N/A'):.4f}" if isinstance(result.get('accuracy'), float) else 'N/A')
            rows1.append(row)
        print(tabulate(rows1, headers=headers1, tablefmt="grid"))
        
        # ========== 表2: 传输大小和通信时延 ==========
        print(f"\n{'='*120}")
        print(f"Group Top-K Sweep Results for {self.model_name} - Transfer Size & Latency")
        print(f"{'='*120}")
        
        headers2 = ["k值", "Stage1 Size", "Stage2 Size", "Total Size"]
        for bw in BANDWIDTH_LIST:
            headers2.append(f"Lat@{bw}G (s)")
        
        rows2 = []
        for k, result in sorted(self.results.items()):
            row = [k]
            transfer = result.get('transfer', {})
            row.append(transfer.get('stage1_size', 'N/A'))
            row.append(transfer.get('stage2_size', 'N/A'))
            total_bytes = transfer.get('total_bytes', 0)
            if total_bytes > 1024*1024:
                row.append(f"{total_bytes/(1024*1024):.2f} MB")
            elif total_bytes > 1024:
                row.append(f"{total_bytes/1024:.2f} KB")
            else:
                row.append(f"{total_bytes:.0f} B")
            
            for bw in BANDWIDTH_LIST:
                bw_key = f"{bw}G"
                lat = transfer.get(f'total_lat@{bw_key}', 0)
                row.append(f"{lat:.6f}")
            rows2.append(row)
        print(tabulate(rows2, headers=headers2, tablefmt="grid"))
        
        # ========== 表3: 计算时间（分阶段） ==========
        print(f"\n{'='*140}")
        print(f"Group Top-K Sweep Results for {self.model_name} - Compute Time (ms)")
        print(f"{'='*140}")
        
        headers3 = ["k值", 
                    "S1-Outlier", "S1-Quant", "S1-Dequant", "S1-Total",
                    "S2-Outlier", "S2-Quant", "S2-Dequant", "S2-Total",
                    "Total"]
        rows3 = []
        for k, result in sorted(self.results.items()):
            row = [k]
            timing = result.get('timing', {})
            row.append(f"{timing.get('stage1_outlier_ms', 0):.2f}")
            row.append(f"{timing.get('stage1_quant_ms', 0):.2f}")
            row.append(f"{timing.get('stage1_dequant_ms', 0):.2f}")
            row.append(f"{timing.get('stage1_total_ms', 0):.2f}")
            row.append(f"{timing.get('stage2_outlier_ms', 0):.2f}")
            row.append(f"{timing.get('stage2_quant_ms', 0):.2f}")
            row.append(f"{timing.get('stage2_dequant_ms', 0):.2f}")
            row.append(f"{timing.get('stage2_total_ms', 0):.2f}")
            row.append(f"{timing.get('total_compute_ms', 0):.2f}")
            rows3.append(row)
        print(tabulate(rows3, headers=headers3, tablefmt="grid"))
        
        # ========== 表4: 综合表（简化版） ==========
        print(f"\n{'='*150}")
        print(f"Group Top-K Sweep Results for {self.model_name} - Summary")
        print(f"{'='*150}")
        
        headers4 = ["k值", "PPL", "Total Size", "Compute(ms)"]
        for bw in BANDWIDTH_LIST:
            headers4.append(f"Lat@{bw}G(s)")
        headers4.append("Accuracy")
        
        rows4 = []
        for k, result in sorted(self.results.items()):
            row = [k]
            row.append(f"{result.get('ppl', 'N/A'):.4f}" if isinstance(result.get('ppl'), float) else 'N/A')
            
            transfer = result.get('transfer', {})
            total_bytes = transfer.get('total_bytes', 0)
            if total_bytes > 1024*1024:
                row.append(f"{total_bytes/(1024*1024):.2f} MB")
            elif total_bytes > 1024:
                row.append(f"{total_bytes/1024:.2f} KB")
            else:
                row.append(f"{total_bytes:.0f} B")
            
            timing = result.get('timing', {})
            row.append(f"{timing.get('total_compute_ms', 0):.2f}")
            
            for bw in BANDWIDTH_LIST:
                bw_key = f"{bw}G"
                lat = transfer.get(f'total_lat@{bw_key}', 0)
                row.append(f"{lat:.6f}")
            
            row.append(f"{result.get('accuracy', 'N/A'):.4f}" if isinstance(result.get('accuracy'), float) else 'N/A')
            rows4.append(row)
        print(tabulate(rows4, headers=headers4, tablefmt="grid"))
        
    def save_results(self, output_dir="./output/topk_sweep"):
        """保存结果到 JSON 文件"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%m-%d_%H%M')
        filename = f"{output_dir}/{self.model_name}_topk_sweep_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                "model": self.model_name,
                "dataset": self.dataset,
                "timestamp": timestamp,
                "quant_bits": self.quant_bits,
                "quant_method_stage1": "INT8_Mix_Group",
                "quant_method_stage2": self.quant_method,
                "outlier_method": self.engine.edit_tools.outlier_method,
                "group_size": self.engine.edit_tools.group_size,
                "bandwidth_list_gbps": BANDWIDTH_LIST,
                "results": self.results
            }, f, indent=4, ensure_ascii=False)
        
        print(f"\nResults saved to {filename}")
        return filename
        
        print(f"\nResults saved to {filename}")
        return filename


def run_topk_sweep_glm4(k_values=None, quant_bits=4):
    """运行 GLM4 模型的 Top-K 超参数搜索"""
    if k_values is None:
        k_values = DEFAULT_K_VALUES
    
    config = CONFIG["glm"]
    MODEL_PATH = config["model_path"]
    WIKI_PATH = config["wiki_path"]
    TARGET_LAYERS = config["target_layers"]
    
    print("Initializing GLM4 engine...")
    engine = BaseEngineMulti(MODEL_PATH, model_type="glm")
    engine.target_layer1 = TARGET_LAYERS[0]
    engine.target_layer2 = TARGET_LAYERS[1]
    
    print("Initializing data loader...")
    loader = WikitextLoader(
        engine.tokenizer, 
        file_path=WIKI_PATH, 
        seq_len=1024, 
        model="glm"
    )
    
    # 创建测试器
    tester = TopKSweepTester(engine, loader, model_name="glm4", dataset="wikitext", quant_bits=quant_bits)
    
    # 运行测试
    results = tester.run_k_sweep(
        k_values=k_values,
        target_layers=TARGET_LAYERS,
        test_types=['ppl', 'size', 'timing'],
        max_ppl_length=2048
    )
    
    # 显示和保存结果
    tester.display_results_table()
    tester.save_results()
    
    return results


def run_topk_sweep_qwen_moe(k_values=None, quant_bits=4):
    """运行 Qwen-MoE 模型的 Top-K 超参数搜索"""
    if k_values is None:
        k_values = DEFAULT_K_VALUES
    
    config = CONFIG["qwen_moe"]
    MODEL_PATH = config["model_path"]
    WIKI_PATH = config["wiki_path"]
    TARGET_LAYERS = config["target_layers"]
    
    print("Initializing Qwen-MoE engine...")
    engine = BaseEngineMulti(MODEL_PATH, model_type="qwen_moe")
    engine.target_layer1 = TARGET_LAYERS[0]
    engine.target_layer2 = TARGET_LAYERS[1]
    
    print("Initializing data loader...")
    loader = WikitextLoader(
        engine.tokenizer, 
        file_path=WIKI_PATH, 
        seq_len=1024, 
        model="qwen_moe"
    )
    
    # 创建测试器
    tester = TopKSweepTester(engine, loader, model_name="qwen_moe", dataset="wikitext", quant_bits=quant_bits)
    
    # 运行测试
    results = tester.run_k_sweep(
        k_values=k_values,
        target_layers=TARGET_LAYERS,
        test_types=['ppl', 'size', 'timing'],
        max_ppl_length=2048
    )
    
    # 显示和保存结果
    tester.display_results_table()
    tester.save_results()
    
    return results


def run_topk_sweep_with_accuracy(model_type="glm", k_values=None, quant_bits=4):
    """
    运行包含 Accuracy 测试的完整 Top-K 超参数搜索
    
    Args:
        model_type: 'glm' 或 'qwen_moe'
        k_values: k 值列表
        quant_bits: 量化位宽
    """
    if k_values is None:
        k_values = DEFAULT_K_VALUES
    
    config = CONFIG.get(model_type if model_type != "glm" else "glm", CONFIG["glm"])
    
    if model_type == "glm":
        MODEL_PATH = config["model_path"]
        TARGET_LAYERS = config["target_layers"]
        model_name = "glm4"
    else:
        MODEL_PATH = config["model_path"]
        TARGET_LAYERS = config["target_layers"]
        model_name = "qwen_moe"
    
    LONGCHAT_PATH = config["longchat_path"]
    
    print(f"Initializing {model_name} engine...")
    engine = BaseEngineMulti(MODEL_PATH, model_type=model_type if model_type != "glm" else "glm")
    engine.target_layer1 = TARGET_LAYERS[0]
    engine.target_layer2 = TARGET_LAYERS[1]
    
    print("Initializing LongChat data loader...")
    loader = LongChatLoader(
        engine.tokenizer,
        file_path=LONGCHAT_PATH,
        model=model_type if model_type != "glm" else "glm"
    )
    
    # 创建测试器
    tester = TopKSweepTester(engine, loader, model_name=model_name, dataset="longchat", quant_bits=quant_bits)
    
    # 运行测试（包含 accuracy）
    results = tester.run_k_sweep(
        k_values=k_values,
        target_layers=TARGET_LAYERS,
        test_types=['size', 'timing', 'accuracy'],
        max_acc_samples=50  # 限制样本数以节省时间
    )
    
    # 显示和保存结果
    tester.display_results_table()
    tester.save_results()
    
    return results


def run_multi_bits_sweep(model_type="glm", k_values=None, quant_bits_list=None):
    """
    对不同量化位宽进行 Top-K 超参数搜索
    
    Args:
        model_type: 'glm' 或 'qwen_moe'
        k_values: k 值列表
        quant_bits_list: 量化位宽列表 [2, 4, 8]
    """
    if k_values is None:
        k_values = DEFAULT_K_VALUES
    if quant_bits_list is None:
        quant_bits_list = [2, 4, 8]
    
    all_results = {}
    
    for bits in quant_bits_list:
        print(f"\n{'='*60}")
        print(f"Testing with INT{bits} quantization")
        print(f"{'='*60}")
        
        if model_type == "glm":
            results = run_topk_sweep_glm4(k_values, quant_bits=bits)
        else:
            results = run_topk_sweep_qwen_moe(k_values, quant_bits=bits)
        
        all_results[f"INT{bits}"] = results
    
    # 打印综合对比表
    print_multi_bits_comparison(all_results, model_type)
    
    return all_results


def print_multi_bits_comparison(all_results, model_type):
    """打印多位宽对比表"""
    print(f"\n{'='*120}")
    print(f"{model_type.upper()} 多位宽 Top-K 超参数对比表")
    print(f"{'='*120}")
    
    # 收集所有 k 值
    all_k = set()
    for bits_name, results in all_results.items():
        all_k.update(results.keys())
    
    # 构建表格
    headers = ["k值"]
    for bits_name in sorted(all_results.keys()):
        headers.extend([f"{bits_name}-PPL", f"{bits_name}-Size", f"{bits_name}-Time(ms)"])
    
    rows = []
    for k in sorted(all_k):
        row = [k]
        for bits_name in sorted(all_results.keys()):
            result = all_results[bits_name].get(k, {})
            ppl = result.get('ppl')
            size = result.get('transfer_size', 'N/A')
            timing = result.get('timing', {})
            total_time = timing.get('total_ms', 0)
            
            row.append(f"{ppl:.4f}" if ppl else 'N/A')
            row.append(size)
            row.append(f"{total_time:.2f}" if total_time else 'N/A')
        rows.append(row)
    
    print(tabulate(rows, headers=headers, tablefmt="grid"))


def main():
    """主函数 - 可以选择运行哪些测试"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Group Top-K Hyperparameter Sweep Test")
    parser.add_argument("--model", type=str, default="glm", choices=["glm", "qwen_moe", "both"],
                        help="要测试的模型: glm, qwen_moe, 或 both")
    parser.add_argument("--test_types", type=str, nargs='+', default=['ppl', 'size', 'timing'],
                        help="测试类型: ppl, size, timing, accuracy")
    parser.add_argument("--k_values", type=int, nargs='+', default=DEFAULT_K_VALUES,
                        help="要测试的 k 值列表")
    parser.add_argument("--with_accuracy", action="store_true",
                        help="是否运行 accuracy 测试（需要 LongChat 数据集）")
    parser.add_argument("--quant_bits", type=int, nargs='+', default=[4],
                        help="量化位宽: 2, 4, 8 或组合")
    parser.add_argument("--multi_bits", action="store_true",
                        help="是否对多个量化位宽进行对比测试")
    
    args = parser.parse_args()
    
    k_values = args.k_values
    
    if args.multi_bits:
        # 多位宽对比测试
        if args.model == "both":
            print("\n" + "="*60)
            print("Running GLM4 Multi-Bits Top-K Sweep...")
            print("="*60)
            run_multi_bits_sweep("glm", k_values, args.quant_bits)
            
            print("\n" + "="*60)
            print("Running Qwen-MoE Multi-Bits Top-K Sweep...")
            print("="*60)
            run_multi_bits_sweep("qwen_moe", k_values, args.quant_bits)
        else:
            run_multi_bits_sweep(args.model, k_values, args.quant_bits)
    elif args.with_accuracy:
        quant_bits = args.quant_bits[0] if args.quant_bits else 4
        if args.model == "both":
            print("\n" + "="*60)
            print("Running GLM4 Top-K Sweep with Accuracy...")
            print("="*60)
            run_topk_sweep_with_accuracy("glm", k_values, quant_bits)
            
            print("\n" + "="*60)
            print("Running Qwen-MoE Top-K Sweep with Accuracy...")
            print("="*60)
            run_topk_sweep_with_accuracy("qwen_moe", k_values, quant_bits)
        else:
            run_topk_sweep_with_accuracy(args.model, k_values, quant_bits)
    else:
        quant_bits = args.quant_bits[0] if args.quant_bits else 4
        if args.model == "both":
            print("\n" + "="*60)
            print("Running GLM4 Top-K Sweep...")
            print("="*60)
            run_topk_sweep_glm4(k_values, quant_bits)
            
            print("\n" + "="*60)
            print("Running Qwen-MoE Top-K Sweep...")
            print("="*60)
            run_topk_sweep_qwen_moe(k_values, quant_bits)
        elif args.model == "glm":
            run_topk_sweep_glm4(k_values, quant_bits)
        else:
            run_topk_sweep_qwen_moe(k_values, quant_bits)
    
    print("\nAll tests completed!")


if __name__ == "__main__":
    main()
