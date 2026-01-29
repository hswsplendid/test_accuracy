"""
Group TopK 超参数搜索测试脚本

目的：确定 group topk 离群值判断的最优超参数组合
- 分组大小 (group_size)
- 每组离群值选择数量 (k)

测试方法：
- 第一跳：INT8 混合精度
- 第二跳：INT4 AffDelta Mix-group topk

评测指标：
1. PPL (Perplexity) - 测试完整数据集
2. 两跳传输的中间激活数据量之和 - 完整数据集累计
3. 对比基线：两跳都是 FP16 的传输数据量

使用方法:
    python test_group_topk_hyperparam.py
    python test_group_topk_hyperparam.py --group_sizes 64,128,256 --k_values 1,2,4
"""
import os
import json
import torch
import argparse
import numpy as np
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
    "model_path": "/root/share/models/glm-4-9b-chat-1m",
    "model_type": "glm",
    "target_layers": [4, 34],
    "wiki_path": "/root/share/datasets/wikitext-2-raw-v1/test-00000-of-00001.parquet",
}

# 超参数搜索空间
DEFAULT_GROUP_SIZES = [32, 64, 128, 256]  # 分组大小
DEFAULT_K_VALUES = [1, 2, 4, 8, 16]        # 每组离群值数量

# 测试参数
SEQ_LEN = 1024
# =====================================


class HyperparamSearcher:
    """Group TopK 超参数搜索器"""
    
    def __init__(self, engine, loader, target_layers, model_name="glm"):
        self.engine = engine
        self.loader = loader
        self.target_layers = target_layers
        self.model_name = model_name
        self.results = []
        
    def _calculate_fp16_size(self, hidden_states):
        """计算 FP16 格式的数据大小（字节）"""
        # FP16 = 2 bytes per element
        num_elements = hidden_states.numel()
        return num_elements * 2
    
    def _parse_size_to_bytes(self, size_str):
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
    
    def _bytes_to_readable(self, size_bytes):
        """将字节数转换为可读字符串"""
        if size_bytes < 1024:
            return f"{size_bytes:.2f} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.2f} KB"
        else:
            return f"{size_bytes / (1024 * 1024):.2f} MB"
    
    def test_fp16_baseline(self):
        """
        测试 FP16 基线：两跳都是 FP16 传输
        返回：PPL 和总传输数据量
        """
        print("\n>>> 测试 FP16 基线...")
        
        # 注册 Base hooks（不做任何量化）
        edit_config = {
            self.target_layers[0]: "Base",
            self.target_layers[1]: "Base"
        }
        self.engine.register_layer_hooks(edit_config)
        
        total_loss = 0.0
        total_tokens = 0
        total_transfer_bytes = 0
        num_samples = 0
        
        data_iter = self.loader.get_batches()
        
        for input_ids in tqdm(data_iter, desc="FP16 Baseline"):
            try:
                # 前向传播计算 loss
                with torch.no_grad():
                    first_layer_device = self.engine._get_input_device()
                    input_ids_tensor = input_ids.to(first_layer_device)
                    
                    outputs = self.engine.model(
                        input_ids=input_ids_tensor,
                        labels=input_ids_tensor
                    )
                    loss = outputs.loss.item()
                    
                    # 累计 loss 和 token 数
                    num_tokens = input_ids.numel()
                    total_loss += loss * num_tokens
                    total_tokens += num_tokens
                    
                    # 计算 FP16 传输数据量（两跳）
                    if self.engine.hid1 is not None and self.engine.hid2 is not None:
                        hid1_size = self._calculate_fp16_size(self.engine.hid1)
                        hid2_size = self._calculate_fp16_size(self.engine.hid2)
                        total_transfer_bytes += hid1_size + hid2_size
                    
                    num_samples += 1
                    
            except StopIteration:
                break
            except Exception as e:
                print(f"Error: {e}")
                continue
        
        self.engine.remove_hooks()
        
        # 计算 PPL
        avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
        ppl = np.exp(avg_loss)
        
        return {
            "method": "FP16 Baseline",
            "ppl": ppl,
            "total_transfer_bytes": total_transfer_bytes,
            "total_transfer_readable": self._bytes_to_readable(total_transfer_bytes),
            "num_samples": num_samples,
            "total_tokens": total_tokens,
        }
    
    def test_hyperparam_combination(self, group_size, k):
        """
        测试特定的超参数组合
        Args:
            group_size: 分组大小
            k: 每组离群值数量
        Returns:
            dict: 包含 PPL 和传输数据量的结果
        """
        print(f"\n>>> 测试超参数: group_size={group_size}, k={k}...")
        
        # 更新 EditTools 配置
        self.engine.edit_tools.group_size = group_size
        self.engine.edit_tools.k = k
        self.engine.edit_tools.outlier_method = "group_topk"
        
        # 自定义 hook 来记录传输数据量
        total_loss = 0.0
        total_tokens = 0
        total_stage1_bytes = 0
        total_stage2_bytes = 0
        num_samples = 0
        
        # 创建独立的 EditTools 用于计算传输大小
        edit_tools = EditTools(
            outlier_method="group_topk",
            group_size=group_size,
            k=k
        )
        
        data_iter = self.loader.get_batches()
        
        for input_ids in tqdm(data_iter, desc=f"g={group_size}, k={k}"):
            try:
                with torch.no_grad():
                    first_layer_device = self.engine._get_input_device()
                    input_ids_tensor = input_ids.to(first_layer_device)
                    
                    # ========== 第一跳：INT8 混合精度 ==========
                    # 获取第一跳的 hidden states
                    edit_config_stage1 = {
                        self.target_layers[0]: "Base",
                    }
                    self.engine.register_layer_hooks(edit_config_stage1)
                    
                    outputs = self.engine.model(
                        input_ids=input_ids_tensor,
                        use_cache=False
                    )
                    
                    hid1 = self.engine.hid1.clone() if self.engine.hid1 is not None else None
                    self.engine.remove_hooks()
                    
                    if hid1 is None:
                        continue
                    
                    # 计算 INT8 混合精度的传输大小
                    _, stage1_size_str = edit_tools.simulate_quant_int8(
                        hid1, mixed_precision=True, use_group=True
                    )
                    stage1_bytes = self._parse_size_to_bytes(stage1_size_str)
                    total_stage1_bytes += stage1_bytes
                    
                    # ========== 完整前向传播计算 PPL ==========
                    # 使用实际的量化方法
                    edit_config_full = {
                        self.target_layers[0]: "INT8_Mix_Group",
                        self.target_layers[1]: "INT4_AffDelta_Mix_Group"
                    }
                    self.engine.register_layer_hooks(edit_config_full)
                    
                    outputs = self.engine.model(
                        input_ids=input_ids_tensor,
                        labels=input_ids_tensor
                    )
                    loss = outputs.loss.item()
                    
                    hid1_quant = self.engine.hid1_quant if hasattr(self.engine, 'hid1_quant') else None
                    hid2 = self.engine.hid2 if hasattr(self.engine, 'hid2') else None
                    hid1_orig = self.engine.hid1 if hasattr(self.engine, 'hid1') else None
                    
                    self.engine.remove_hooks()
                    
                    # 累计 loss 和 token 数
                    num_tokens = input_ids.numel()
                    total_loss += loss * num_tokens
                    total_tokens += num_tokens
                    
                    # ========== 第二跳：INT4 AffDelta Mix Group ==========
                    if hid1_quant is not None and hid2 is not None and hid1_orig is not None:
                        # 计算仿射变换
                        aff_hid1_quant, aff_size, slope, intercept = edit_tools.affine_transform(
                            hid1_quant, hid2
                        )
                        aff_hid1 = edit_tools._apply_channel_affine(hid1_orig, slope, intercept)
                        delta = hid2 - aff_hid1_quant
                        
                        # 计算 INT4 混合精度的传输大小
                        _, stage2_size_str = edit_tools.quantize_fp16_int4(
                            delta, mixed_precision=True, use_grouping=True, add_bytes=aff_size
                        )
                        stage2_bytes = self._parse_size_to_bytes(stage2_size_str)
                        total_stage2_bytes += stage2_bytes
                    
                    num_samples += 1
                    
            except StopIteration:
                break
            except Exception as e:
                print(f"Error at sample {num_samples}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # 计算 PPL
        avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
        ppl = np.exp(avg_loss)
        
        total_transfer_bytes = total_stage1_bytes + total_stage2_bytes
        
        return {
            "group_size": group_size,
            "k": k,
            "ppl": ppl,
            "stage1_bytes": total_stage1_bytes,
            "stage2_bytes": total_stage2_bytes,
            "total_transfer_bytes": total_transfer_bytes,
            "stage1_readable": self._bytes_to_readable(total_stage1_bytes),
            "stage2_readable": self._bytes_to_readable(total_stage2_bytes),
            "total_transfer_readable": self._bytes_to_readable(total_transfer_bytes),
            "num_samples": num_samples,
            "total_tokens": total_tokens,
        }
    
    def run_hyperparam_search(self, group_sizes, k_values):
        """
        运行超参数搜索
        Args:
            group_sizes: 分组大小列表
            k_values: 每组离群值数量列表
        """
        print(f"\n{'='*70}")
        print(f"Group TopK 超参数搜索")
        print(f"模型: {self.model_name}")
        print(f"分组大小: {group_sizes}")
        print(f"离群值数量 k: {k_values}")
        print(f"{'='*70}")
        
        all_results = {
            "model": self.model_name,
            "target_layers": self.target_layers,
            "group_sizes": group_sizes,
            "k_values": k_values,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "results": []
        }
        
        # 1. 测试 FP16 基线
        fp16_result = self.test_fp16_baseline()
        all_results["fp16_baseline"] = fp16_result
        print(f"\nFP16 基线: PPL={fp16_result['ppl']:.4f}, "
              f"传输量={fp16_result['total_transfer_readable']}")
        
        # 2. 遍历所有超参数组合
        for group_size in group_sizes:
            for k in k_values:
                # 确保 k 不超过 group_size
                if k > group_size:
                    print(f"跳过无效组合: group_size={group_size}, k={k} (k > group_size)")
                    continue
                
                result = self.test_hyperparam_combination(group_size, k)
                all_results["results"].append(result)
                
                # 计算压缩率
                compression_ratio = fp16_result["total_transfer_bytes"] / result["total_transfer_bytes"] \
                    if result["total_transfer_bytes"] > 0 else 0
                result["compression_ratio"] = compression_ratio
                
                print(f"  group_size={group_size}, k={k}: "
                      f"PPL={result['ppl']:.4f}, "
                      f"传输量={result['total_transfer_readable']}, "
                      f"压缩率={compression_ratio:.2f}x")
        
        return all_results
    
    def print_results(self, all_results):
        """打印结果表格"""
        print(f"\n{'='*80}")
        print(f"超参数搜索结果汇总")
        print(f"{'='*80}")
        
        # FP16 基线
        fp16 = all_results["fp16_baseline"]
        print(f"\n【基线】FP16 (无量化)")
        print(f"  PPL: {fp16['ppl']:.4f}")
        print(f"  总传输量: {fp16['total_transfer_readable']}")
        print(f"  样本数: {fp16['num_samples']}")
        
        # 超参数搜索结果表格
        print(f"\n【表1】超参数组合结果 (第一跳: INT8混合精度, 第二跳: INT4 AffDelta Mix Group TopK)")
        
        table_data = [
            ["group_size", "k", "PPL", "PPL增量", "Stage1传输", "Stage2传输", "总传输", "压缩率", "传输节省"]
        ]
        
        for result in all_results["results"]:
            ppl_delta = result["ppl"] - fp16["ppl"]
            transfer_saving = (1 - result["total_transfer_bytes"] / fp16["total_transfer_bytes"]) * 100 \
                if fp16["total_transfer_bytes"] > 0 else 0
            
            table_data.append([
                result["group_size"],
                result["k"],
                f"{result['ppl']:.4f}",
                f"+{ppl_delta:.4f}" if ppl_delta >= 0 else f"{ppl_delta:.4f}",
                result["stage1_readable"],
                result["stage2_readable"],
                result["total_transfer_readable"],
                f"{result.get('compression_ratio', 0):.2f}x",
                f"{transfer_saving:.1f}%"
            ])
        
        print(tabulate(table_data, headers="firstrow", tablefmt="grid"))
        
        # 找出最优组合
        if all_results["results"]:
            # 按 PPL 排序
            sorted_by_ppl = sorted(all_results["results"], key=lambda x: x["ppl"])
            best_ppl = sorted_by_ppl[0]
            
            # 按压缩率排序（在 PPL 增量 < 0.5 的情况下）
            valid_results = [r for r in all_results["results"] 
                           if r["ppl"] - fp16["ppl"] < 0.5]
            if valid_results:
                sorted_by_compression = sorted(valid_results, 
                                              key=lambda x: x.get("compression_ratio", 0), 
                                              reverse=True)
                best_compression = sorted_by_compression[0]
            else:
                best_compression = best_ppl
            
            print(f"\n【最优组合推荐】")
            print(f"  最低 PPL: group_size={best_ppl['group_size']}, k={best_ppl['k']}, "
                  f"PPL={best_ppl['ppl']:.4f}")
            print(f"  最高压缩率 (PPL增量<0.5): group_size={best_compression['group_size']}, "
                  f"k={best_compression['k']}, 压缩率={best_compression.get('compression_ratio', 0):.2f}x")
    
    def save_results(self, all_results, output_dir="./output/hyperparam_search"):
        """保存结果到文件"""
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"{output_dir}/group_topk_search_{self.model_name}_{datetime.now().strftime('%m-%d_%H%M')}.json"
        
        # 转换 numpy 类型为 Python 原生类型
        def convert_to_serializable(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(v) for v in obj]
            return obj
        
        serializable_results = convert_to_serializable(all_results)
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n结果已保存到: {filename}")
        return filename


def main():
    parser = argparse.ArgumentParser(description="Group TopK 超参数搜索")
    parser.add_argument("--group_sizes", type=str, default=",".join(map(str, DEFAULT_GROUP_SIZES)),
                       help="分组大小列表，逗号分隔")
    parser.add_argument("--k_values", type=str, default=",".join(map(str, DEFAULT_K_VALUES)),
                       help="每组离群值数量列表，逗号分隔")
    parser.add_argument("--seq_len", type=int, default=SEQ_LEN,
                       help="序列长度")
    
    args = parser.parse_args()
    
    # 解析参数
    group_sizes = [int(x) for x in args.group_sizes.split(",")]
    k_values = [int(x) for x in args.k_values.split(",")]
    
    print(f"="*70)
    print(f"Group TopK 超参数搜索测试")
    print(f"模型: {CONFIG['model_path']}")
    print(f"数据集: {CONFIG['wiki_path']}")
    print(f"目标层: {CONFIG['target_layers']}")
    print(f"seq_len: {args.seq_len}")
    print(f"搜索空间:")
    print(f"  - group_sizes: {group_sizes}")
    print(f"  - k_values: {k_values}")
    print(f"="*70)
    
    # 初始化引擎
    print("\n>>> 加载模型...")
    engine = BaseEngineMulti(CONFIG["model_path"], model_type=CONFIG["model_type"])
    engine.target_layer1 = CONFIG["target_layers"][0]
    engine.target_layer2 = CONFIG["target_layers"][1]
    
    # 初始化数据加载器
    print(">>> 加载数据集...")
    loader = WikitextLoader(
        engine.tokenizer,
        file_path=CONFIG["wiki_path"],
        seq_len=args.seq_len,
        model=CONFIG["model_type"]
    )
    
    # 创建搜索器并运行
    searcher = HyperparamSearcher(
        engine=engine,
        loader=loader,
        target_layers=CONFIG["target_layers"],
        model_name=CONFIG["model_type"]
    )
    
    # 运行超参数搜索
    results = searcher.run_hyperparam_search(group_sizes, k_values)
    
    # 打印和保存结果
    searcher.print_results(results)
    searcher.save_results(results)
    
    print("\n超参数搜索完成!")


if __name__ == "__main__":
    main()
