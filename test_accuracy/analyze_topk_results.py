"""
Group Top-K 超参数搜索结果分析和可视化脚本
"""
import json
import os
import glob
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 支持中文
matplotlib.rcParams['axes.unicode_minus'] = False
import numpy as np
from tabulate import tabulate


def load_results(result_dir="./output/topk_sweep"):
    """加载所有测试结果"""
    results = {}
    json_files = glob.glob(os.path.join(result_dir, "*.json"))
    
    for file_path in json_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            model = data.get('model', 'unknown')
            results[model] = data
            print(f"Loaded results for {model} from {file_path}")
    
    return results


def parse_size_to_kb(size_str):
    """将大小字符串解析为 KB"""
    if isinstance(size_str, (int, float)):
        return size_str
    if 'MB' in size_str:
        return float(size_str.replace(' MB', '')) * 1024
    elif 'KB' in size_str:
        return float(size_str.replace(' KB', ''))
    elif 'B' in size_str:
        return float(size_str.replace(' B', '')) / 1024
    return 0


def generate_comparison_table(results):
    """生成对比表格"""
    print("\n" + "="*120)
    print("Group Top-K 超参数对比表")
    print("="*120)
    
    for model, data in results.items():
        print(f"\n>>> {model.upper()} 模型结果")
        print("-"*100)
        
        headers = ["k值", "PPL", "传输大小", "传输大小(KB)", "离群提取(ms)", "量化(ms)", "反量化(ms)", "总时间(ms)", "Accuracy"]
        rows = []
        
        model_results = data.get('results', {})
        for k, result in sorted(model_results.items(), key=lambda x: int(x[0])):
            row = [int(k)]
            
            # PPL
            ppl = result.get('ppl')
            row.append(f"{ppl:.4f}" if ppl else 'N/A')
            
            # 传输大小
            size_str = result.get('transfer_size', 'N/A')
            row.append(size_str)
            row.append(f"{parse_size_to_kb(size_str):.2f}" if size_str != 'N/A' else 'N/A')
            
            # 时间
            timing = result.get('timing', {})
            row.append(f"{timing.get('outlier_extraction_ms', 0):.2f}" if timing else 'N/A')
            row.append(f"{timing.get('quantization_ms', 0):.2f}" if timing else 'N/A')
            row.append(f"{timing.get('dequantization_ms', 0):.2f}" if timing else 'N/A')
            row.append(f"{timing.get('total_ms', 0):.2f}" if timing else 'N/A')
            
            # Accuracy
            acc = result.get('accuracy')
            row.append(f"{acc:.4f}" if acc else 'N/A')
            
            rows.append(row)
        
        print(tabulate(rows, headers=headers, tablefmt="grid"))


def plot_ppl_vs_k(results, save_path="./output/topk_sweep/ppl_vs_k.png"):
    """绘制 PPL vs k 值曲线"""
    plt.figure(figsize=(10, 6))
    
    for model, data in results.items():
        model_results = data.get('results', {})
        k_values = []
        ppl_values = []
        
        for k, result in sorted(model_results.items(), key=lambda x: int(x[0])):
            if result.get('ppl'):
                k_values.append(int(k))
                ppl_values.append(result['ppl'])
        
        if k_values:
            plt.plot(k_values, ppl_values, 'o-', label=model, linewidth=2, markersize=8)
    
    plt.xlabel('k 值 (每个 group 内的 top-k)', fontsize=12)
    plt.ylabel('困惑度 (PPL)', fontsize=12)
    plt.title('Group Top-K: PPL vs k 值', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"PPL vs k 图表已保存至 {save_path}")
    plt.close()


def plot_size_vs_k(results, save_path="./output/topk_sweep/size_vs_k.png"):
    """绘制传输大小 vs k 值曲线"""
    plt.figure(figsize=(10, 6))
    
    for model, data in results.items():
        model_results = data.get('results', {})
        k_values = []
        size_values = []
        
        for k, result in sorted(model_results.items(), key=lambda x: int(x[0])):
            size_str = result.get('transfer_size')
            if size_str:
                k_values.append(int(k))
                size_values.append(parse_size_to_kb(size_str))
        
        if k_values:
            plt.plot(k_values, size_values, 's-', label=model, linewidth=2, markersize=8)
    
    plt.xlabel('k 值 (每个 group 内的 top-k)', fontsize=12)
    plt.ylabel('传输大小 (KB)', fontsize=12)
    plt.title('Group Top-K: 传输大小 vs k 值', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"传输大小 vs k 图表已保存至 {save_path}")
    plt.close()


def plot_timing_vs_k(results, save_path="./output/topk_sweep/timing_vs_k.png"):
    """绘制计算时间 vs k 值曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for model, data in results.items():
        model_results = data.get('results', {})
        k_values = []
        outlier_times = []
        quant_times = []
        dequant_times = []
        total_times = []
        
        for k, result in sorted(model_results.items(), key=lambda x: int(x[0])):
            timing = result.get('timing', {})
            if timing:
                k_values.append(int(k))
                outlier_times.append(timing.get('outlier_extraction_ms', 0))
                quant_times.append(timing.get('quantization_ms', 0))
                dequant_times.append(timing.get('dequantization_ms', 0))
                total_times.append(timing.get('total_ms', 0))
        
        if k_values:
            # 左图：各阶段时间
            ax1 = axes[0]
            ax1.plot(k_values, outlier_times, 'o--', label=f'{model}-离群提取', alpha=0.7)
            ax1.plot(k_values, quant_times, 's--', label=f'{model}-量化', alpha=0.7)
            ax1.plot(k_values, dequant_times, '^--', label=f'{model}-反量化', alpha=0.7)
            
            # 右图：总时间
            ax2 = axes[1]
            ax2.plot(k_values, total_times, 'D-', label=model, linewidth=2, markersize=8)
    
    axes[0].set_xlabel('k 值', fontsize=12)
    axes[0].set_ylabel('时间 (ms)', fontsize=12)
    axes[0].set_title('各阶段计算时间 vs k 值', fontsize=14)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('k 值', fontsize=12)
    axes[1].set_ylabel('总时间 (ms)', fontsize=12)
    axes[1].set_title('总计算时间 vs k 值', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"计算时间 vs k 图表已保存至 {save_path}")
    plt.close()


def plot_accuracy_vs_k(results, save_path="./output/topk_sweep/accuracy_vs_k.png"):
    """绘制 Accuracy vs k 值曲线"""
    plt.figure(figsize=(10, 6))
    
    has_data = False
    for model, data in results.items():
        model_results = data.get('results', {})
        k_values = []
        acc_values = []
        
        for k, result in sorted(model_results.items(), key=lambda x: int(x[0])):
            if result.get('accuracy') is not None:
                k_values.append(int(k))
                acc_values.append(result['accuracy'])
        
        if k_values:
            has_data = True
            plt.plot(k_values, acc_values, 'o-', label=model, linewidth=2, markersize=8)
    
    if has_data:
        plt.xlabel('k 值 (每个 group 内的 top-k)', fontsize=12)
        plt.ylabel('准确率 (Accuracy)', fontsize=12)
        plt.title('Group Top-K: Accuracy vs k 值', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.0)
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Accuracy vs k 图表已保存至 {save_path}")
    else:
        print("No accuracy data to plot.")
    
    plt.close()


def plot_tradeoff(results, save_path="./output/topk_sweep/tradeoff.png"):
    """绘制 PPL-Size-Time 权衡图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for model, data in results.items():
        model_results = data.get('results', {})
        ppl_values = []
        size_values = []
        time_values = []
        k_labels = []
        
        for k, result in sorted(model_results.items(), key=lambda x: int(x[0])):
            ppl = result.get('ppl')
            size_str = result.get('transfer_size')
            timing = result.get('timing', {})
            
            if ppl and size_str and timing:
                ppl_values.append(ppl)
                size_values.append(parse_size_to_kb(size_str))
                time_values.append(timing.get('total_ms', 0))
                k_labels.append(int(k))
        
        if ppl_values:
            # 左图：PPL vs Size
            ax1 = axes[0]
            scatter1 = ax1.scatter(size_values, ppl_values, s=100, alpha=0.7, label=model)
            for i, k in enumerate(k_labels):
                ax1.annotate(f'k={k}', (size_values[i], ppl_values[i]), 
                           textcoords="offset points", xytext=(5, 5), fontsize=8)
            
            # 右图：PPL vs Time
            ax2 = axes[1]
            scatter2 = ax2.scatter(time_values, ppl_values, s=100, alpha=0.7, label=model)
            for i, k in enumerate(k_labels):
                ax2.annotate(f'k={k}', (time_values[i], ppl_values[i]), 
                           textcoords="offset points", xytext=(5, 5), fontsize=8)
    
    axes[0].set_xlabel('传输大小 (KB)', fontsize=12)
    axes[0].set_ylabel('困惑度 (PPL)', fontsize=12)
    axes[0].set_title('PPL vs 传输大小权衡', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('计算时间 (ms)', fontsize=12)
    axes[1].set_ylabel('困惑度 (PPL)', fontsize=12)
    axes[1].set_title('PPL vs 计算时间权衡', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"权衡图已保存至 {save_path}")
    plt.close()


def find_optimal_k(results):
    """
    根据不同标准找到最优的 k 值
    """
    print("\n" + "="*80)
    print("最优 k 值分析")
    print("="*80)
    
    for model, data in results.items():
        print(f"\n>>> {model.upper()} 模型")
        print("-"*60)
        
        model_results = data.get('results', {})
        
        # 提取数据
        k_data = []
        for k, result in model_results.items():
            k_int = int(k)
            ppl = result.get('ppl')
            size_str = result.get('transfer_size')
            timing = result.get('timing', {})
            acc = result.get('accuracy')
            
            size_kb = parse_size_to_kb(size_str) if size_str else None
            total_ms = timing.get('total_ms') if timing else None
            
            k_data.append({
                'k': k_int,
                'ppl': ppl,
                'size_kb': size_kb,
                'total_ms': total_ms,
                'accuracy': acc
            })
        
        # 按不同标准排序
        if any(d['ppl'] for d in k_data):
            sorted_by_ppl = sorted([d for d in k_data if d['ppl']], key=lambda x: x['ppl'])
            print(f"  最低 PPL:        k = {sorted_by_ppl[0]['k']} (PPL = {sorted_by_ppl[0]['ppl']:.4f})")
        
        if any(d['size_kb'] for d in k_data):
            sorted_by_size = sorted([d for d in k_data if d['size_kb']], key=lambda x: x['size_kb'])
            print(f"  最小传输大小:    k = {sorted_by_size[0]['k']} (Size = {sorted_by_size[0]['size_kb']:.2f} KB)")
        
        if any(d['total_ms'] for d in k_data):
            sorted_by_time = sorted([d for d in k_data if d['total_ms']], key=lambda x: x['total_ms'])
            print(f"  最短计算时间:    k = {sorted_by_time[0]['k']} (Time = {sorted_by_time[0]['total_ms']:.2f} ms)")
        
        if any(d['accuracy'] for d in k_data):
            sorted_by_acc = sorted([d for d in k_data if d['accuracy']], key=lambda x: -x['accuracy'])
            print(f"  最高 Accuracy:   k = {sorted_by_acc[0]['k']} (Acc = {sorted_by_acc[0]['accuracy']:.4f})")
        
        # 综合评分（归一化后加权）
        print("\n  综合推荐 (PPL权重0.4, Size权重0.3, Time权重0.3):")
        valid_data = [d for d in k_data if d['ppl'] and d['size_kb'] and d['total_ms']]
        if valid_data:
            # 归一化
            ppl_min = min(d['ppl'] for d in valid_data)
            ppl_max = max(d['ppl'] for d in valid_data)
            size_min = min(d['size_kb'] for d in valid_data)
            size_max = max(d['size_kb'] for d in valid_data)
            time_min = min(d['total_ms'] for d in valid_data)
            time_max = max(d['total_ms'] for d in valid_data)
            
            for d in valid_data:
                # 归一化（越小越好，所以反转）
                ppl_score = 1 - (d['ppl'] - ppl_min) / (ppl_max - ppl_min + 1e-6)
                size_score = 1 - (d['size_kb'] - size_min) / (size_max - size_min + 1e-6)
                time_score = 1 - (d['total_ms'] - time_min) / (time_max - time_min + 1e-6)
                
                d['composite_score'] = 0.4 * ppl_score + 0.3 * size_score + 0.3 * time_score
            
            sorted_by_composite = sorted(valid_data, key=lambda x: -x['composite_score'])
            best = sorted_by_composite[0]
            print(f"    推荐 k = {best['k']} (综合得分: {best['composite_score']:.4f})")
            print(f"      - PPL: {best['ppl']:.4f}")
            print(f"      - Size: {best['size_kb']:.2f} KB")
            print(f"      - Time: {best['total_ms']:.2f} ms")


def export_to_latex(results, save_path="./output/topk_sweep/results_table.tex"):
    """导出为 LaTeX 表格"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    latex_content = r"""
\begin{table}[htbp]
\centering
\caption{Group Top-K 超参数 k 值实验结果}
\label{tab:topk_results}
\begin{tabular}{c|cccc|cccc}
\hline
\multirow{2}{*}{k} & \multicolumn{4}{c|}{GLM4} & \multicolumn{4}{c}{Qwen-MoE} \\
\cline{2-9}
& PPL & Size(KB) & Time(ms) & Acc & PPL & Size(KB) & Time(ms) & Acc \\
\hline
"""
    
    # 收集所有 k 值
    all_k = set()
    for model, data in results.items():
        all_k.update(int(k) for k in data.get('results', {}).keys())
    
    for k in sorted(all_k):
        row = [str(k)]
        
        for model in ['glm4', 'qwen_moe']:
            if model in results:
                result = results[model].get('results', {}).get(str(k), {})
                ppl = result.get('ppl')
                size_str = result.get('transfer_size')
                timing = result.get('timing', {})
                acc = result.get('accuracy')
                
                row.append(f"{ppl:.2f}" if ppl else '-')
                row.append(f"{parse_size_to_kb(size_str):.1f}" if size_str else '-')
                row.append(f"{timing.get('total_ms', 0):.1f}" if timing else '-')
                row.append(f"{acc:.3f}" if acc else '-')
            else:
                row.extend(['-', '-', '-', '-'])
        
        latex_content += " & ".join(row) + r" \\" + "\n"
    
    latex_content += r"""
\hline
\end{tabular}
\end{table}
"""
    
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(latex_content)
    
    print(f"LaTeX 表格已保存至 {save_path}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze Group Top-K sweep results")
    parser.add_argument("--result_dir", type=str, default="./output/topk_sweep",
                        help="结果文件目录")
    parser.add_argument("--no_plot", action="store_true",
                        help="不生成图表")
    
    args = parser.parse_args()
    
    # 加载结果
    results = load_results(args.result_dir)
    
    if not results:
        print("No results found. Please run test_topk_sweep.py first.")
        return
    
    # 生成对比表格
    generate_comparison_table(results)
    
    # 找到最优 k 值
    find_optimal_k(results)
    
    # 生成图表
    if not args.no_plot:
        plot_ppl_vs_k(results)
        plot_size_vs_k(results)
        plot_timing_vs_k(results)
        plot_accuracy_vs_k(results)
        plot_tradeoff(results)
    
    # 导出 LaTeX 表格
    export_to_latex(results)
    
    print("\nAnalysis completed!")


if __name__ == "__main__":
    main()
