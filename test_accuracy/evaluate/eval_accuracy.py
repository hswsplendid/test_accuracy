import json
import os
import numpy as np
import pandas as pd

# ================= 1. 定义计算函数 =================

def compute_accuracy(predictions, ground_truths):
    """
    计算accuracy: 正确预测的样本数 / 总样本数
    
    Args:
        predictions: 预测结果列表 (bool值)
        ground_truths: 实际标签列表 (未使用，因为predictions已经是bool)
    
    Returns:
        accuracy: float, 准确率
    """
    if len(predictions) == 0:
        return 0.0
    return sum(predictions) / len(predictions)

# ================= 2. 文件处理逻辑 =================

def format_filename(filename):
    """ 去掉后缀，并截掉最后两段（日期和时间） """
    name_no_ext = os.path.splitext(filename)[0]
    parts = name_no_ext.rsplit('_', 2)
    return parts[0]

def evaluate_single_file(file_path):
    """
    评估单个文件的accuracy
    
    文件格式：每行一个JSON，包含 'hit' 字段(bool值)
    """
    hits = []
    valid_samples = 0
    
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): 
                    continue
                try:
                    data = json.loads(line)
                    if 'hit' not in data:
                        continue
                    
                    hit = data['hit']
                    hits.append(hit)
                    valid_samples += 1
                except json.JSONDecodeError:
                    continue
        
        if valid_samples == 0:
            return None

        raw_name = os.path.basename(file_path)
        clean_name = format_filename(raw_name)
        accuracy = compute_accuracy(hits, None)

        return {
            "Test": clean_name,
            "Samples": valid_samples,
            "Accuracy": round(accuracy * 100, 2),
            "Hits": sum(hits)
        }

    except Exception as e:
        print(f"[Error] Failed to read {file_path}: {e}")
        return None

# ================= 3. 批量处理逻辑 =================

def print_pretty_table(df):
    """美化打印DataFrame"""
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)
    print("\n" + "="*80)
    print(df.to_string(index=False))
    print("="*80 + "\n")

def evaluate_directory(directory_path):
    """
    批量评估目录下所有JSON文件
    
    Args:
        directory_path: 包含结果文件的目录
    """
    if not os.path.isdir(directory_path):
        print(f"[Error] Directory not found: {directory_path}")
        return
    
    results = []
    json_files = [f for f in os.listdir(directory_path) if f.endswith('.json')]
    
    if not json_files:
        print(f"[Warning] No JSON files found in {directory_path}")
        return
    
    print(f"[Info] Found {len(json_files)} JSON files")
    
    for filename in sorted(json_files):
        file_path = os.path.join(directory_path, filename)
        result = evaluate_single_file(file_path)
        if result:
            results.append(result)
    
    if results:
        df = pd.DataFrame(results)
        print_pretty_table(df)
        
        # 保存结果
        output_file = os.path.join(directory_path, "accuracy_summary.csv")
        df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"[Info] Summary saved to: {output_file}")
    else:
        print("[Warning] No valid results found")

# ================= 4. 主函数 =================

def main():
    """
    主函数 - 评估指定目录下的accuracy结果
    """
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python eval_accuracy.py <directory_path>")
        print("Example: python eval_accuracy.py ./output/accuracy/longchat/")
        return
    
    directory_path = sys.argv[1]
    evaluate_directory(directory_path)

if __name__ == "__main__":
    main()
