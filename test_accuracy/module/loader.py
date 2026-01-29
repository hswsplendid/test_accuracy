from transformers import AutoTokenizer
from datasets import load_dataset
import torch
import json

class WikitextLoader:
    def __init__(self, tokenizer, file_path=None, seq_len=512, split="test", model="qwen", device=None):
        """
        Wikitext数据集加载器
        
        Args:
            tokenizer: 分词器
            file_path: 本地文件路径（如果提供则从本地加载）
            seq_len: 序列长度
            split: 数据集分割
            model: 模型类型（用于特殊处理，如"glm"）
            device: 设备（可选）
        """
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.device = device
        self.model_type = model
        
        # 加载数据集
        if file_path and file_path.endswith(".parquet"):
            dataset_dict = load_dataset("parquet", data_files={split: file_path})
            self.dataset = dataset_dict[split]
        elif file_path and file_path.endswith(".txt"):
            dataset_dict = load_dataset("text", data_files={split: file_path})
            self.dataset = dataset_dict[split]
        else:
            self.dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)

        # 根据模型类型处理数据
        if model == "glm":
            self._prepare_glm_data()
        else:
            self._prepare_standard_data()

    def _prepare_glm_data(self):
        """为GLM模型准备数据（添加特殊token）"""
        print(f"[Data] Joining all text lines for GLM...")
        self.full_text = "\n\n".join([text for text in self.dataset["text"] if text.strip()])
        
        print(f"[Data] Tokenizing full text to get input_ids...")
        with torch.no_grad():
            full_inputs = self.tokenizer(self.full_text, add_special_tokens=False, return_tensors="pt")
            self.input_ids = full_inputs.input_ids
        
        if self.device:
            self.input_ids = self.input_ids.to(self.device)
        
        self.total_tokens = self.input_ids.size(1)
        print(f"[Data] Ready. Total tokens: {self.total_tokens}")

    def _prepare_standard_data(self):
        """为标准模型准备数据"""
        all_ids = []
        for text in self.dataset["text"]:
            if text.strip():
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                all_ids.extend(ids)
        
        self.input_ids = torch.tensor(all_ids, dtype=torch.long).unsqueeze(0)
        self.total_tokens = self.input_ids.size(1)
        
        if self.device:
            self.input_ids = self.input_ids.to(self.device)
        
        print(f"[Data] Ready. Total tokens: {self.total_tokens}")

    def get_batches(self):
        """
        生成器：按 seq_len 产出 input_ids
        
        对于GLM模型，会重新编码以添加特殊token
        """
        if self.model_type == "glm":
            effective_len = self.seq_len - 2  # GLM需要2个前缀token
            num_batches = self.total_tokens // effective_len
            
            for i in range(num_batches):
                start = i * effective_len
                end = start + effective_len
                
                chunk_ids = self.input_ids[0, start:end].tolist()
                text_chunk = self.tokenizer.decode(chunk_ids, skip_special_tokens=True)
                
                final_inputs = self.tokenizer(
                    text_chunk, 
                    add_special_tokens=True, 
                    return_tensors="pt"
                )
                
                if self.device:
                    final_inputs = final_inputs.to(self.device)
                    
                yield final_inputs.input_ids
        else:
            num_batches = self.total_tokens // self.seq_len
            
            for i in range(num_batches):
                start = i * self.seq_len
                end = start + self.seq_len
                yield self.input_ids[:, start:end]

class TriviaQALoader:
    def __init__(self, tokenizer, file_path, use_context=False, max_samples=None, model="qwen"):
        """
        TriviaQA数据集加载器
        
        Args:
            tokenizer: 分词器
            file_path: 本地parquet文件路径
            use_context: 是否在Prompt中加入维基百科上下文
            max_samples: 仅加载前N条数据
        """
        self.tokenizer = tokenizer
        self.use_context = use_context
        self.model=model

        print(f"[Data] Loading local file: {file_path}")
        
        self.dataset = load_dataset(
            "parquet", 
            data_files={"validation": file_path}, 
            split="validation"
        )
        
        if max_samples:
            print(f"[Data] Truncating to {max_samples} samples.")
            self.dataset = self.dataset.select(range(max_samples))
            
        print(f"[Data] Ready. Total samples loaded: {len(self.dataset)}")

    def _format_prompt(self, question, context=""):
        """
        构造Prompt格式
        """
        if self.use_context and context:
            return f"Read the following context and answer the question.Give only the final answer.Do not include any explanation, background, or additional text.\nContext: {context}\n\nQuestion: {question}\nAnswer:"
        else:
            return f"Please answer the following question.Give only the final answer.Do not include any explanation, background, or additional text.\nQuestion:{question}\nAnswer:"

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        for sample in self.dataset:
            question = sample['question']
            question_id = sample['question_id']
            
            ground_truths = sample['answer']['aliases']
            
            context_text = ""
            if self.use_context:
                if sample.get('entity_pages') and len(sample['entity_pages']['wiki_context']) > 0:
                    context_text = sample['entity_pages']['wiki_context'][0]
                    context_text = context_text[:8192] 

            prompt_text = self._format_prompt(question, context_text)
            
            if self.model == "glm":
                message = [
                    {"role":"user", "content": prompt_text}
                ]
                input_ids = self.tokenizer.apply_chat_template(message,
                                add_generation_prompt=True, 
                                return_tensors="pt")
            elif self.model == "qwen_moe":
                message = [
                    {"role": "user", "content": prompt_text}
                ]
                input_ids = self.tokenizer.apply_chat_template(message,
                                add_generation_prompt=True, 
                                enable_thinking=False,
                                return_tensors="pt")
            elif self.model == "llama":
                message = [
                    {"role":"user", "content": prompt_text}
                ]
                input_ids = self.tokenizer.apply_chat_template(message,
                                add_generation_prompt=True, 
                                return_tensors="pt")
            elif self.model == "phi":
                message = [
                    {"role":"user", "content": prompt_text}
                ]
                input_ids = self.tokenizer.apply_chat_template(message,
                                add_generation_prompt=True, 
                                return_tensors="pt")
            else:
                input_ids = self.tokenizer(prompt_text, return_tensors="pt").input_ids

            yield {
                "id": question_id,
                "input_ids": input_ids,
                "question": prompt_text,
                "ground_truths": ground_truths
            }

class LongChatLoader:
    def __init__(self, tokenizer, file_path, model="qwen", max_length=None):
        """
        LongChat数据集加载器（用于Accuracy测试）
        
        Args:
            tokenizer: 分词器
            file_path: JSONL文件路径
            model: 模型类型（用于特殊处理，如"glm", "qwen_moe", "llama"等）
            max_length: 最大输入token长度（不包括system/chat template开销），默认None表示不限制
        """
        self.tokenizer = tokenizer
        self.file_path = file_path
        self.model = model
        self.max_length = max_length
        self.samples = []
        
        print(f"[Data] Loading LongChat dataset: {file_path}")
        self._load_data()
        print(f"[Data] Ready. Total samples loaded: {len(self.samples)}")
    
    def _load_data(self):
        """加载JSONL数据"""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line.strip())
                    self.samples.append(data)
    
    def _format_prompt(self, input_text, question):
        """
        构造Prompt格式
        """
        if question and input_text:
            return f"{input_text}\n\nQuestion: {question}\nAnswer:"
        else:
            return input_text or question
    
    def __len__(self):
        return len(self.samples)
    
    def __iter__(self):
        for i, sample in enumerate(self.samples):
            # 提取字段
            input_text = sample.get('input', '') or sample.get('context', '')
            question = sample.get('question', '') or sample.get('input', '')
            ground_truth = sample.get('answer', '') or sample.get('ground_truth', '')
            sample_id = sample.get('id', f'sample_{i}')
            
            # 构造prompt
            prompt_text = self._format_prompt(input_text, question)
            
            # 根据模型类型处理input_ids
            if self.model == "glm":
                message = [
                    {"role": "user", "content": prompt_text}
                ]
                input_ids = self.tokenizer.apply_chat_template(
                    message,
                    add_generation_prompt=True, 
                    return_tensors="pt"
                )
            elif self.model == "qwen_moe":
                message = [
                    {"role": "user", "content": prompt_text}
                ]
                input_ids = self.tokenizer.apply_chat_template(
                    message,
                    add_generation_prompt=True, 
                    enable_thinking=False,
                    return_tensors="pt"
                )
            elif self.model == "llama":
                message = [
                    {"role": "user", "content": prompt_text}
                ]
                input_ids = self.tokenizer.apply_chat_template(
                    message,
                    add_generation_prompt=True, 
                    return_tensors="pt"
                )
            elif self.model == "phi":
                message = [
                    {"role": "user", "content": prompt_text}
                ]
                input_ids = self.tokenizer.apply_chat_template(
                    message,
                    add_generation_prompt=True, 
                    return_tensors="pt"
                )
            else:
                input_ids = self.tokenizer(prompt_text, return_tensors="pt").input_ids
            
            # 截断到最大长度（如果设置了max_length）
            if self.max_length is not None and input_ids.size(1) > self.max_length:
                input_ids = input_ids[:, :self.max_length]
                # 同时截断 prompt_text 以保持一致（按token重新解码）
                prompt_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=False)
            
            yield {
                "id": sample_id,
                "input_ids": input_ids,
                "prompt": prompt_text,
                "ground_truth": ground_truth
            }
