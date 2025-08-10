import torch
from transformers import AutoTokenizer, AutoModel
import logging
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ZeroShotClassifier:
    """Zero-shot文本分类器"""
    
    def __init__(self, model_name="THUDM/chatglm-6b"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
    def _build_prompt(self, text: str, classes: List[str]) -> str:
        classes_str = "、".join(classes)
        prompt = f"""请对以下文本进行分类，类别包括：{classes_str}

文本：{text}

请从以上类别中选择最合适的一个，只回答类别名称："""
        
        return prompt
        
    def classify(self, text: str, classes: List[str]) -> Dict[str, Any]:
        prompt = self._build_prompt(text, classes)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=512,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        result = self._extract_classification(response, classes)
        
        return {
            "text": text,
            "classes": classes,
            "prediction": result,
            "response": response
        }
        
    def _extract_classification(self, response: str, classes: List[str]) -> str:
        for class_name in classes:
            if class_name in response:
                return class_name
                
        return classes[0] if classes else "未知"
        
    def batch_classify(self, texts: List[str], classes: List[str]) -> List[Dict[str, Any]]:
        results = []
        for text in texts:
            result = self.classify(text, classes)
            results.append(result)
            
        return results
