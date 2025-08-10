import torch
from transformers import AutoTokenizer
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TokenizerViewer:
    """Tokenizer查看器工具"""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
    def view_tokens(self, text: str) -> List[Dict[str, Any]]:
        tokens = self.tokenizer.tokenize(text)
        token_ids = self.tokenizer.encode(text)
        
        results = []
        for i, (token, token_id) in enumerate(zip(tokens, token_ids[1:-1])):
            results.append({
                "index": i,
                "token": token,
                "token_id": token_id,
                "start": text.find(token) if token in text else -1
            })
            
        return results
        
    def analyze_vocabulary(self) -> Dict[str, Any]:
        vocab = self.tokenizer.get_vocab()
        total_tokens = len(vocab)
        token_lengths = [len(token) for token in vocab.keys()]
        avg_length = sum(token_lengths) / len(token_lengths)
        special_tokens = [token for token in vocab.keys() if token.startswith('<') and token.endswith('>')]
        
        return {
            "total_tokens": total_tokens,
            "average_token_length": avg_length,
            "special_tokens": special_tokens,
            "special_token_count": len(special_tokens)
        }
        
    def visualize_tokenization(self, text: str, save_path: str = None):
        tokens = self.tokenizer.tokenize(text)
        token_ids = self.tokenizer.encode(text)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        ax1.set_title("Tokenization Results")
        ax1.set_xlabel("Token Index")
        ax1.set_ylabel("Token")
        
        for i, token in enumerate(tokens):
            ax1.text(i, 0, token, ha='center', va='center', 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
            
        ax1.set_xlim(-1, len(tokens))
        ax1.set_ylim(-0.5, 0.5)
        ax1.set_yticks([])
        
        ax2.set_title("Token IDs")
        ax2.set_xlabel("Token Index")
        ax2.set_ylabel("Token ID")
        
        ax2.plot(range(len(token_ids)), token_ids, 'o-', color='red')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"可视化结果已保存到 {save_path}")
        else:
            plt.show()
            
    def compare_tokenizers(self, texts: List[str], tokenizer_names: List[str]) -> Dict[str, Any]:
        results = {}
        
        for tokenizer_name in tokenizer_names:
            try:
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
                tokenizer_results = []
                
                for text in texts:
                    tokens = tokenizer.tokenize(text)
                    token_count = len(tokens)
                    tokenizer_results.append({
                        "text": text,
                        "tokens": tokens,
                        "token_count": token_count
                    })
                    
                results[tokenizer_name] = tokenizer_results
                
            except Exception as e:
                logger.error(f"加载tokenizer {tokenizer_name} 失败: {e}")
                results[tokenizer_name] = None
                
        return results
