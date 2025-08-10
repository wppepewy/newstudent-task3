import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class PointWiseModel(nn.Module):
    """PointWise文本匹配模型（单塔）"""
    
    def __init__(self, model_name="bert-base-chinese"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 2)
        
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits

class DSSMModel(nn.Module):
    """DSSM文本匹配模型（双塔）"""
    
    def __init__(self, model_name="bert-base-chinese", hidden_size=768):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.fc1 = nn.Linear(hidden_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        
    def encode(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        x = F.relu(self.fc1(pooled_output))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return F.normalize(x, p=2, dim=1)
        
    def forward(self, input_ids1, attention_mask1, input_ids2, attention_mask2):
        embedding1 = self.encode(input_ids1, attention_mask1)
        embedding2 = self.encode(input_ids2, attention_mask2)
        similarity = F.cosine_similarity(embedding1, embedding2)
        return similarity

class SentenceBertModel(nn.Module):
    """Sentence Bert文本匹配模型（双塔）"""
    
    def __init__(self, model_name="bert-base-chinese"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        
    def encode(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # 使用mean pooling
        attention_mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(outputs.last_hidden_state * attention_mask_expanded, 1)
        sum_mask = torch.clamp(attention_mask_expanded.sum(1), min=1e-9)
        mean_embeddings = sum_embeddings / sum_mask
        return mean_embeddings
        
    def forward(self, input_ids1, attention_mask1, input_ids2, attention_mask2):
        embedding1 = self.encode(input_ids1, attention_mask1)
        embedding2 = self.encode(input_ids2, attention_mask2)
        similarity = F.cosine_similarity(embedding1, embedding2)
        return similarity

class SimCSEModel(nn.Module):
    """SimCSE文本匹配模型（对比学习）"""
    
    def __init__(self, model_name="bert-base-chinese", temperature=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.temperature = temperature
        
    def encode(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # 使用mean pooling
        attention_mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(outputs.last_hidden_state * attention_mask_expanded, 1)
        sum_mask = torch.clamp(attention_mask_expanded.sum(1), min=1e-9)
        mean_embeddings = sum_embeddings / sum_mask
        return F.normalize(mean_embeddings, p=2, dim=1)
        
    def forward(self, input_ids1, attention_mask1, input_ids2, attention_mask2):
        embedding1 = self.encode(input_ids1, attention_mask1)
        embedding2 = self.encode(input_ids2, attention_mask2)
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(embedding1, embedding2.T) / self.temperature
        
        # 对比学习损失
        labels = torch.arange(embedding1.size(0)).to(embedding1.device)
        loss = F.cross_entropy(similarity_matrix, labels)
        
        return loss
