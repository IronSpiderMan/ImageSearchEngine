import torch
from PIL import Image
from transformers import AutoProcessor, SiglipModel

class FeatureExtractor:
    def __init__(self, model_id="google/siglip-base-patch16-224"):
        # 加载更先进的 SigLIP 模型，相比 CLIP 具有更优的检索性能
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SiglipModel.from_pretrained(model_id).to(self.device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model_id = model_id
    
    def extract_image_feature(self, image):
        """提取图像特征"""
        try:
            # 预处理图像
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            
            # 提取特征
            with torch.no_grad():
                # SigLIP 提取图像特征
                image_features = self.model.get_image_features(**inputs)
                # 确保获取的是 Tensor
                if not isinstance(image_features, torch.Tensor):
                    image_features = image_features[0] if isinstance(image_features, (list, tuple)) else image_features.pooler_output
            
            # 归一化并转换为numpy数组
            image_features = image_features / torch.norm(image_features, dim=-1, keepdim=True)
            return image_features.cpu().numpy().flatten()
        except Exception as e:
            print(f"Error in extract_image_feature: {type(e).__name__}: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def extract_text_feature(self, text):
        """提取文本特征"""
        try:
            # 预处理文本
            inputs = self.processor(text=[text], padding="max_length", return_tensors="pt").to(self.device)
            
            # 提取特征
            with torch.no_grad():
                # SigLIP 提取文本特征
                text_features = self.model.get_text_features(**inputs)
                # 确保获取的是 Tensor
                if not isinstance(text_features, torch.Tensor):
                    text_features = text_features[0] if isinstance(text_features, (list, tuple)) else text_features.pooler_output
            
            # 归一化并转换为numpy数组
            text_features = text_features / torch.norm(text_features, dim=-1, keepdim=True)
            return text_features.cpu().numpy().flatten()
        except Exception as e:
            print(f"Error in extract_text_feature: {type(e).__name__}: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
