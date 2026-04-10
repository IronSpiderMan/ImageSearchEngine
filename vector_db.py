import faiss
import numpy as np
import os
import pickle
import uuid

class VectorDB:
    def __init__(self, db_path='vector_db', dim=768):
        self.db_path = db_path
        self.index_path = os.path.join(db_path, 'faiss_index.index')
        self.metadata_path = os.path.join(db_path, 'metadata.pkl')
        
        # 确保数据库目录存在
        if not os.path.exists(db_path):
            os.makedirs(db_path)
        
        # 特征维度（google/siglip-base-patch16-224 的特征维度是 768）
        self.dim = dim
        
        # 初始化FAISS索引
        if os.path.exists(self.index_path):
            # 加载现有索引
            self.index = faiss.read_index(self.index_path)
            # 自动校正维度
            self.dim = self.index.d
            with open(self.metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            # 确保现有元数据结构升级
            self._upgrade_metadata()
        else:
            # 创建新索引
            self.index = faiss.IndexFlatIP(self.dim)  # 使用内积相似度
            self.metadata = []  # 存储图像路径等元数据

    def clear(self):
        """清空数据库"""
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []
        self._save()
        print("Database cleared.")
    
    def _upgrade_metadata(self):
        """升级现有元数据结构，确保包含id和text_indexes字段"""
        for i, meta in enumerate(self.metadata):
            if isinstance(meta, str):
                # 旧格式：只有图片路径，升级为新格式
                self.metadata[i] = {
                    'id': str(uuid.uuid4()),
                    'image_path': str(meta).replace('\\', '/'),
                    'text_indexes': []
                }
            elif isinstance(meta, dict) and 'image_path' in meta:
                meta['image_path'] = str(meta['image_path']).replace('\\', '/')
    
    def add(self, vector, image_path, text_indexes=None):
        """添加向量到数据库，添加去重机制"""
        text_indexes = text_indexes or []
        image_path = str(image_path).replace('\\', '/')
        
        # 确保向量是2D数组并转换为 float32
        vector = np.array(vector).astype('float32').reshape(1, -1)
        
        # 1. 检查物理路径是否完全一致
        for existing_meta in self.metadata:
            if existing_meta['image_path'] == image_path:
                print(f"Image path already exists in database: {image_path}")
                return existing_meta['id'], True # 返回已存在图片的ID，标志为重复
        
        # 2. 检查内容相似度（语义去重）
        if self.index.ntotal > 0:
            distances, indices = self.index.search(vector, 1)
            # IndexFlatIP 返回的是内积，对于归一化向量即余弦相似度
            # 相似度 > 0.999 认为是同一张图
            if distances[0][0] > 0.999:
                idx = int(indices[0][0])
                if 0 <= idx < len(self.metadata):
                    existing_id = self.metadata[idx]['id']
                    print(f"Duplicate image content detected (similarity: {distances[0][0]:.4f}). Existing ID: {existing_id}")
                    return existing_id, True
        
        # 添加到索引
        self.index.add(vector)
        
        # 保存元数据
        image_id = str(uuid.uuid4())
        meta = {
            'id': image_id,
            'image_path': image_path,
            'text_indexes': text_indexes
        }
        self.metadata.append(meta)
        
        # 保存索引和元数据
        self._save()
        
        return image_id, False
    
    def search(self, vector, top_k=10):
        """搜索相似向量"""
        # 确保向量是2D数组
        vector = np.array(vector).reshape(1, -1)
        
        # 搜索
        distances, indices = self.index.search(vector, top_k)
        
        # 处理结果
        results = []
        for i in range(len(indices[0])):
            idx = int(indices[0][i])
            # FAISS 返回 -1 表示没有更多匹配项，或者当 top_k 超过索引总数时
            # 必须确保 0 <= idx < len(self.metadata)，否则 idx=-1 会指向元数据列表的最后一项
            if 0 <= idx < len(self.metadata):
                results.append({
                    'distance': float(distances[0][i]),
                    'metadata': self.metadata[idx]
                })
        
        return results
    
    def get_all_images(self):
        """获取所有图片的元数据"""
        return self.metadata
    
    def delete_image(self, image_id):
        """根据ID删除图片"""
        # 找到要删除的图片索引
        delete_idx = None
        for i, meta in enumerate(self.metadata):
            if meta['id'] == image_id:
                delete_idx = i
                break
        
        if delete_idx is None:
            print(f"Image not found: {image_id}")
            return False
        
        # 创建新索引和元数据列表
        new_index = faiss.IndexFlatIP(self.dim)
        new_metadata = []
        
        # 复制除了要删除的图片之外的所有数据
        for i, vector in enumerate(self.index.reconstruct_n(0, len(self.metadata))):
            if i != delete_idx:
                new_index.add(np.array(vector).reshape(1, -1))
                new_metadata.append(self.metadata[i])
        
        # 更新索引和元数据
        self.index = new_index
        self.metadata = new_metadata
        
        # 保存索引和元数据
        self._save()
        
        return True
    
    def update_image(self, image_id, text_indexes):
        """更新图片的文字索引"""
        # 找到要更新的图片
        for meta in self.metadata:
            if meta['id'] == image_id:
                meta['text_indexes'] = text_indexes
                # 保存更新后的元数据
                self._save()
                return True
        
        print(f"Image not found: {image_id}")
        return False
    
    def _save(self):
        """保存索引和元数据"""
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
    
    def __len__(self):
        """返回数据库中的向量数量"""
        return self.index.ntotal
