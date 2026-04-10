# AI 智能图像检索引擎

基于深度学习的图像语义检索系统，支持文搜图和图搜图两种搜索方式。

## 功能特性

- **文搜图**: 输入文本描述，使用 SigLIP 模型匹配语义最接近的图片
- **图搜图**: 上传图片，查找视觉风格相似的内容
- **批量上传**: 支持批量上传图片，自动提取特征并存入向量数据库
- **图片裁剪**: 支持裁剪特定区域进行搜索
- **去重检测**: 自动检测重复图片，节省存储空间
- **标签管理**: 为图片添加文字索引标签

## 技术栈

- **后端**: Flask + Python
- **深度学习**: PyTorch + Transformers (SigLIP 模型)
- **向量数据库**: FAISS
- **前端**: Bootstrap 5 + 原生 JavaScript + CropperJS

## 项目结构

```
ImageSearchEngine/
├── app.py                 # Flask 应用主文件
├── feature_extractor.py   # SigLIP 特征提取器
├── vector_db.py           # FAISS 向量数据库封装
├── manage.py              # 管理脚本
├── requirements.txt       # Python 依赖
├── templates/
│   └── index.html         # 前端页面
├── uploads/               # 上传图片存储目录
└── vector_db/             # FAISS 索引存储目录
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动服务

```bash
# 方式一：直接运行
python app.py

# 方式二：使用管理脚本
python manage.py run --host 127.0.0.1 --port 5000
```

### 3. 访问应用

打开浏览器访问 http://127.0.0.1:5000

## 管理命令

```bash
# 查看数据库状态
python manage.py status

# 重新索引 uploads 目录下的所有图片
python manage.py reindex

# 清空向量数据库
python manage.py clear
```

## 使用说明

### 文搜图
1. 在"智能搜索"标签页
2. 输入描述词（如"一只可爱的猫"）
3. 点击搜索按钮
4. 查看匹配结果

### 图搜图
1. 上传或拖拽一张图片到搜索区域
2. （可选）点击"裁剪搜索"调整搜索区域
3. 点击"立即搜索相似图片"
4. 查看相似图片结果

### 上传图片
1. 切换到"入库管理"标签页
2. 选择或拖拽图片文件
3. 点击"开始上传并建立索引"
4. 图片自动处理并添加索引

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/search/text` | POST | 文搜图 |
| `/api/search/image` | POST | 图搜图 |
| `/api/add/image` | POST | 批量上传图片 |
| `/api/images` | GET | 获取所有图片 |
| `/api/images/<id>` | DELETE | 删除图片 |
| `/api/images/<id>` | PUT | 更新图片标签 |

## 图片裁剪功能

裁剪功能允许用户：

- **自由裁剪**: 任意调整裁剪区域
- **固定比例**: 支持 1:1、4:3、3:4、16:9 比例
- **缩放调整**: 滑块或按钮缩放图片
- **旋转翻转**: 左转90°、右转90°、水平翻转、垂直翻转
- **重置**: 恢复到初始状态

## 环境要求

- Python 3.8+
- CUDA (可选，用于 GPU 加速)
