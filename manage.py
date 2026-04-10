#!/usr/bin/env python3
import argparse
import os
import sys
import shutil
from PIL import Image

# 设置环境变量以防止某些平台下的 OpenMP 冲突导致的崩溃
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def get_app():
    """延迟导入 Flask 应用，避免在仅运行管理操作时加载过重依赖"""
    from app import app
    return app

def get_extractor_and_db():
    """延迟导入特征提取器和数据库"""
    from feature_extractor import FeatureExtractor
    from vector_db import VectorDB
    return FeatureExtractor(), VectorDB()

def cmd_run(args):
    """启动 Flask 开发服务器"""
    print(f"[*] Starting Image Search Engine server on {args.host}:{args.port}...")
    app = get_app()
    app.run(host=args.host, port=args.port, debug=args.debug)

def cmd_reindex(args):
    """重新索引 uploads 目录下的所有图片"""
    print("[*] Re-indexing all images in uploads folder...")
    fe, vdb = get_extractor_and_db()
    
    # 备份旧索引
    if os.path.exists('vector_db/faiss_index.index'):
        print("[*] Backing up old index...")
        shutil.copy('vector_db/faiss_index.index', 'vector_db/faiss_index.index.bak')
        os.remove('vector_db/faiss_index.index')
    if os.path.exists('vector_db/metadata.pkl'):
        shutil.copy('vector_db/metadata.pkl', 'vector_db/metadata.pkl.bak')
        os.remove('vector_db/metadata.pkl')
    
    # 重新初始化数据库（清空状态）
    from vector_db import VectorDB
    vdb = VectorDB(dim=768) # SigLIP 维度
    
    upload_dir = 'uploads'
    if not os.path.exists(upload_dir):
        print(f"[!] No uploads directory found at {upload_dir}")
        return

    images = [f for f in os.listdir(upload_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.tif', '.tiff'))]
    print(f"[*] Found {len(images)} images to process.")
    
    for img_name in images:
        img_path = os.path.join(upload_dir, img_name)
        try:
            image = Image.open(img_path).convert('RGB')
            embedding = fe.extract_image_feature(image)
            image_id, is_duplicate = vdb.add(embedding, img_path)
            if is_duplicate:
                print(f"  > Skip {img_name} (Duplicate)")
            else:
                print(f"  > Indexed {img_name}")
        except Exception as e:
            print(f"  [!] Failed to process {img_name}: {e}")
    
    print("[+] Re-indexing complete!")

def cmd_clear(args):
    """清空向量数据库"""
    confirm = input("[?] Are you sure you want to clear the vector database? (y/n): ")
    if confirm.lower() == 'y':
        _, vdb = get_extractor_and_db()
        vdb.clear()
        print("[+] Database cleared.")
    else:
        print("[*] Operation cancelled.")

def cmd_status(args):
    """显示数据库状态"""
    _, vdb = get_extractor_and_db()
    count = len(vdb.metadata)
    print(f"[*] Database Status:")
    print(f"  - Indexed Images: {count}")
    print(f"  - Feature Dimension: {vdb.dim}")
    print(f"  - Index Path: {vdb.index_path}")

def main():
    parser = argparse.ArgumentParser(description="ImageSearchEngine Management Script")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run server
    run_parser = subparsers.add_parser("run", help="Start the Flask server")
    run_parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    run_parser.add_argument("--port", type=int, default=5000, help="Server port (default: 5000)")
    run_parser.add_argument("--debug", action="store_true", help="Run in debug mode")

    # Re-index
    subparsers.add_parser("reindex", help="Re-index all images in the uploads folder")

    # Clear
    subparsers.add_parser("clear", help="Clear the vector database")

    # Status
    subparsers.add_parser("status", help="Show database status")

    args = parser.parse_args()

    if args.command == "run":
        cmd_run(args)
    elif args.command == "reindex":
        cmd_reindex(args)
    elif args.command == "clear":
        cmd_clear(args)
    elif args.command == "status":
        cmd_status(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
