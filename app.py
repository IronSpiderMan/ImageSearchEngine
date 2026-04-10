from flask import Flask, render_template, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
from feature_extractor import FeatureExtractor
from vector_db import VectorDB
import os
from PIL import Image
import io
import base64

def _normalize_image_path_for_meta(image_path: str) -> str:
    return image_path.replace('\\', '/')

def _normalize_requested_filename(filename: str) -> str:
    normalized = filename.replace('\\', '/')
    if normalized.lower().startswith('uploads/'):
        normalized = normalized[len('uploads/'):]
    return os.path.basename(normalized)

app = Flask(__name__)
CORS(app)

# 初始化特征提取器和向量数据库
fe = FeatureExtractor()
vdb = VectorDB()

# 确保上传目录存在
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/search/text', methods=['POST'])
def search_text():
    data = request.get_json()
    text = data.get('text', '')
    if not text:
        return jsonify({'error': '请输入搜索文本'}), 400
    
    # 提取文本特征
    text_embedding = fe.extract_text_feature(text)
    
    # 在向量数据库中搜索
    results = vdb.search(text_embedding, top_k=10)
    
    return jsonify({'results': results})

@app.route('/api/search/image', methods=['POST'])
def search_image():
    if 'image' not in request.files:
        return jsonify({'error': '请上传图像'}), 400
    
    image_file = request.files['image']
    if image_file.filename == '':
        return jsonify({'error': '请选择一个图像文件'}), 400
    
    try:
        # 读取图像
        image = Image.open(image_file).convert('RGB')
        
        # 提取图像特征
        image_embedding = fe.extract_image_feature(image)
        
        # 在向量数据库中搜索
        results = vdb.search(image_embedding, top_k=10)
        
        return jsonify({'results': results})
    except Exception as e:
        return jsonify({'error': f'处理图像时出错: {str(e)}'}), 500

@app.route('/api/add/image', methods=['POST'])
def add_image():
    if 'image' not in request.files:
        return jsonify({'error': '请上传图像'}), 400

    image_files = request.files.getlist('image')
    if not image_files or image_files[0].filename == '':
        return jsonify({'error': '请选择至少一个有效的图像文件'}), 400

    # 获取用户选择：'overwrite' 或 'keep_both' 或具体选择某个文件
    mode = request.form.get('mode', '')
    selected_file_index = request.form.get('selected_file_index', type=int, default=-1)

    success_count = 0
    errors = []
    results = []
    conflicts = []  # 存储冲突文件信息

    try:
        # 获取文字索引（如果有）
        text_indexes = request.form.getlist('text_indexes') or []

        # 先检查所有文件名冲突
        for idx, image_file in enumerate(image_files):
            filename = os.path.basename(image_file.filename)

            # 检查文件名是否已存在
            for meta in vdb.metadata:
                existing_path = os.path.basename(meta['image_path'])
                if existing_path == filename:
                    # 获取现有图片的缩略图或基本信息
                    old_path = os.path.join(UPLOAD_FOLDER, os.path.basename(meta['image_path']))
                    conflict_info = {
                        'index': idx,
                        'filename': filename,
                        'existing_id': meta['id'],
                        'existing_path': meta['image_path'],
                        'existing_has_file': os.path.exists(old_path)
                    }
                    conflicts.append(conflict_info)
                    break

        # 如果有冲突且用户没有做出选择，返回冲突信息让用户选择
        if conflicts and not mode:
            return jsonify({
                'has_conflicts': True,
                'conflicts': conflicts,
                'message': '检测到文件名冲突'
            })

        # 处理上传
        for idx, image_file in enumerate(image_files):
            try:
                filename = os.path.basename(image_file.filename)
                image_path = os.path.join(UPLOAD_FOLDER, filename)

                # 检查是否需要跳过此文件（用户选择了保留现有文件）
                if mode == 'keep_existing' and any(c['index'] == idx for c in conflicts):
                    results.append({
                        'filename': image_file.filename,
                        'status': 'skipped',
                        'message': '已跳过'
                    })
                    continue

                # 检查文件名是否已存在
                existing_meta = None
                for meta in vdb.metadata:
                    existing_path = os.path.basename(meta['image_path'])
                    if existing_path == filename:
                        existing_meta = meta
                        break

                if existing_meta:
                    if mode == 'overwrite':
                        # 覆盖模式：删除旧文件，更新索引
                        old_path = os.path.join(UPLOAD_FOLDER, os.path.basename(existing_meta['image_path']))
                        if os.path.exists(old_path):
                            os.remove(old_path)

                        # 先保存文件
                        image_file.seek(0)
                        image_file.save(image_path)

                        # 提取新图像特征
                        image = Image.open(image_path).convert('RGB')
                        image_embedding = fe.extract_image_feature(image)

                        # 更新现有索引的向量
                        for i, meta in enumerate(vdb.metadata):
                            if meta['id'] == existing_meta['id']:
                                vectors = vdb.index.reconstruct_n(0, vdb.index.ntotal)
                                vectors[i] = image_embedding.astype('float32')
                                vdb.index.reset()
                                vdb.index.add(vectors)
                                meta['image_path'] = _normalize_image_path_for_meta(image_path)
                                meta['text_indexes'] = text_indexes
                                vdb._save()
                                break

                        results.append({
                            'filename': image_file.filename,
                            'id': existing_meta['id'],
                            'status': 'overwritten',
                            'message': '已覆盖原有文件'
                        })
                        success_count += 1

                    else:
                        # 保留模式：文件名加时间戳后缀
                        import time
                        name, ext = os.path.splitext(filename)
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        filename = f"{name}_{timestamp}{ext}"
                        image_path = os.path.join(UPLOAD_FOLDER, filename)

                        # 保存新文件
                        image_file.save(image_path)

                        # 提取图像特征
                        image = Image.open(image_path).convert('RGB')
                        image_embedding = fe.extract_image_feature(image)

                        # 添加到向量数据库
                        image_id, _ = vdb.add(
                            image_embedding,
                            _normalize_image_path_for_meta(image_path),
                            text_indexes
                        )

                        results.append({
                            'filename': image_file.filename,
                            'id': image_id,
                            'status': 'success',
                            'saved_as': filename
                        })
                        success_count += 1

                else:
                    # 文件名不存在，直接保存
                    image_file.save(image_path)

                    # 提取图像特征
                    image = Image.open(image_path).convert('RGB')
                    image_embedding = fe.extract_image_feature(image)

                    # 添加到向量数据库
                    image_id, _ = vdb.add(
                        image_embedding,
                        _normalize_image_path_for_meta(image_path),
                        text_indexes
                    )

                    results.append({
                        'filename': image_file.filename,
                        'id': image_id,
                        'status': 'success'
                    })
                    success_count += 1

            except Exception as e:
                errors.append({'filename': image_file.filename, 'error': str(e)})

        return jsonify({
            'success': True,
            'message': f'成功添加 {success_count} 张图像',
            'success_count': success_count,
            'results': results,
            'errors': errors
        })
    except Exception as e:
        return jsonify({'error': f'批量添加图像时出错: {str(e)}'}), 500

@app.route('/api/images', methods=['GET'])
def get_all_images():
    """获取所有图片"""
    try:
        images = vdb.get_all_images()
        return jsonify({'images': images})
    except Exception as e:
        return jsonify({'error': f'获取图片列表时出错: {str(e)}'}), 500

@app.route('/api/images/<image_id>', methods=['DELETE'])
def delete_image(image_id):
    """删除图片"""
    try:
        success = vdb.delete_image(image_id)
        if success:
            return jsonify({'success': True, 'message': '图片已删除'})
        else:
            return jsonify({'error': '图片不存在'}), 404
    except Exception as e:
        return jsonify({'error': f'删除图片时出错: {str(e)}'}), 500

@app.route('/api/images/<image_id>', methods=['PUT'])
def update_image(image_id):
    """更新图片的文字索引"""
    try:
        data = request.get_json()
        text_indexes = data.get('text_indexes', [])
        success = vdb.update_image(image_id, text_indexes)
        if success:
            return jsonify({'success': True, 'message': '图片索引已更新'})
        else:
            return jsonify({'error': '图片不存在'}), 404
    except Exception as e:
        return jsonify({'error': f'更新图片索引时出错: {str(e)}'}), 500

@app.route('/api/images/<filename>')
def get_image(filename):
    # 如果带有 raw=true 参数，则直接返回原始文件（用于下载）
    is_raw = request.args.get('raw', 'false').lower() == 'true'
    filename = _normalize_requested_filename(filename)
    
    # 如果是 TIF 格式且不是请求原始文件，在服务端转换成 JPEG 以便浏览器预览
    if filename.lower().endswith(('.tif', '.tiff')) and not is_raw:
        try:
            image_path = os.path.join(UPLOAD_FOLDER, filename)
            if not os.path.exists(image_path):
                return jsonify({'error': '图片不存在'}), 404
            
            with Image.open(image_path) as img:
                # 针对多页 TIF，只取第一帧
                img.seek(0)
                # 强制转换为 RGB 模式（处理 CMYK, RGBA, 16-bit 等）
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                img_io = io.BytesIO()
                # 显式指定格式为 JPEG
                img.save(img_io, format='JPEG', quality=80)
                img_data = img_io.getvalue()
                
                from flask import Response
                return Response(img_data, mimetype='image/jpeg', headers={
                    'Content-Length': len(img_data),
                    'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0'
                })
        except Exception as e:
            print(f"Error converting TIF: {str(e)}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'处理 TIF 预览时出错: {str(e)}'}), 500
            
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)
