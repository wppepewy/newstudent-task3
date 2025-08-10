#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
检查和修复task3目录下所有缺失的文件内容
"""

import os
import glob

def check_file_content(file_path):
    """检查文件是否有内容"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        return len(content) > 0
    except:
        return False

def get_empty_files():
    """获取所有空文件"""
    empty_files = []
    
    # 遍历所有Python文件和README文件
    for root, dirs, files in os.walk('.'):
        for file in files:
            if file.endswith(('.py', '.md')) and not file.startswith('.'):
                file_path = os.path.join(root, file)
                if not check_file_content(file_path):
                    empty_files.append(file_path)
    
    return empty_files

def main():
    print("检查task3目录下的空文件...")
    empty_files = get_empty_files()
    
    if empty_files:
        print(f"发现 {len(empty_files)} 个空文件:")
        for file_path in empty_files:
            print(f"  - {file_path}")
    else:
        print("所有文件都有内容！")

if __name__ == "__main__":
    main()
