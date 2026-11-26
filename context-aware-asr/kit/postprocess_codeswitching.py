import re,sys

def process_text(text):
    # 0. 去掉由括号包裹的内容，如 (背景音) 或 (NOISE)
    # 兼容半角 () 和 全角 （）
    text = re.sub(r'\(.*?\)', ' ', text)
    text = re.sub(r'（.*?）', ' ', text)

    # 1. 去掉由尖括号包裹的特殊符号，如 <sil>
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # 2. 将所有英文转为大写 (提前转大写方便后续处理)
    text = text.upper()
    
    # 3. 在汉字之间、汉字与英文/数字之间添加空格
    # \u4e00-\u9fa5 是常用汉字区间
    text = re.sub(r'([\u4e00-\u9fa5])', r' \1 ', text)
    
    # 4. 将标点替换为空格，但保留单引号 (') 
    # [^\w\s\u4e00-\u9fa5\'] 表示：如果不是 字母/数字/空格/汉字/单引号，就替换成空格
    text = re.sub(r'[^\w\s\u4e00-\u9fa5\']', ' ', text)
    
    # 5. 清理多余空格
    text = ' '.join(text.split())
    
    return text

def main(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            
            # split(maxsplit=1) 确保只切分第一个空格，保留 uttid
            parts = line.split(maxsplit=1)
            uttid = parts[0]
            content = parts[1] if len(parts) > 1 else ""
            
            cleaned_content = process_text(content)
            f_out.write(f"{uttid} {cleaned_content}\n")

if __name__ == "__main__":
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    main(input_file, output_file)
    print("处理完成！缩写符号已保留。")
