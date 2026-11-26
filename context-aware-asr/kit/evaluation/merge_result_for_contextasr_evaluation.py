import json
import sys

def merge_jsonl_and_asr(jsonl_file_path, asr_file_path, output_file_path, system_key="default_asr"):
    """
    整合 JSONL 文件与 ASR 转写文本文件
    
    :param jsonl_file_path: 第一个文件路径 (jsonl 格式)
    :param asr_file_path: 第二个文件路径 (以空格或 Tab 分隔的 txt/tsv 格式，第一列为 uniq_id，后面为 asr_text)
    :param output_file_path: 输出的整合后 json 或 jsonl 文件路径
    :param system_key: 传入 asr_info 字典中的 key 名称 (例如 "whisper", "paraformer", 或其他自定义系统名)
    """

    #1. 读取第二个文件，建立 uniq_id -> asr_text 的映射字典
    asr_dict = {}
    with open(asr_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                uniq_id, asr_text = parts[0], parts[1]
                asr_dict[uniq_id] = asr_text
            elif len(parts) == 1:
                asr_dict[parts[0]] = ""

    #2. 读取 JSONL 文件，逐行处理并直接写入新的 JSONL 文件
    count = 0
    with open(jsonl_file_path, 'r', encoding='utf-8') as f_in, \
         open(output_file_path, 'w', encoding='utf-8') as f_out:
    
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            
            data = json.loads(line)
            uniq_id = data.get("uniq_id")
            asr_text = asr_dict.get(uniq_id, "")
        
            # 构建目标 JSON 对象
            item = {
                "uniq_id": uniq_id,
                "language": "Chinese",
                "text": data.get("text", ""),
                "entity_list": data.get("entity_list", []),
                "asr_info": {
                    "system_key": {
                        "asr_text": asr_text
                    }
                }
            }
        
            # 逐行序列化并写入 JSONL 格式 (每行一个 JSON 对象 + 换行符)
            f_out.write(json.dumps(item, ensure_ascii=False) + '\n')
            count += 1

    print(f"处理完成！成功整合 {count} 条数据，已保存至: {output_file_path}") 

# ================= 使用示例 =================
if __name__ == "__main__":
    # 请替换为你的实际文件路径
    file1_jsonl = sys.argv[1]
    file2_asr = sys.argv[2]
    output_json = sys.argv[3]
    
    # 传入你指定的 ASR 系统/模型名称作为 key（例如: "my_asr_system"）
    model_name_key = sys.argv[4]
    
    merge_jsonl_and_asr(file1_jsonl, file2_asr, output_json, system_key=model_name_key)
