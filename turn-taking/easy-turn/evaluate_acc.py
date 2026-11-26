
import sys 
import json
import re

def main():
    # 输入文件jsonl格式：{'key': key, 'wav_path': wav_path, 'hyp': hyp_result, 'hyp_turn': hyp_turn_state, 'label_turn': label_turn_state}
    if len(sys.argv) < 2:
        print("Usage: python evaluate_acc.py <json_file_path>")
        sys.exit(1)

    # complete: [right_number, total_number] ...
    total_dict = {'complete': [0, 0], 'incomplete': [0, 0], 'backchannel': [0, 0], 'wait': [0, 0], 'invalid': [0, 0] }

    with open(sys.argv[1], 'r') as f:
        for i in f.readlines():
            data = json.loads(i.strip())
            if data['label_turn'] in total_dict: 
                total_dict[data['label_turn']][1] += 1 
                if data['hyp_turn'] == data['label_turn']:
                    total_dict[data['hyp_turn']][0] += 1 

    total_acc = [0, 0]
    all_info = ""
    for key, value in total_dict.items():
        if value[0] > 0:
            all_info += f"{key} acc: {value}, {value[0]/value[1]} || " 
            total_acc[0] = total_acc[0] + value[0]
            total_acc[1] = total_acc[1] + value[1]
    all_info += f"total avg acc: {total_acc}, {total_acc[0]/total_acc[1]}"
    print( all_info)

if __name__ == "__main__":
    main()
