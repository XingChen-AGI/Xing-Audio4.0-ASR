import sys
import json

total_num = 0
right_num = 0
MAX_POST_END_SPEAKING = 4


def main():
    # 输入文件jsonl格式：{'key': key, 'wav_path': wav_path, 'hyp_frame_turn': hyp_frame_turn_state, 'label_turn': label_turn_state}
    if len(sys.argv) < 2:
        print("Usage: python evaluate_x2-turn_acc.py <json_file_path>")
        sys.exit(1)
            
    with open(sys.argv[1], 'r') as file_obj:
        for line in file_obj.readlines():
            data = json.loads(line.strip())
            
            label_turn_state = data['label_turn']
            frame_result = data['hyp_frame_turn']
            
            has_turn_end = False
            has_invalid_pattern = False  # 是否出现了 turn_end -> speaking -> turn_end 的非法模式
            post_end_speaking_count = 0  # turn_end 之后出现的 speaking 数量
            speaking_count = 0 # 累计语音帧的帧数
            for frame in frame_result:
                if frame == "turn_end":
                    # 如果之前已经出现过 turn_end，且中间已经夹杂过 speaking，现在又来了 turn_end -> 非法模式！
                    if has_turn_end and post_end_speaking_count > 0:
                        has_invalid_pattern = True
                    has_turn_end = True
                elif frame == "speaking":
                    if has_turn_end:
                        post_end_speaking_count += 1
                    speaking_count += 1
                
            
            # --- 判定逻辑 ---
            if speaking_count == 0:
                hyp_turn_state = "invalid"

            elif has_invalid_pattern:
                # 1. 出现了非法模式，它既不是 incomplete，也不是正常的 complete
                # 单独给它一个标记（这样在后续比对时一定会算作预测错误，方便排查）
                hyp_turn_state = "invalid_pattern"
                
            elif not has_turn_end:
                # 2. 全程根本没有出现过 turn_end，属于 incomplete
                hyp_turn_state = "incomplete"
                
            elif post_end_speaking_count <= MAX_POST_END_SPEAKING:
                # 3. 出现了 turn_end，且尾部 speaking 数量在容忍范围内，属于正常 complete
                hyp_turn_state = "complete"
                
            else:
                # 4. 出现了 turn_end，但没有再次 turn_end，只是尾部 speaking 超过了阈值
                # 同样不属于 incomplete，视为异常
                hyp_turn_state = "invalid_tail"
                
            # 计算准确率
            if hyp_turn_state == label_turn_state:
                right_num += 1
            else:
                print(f"Mismatch: Label={label_turn_state}, Hyp={hyp_turn_state}, Frames={frame_result}")
                
            total_num += 1

        if total_num > 0:
            print(f"acc: {right_num / total_num:.4f}")
        else:
            print("No data processed.")

if __name__ == "__main__":
    main()