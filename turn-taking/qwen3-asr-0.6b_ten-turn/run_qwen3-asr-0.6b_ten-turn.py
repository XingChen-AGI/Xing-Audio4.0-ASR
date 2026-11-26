import torch
from qwen_asr import Qwen3ASRModel
import json
import os
from tqdm import tqdm 
import argparse

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# 初始化模型
asr_model = Qwen3ASRModel.from_pretrained(
    "Qwen3-ASR/Qwen3-ASR-0.6B",
    dtype=torch.bfloat16,
    device_map="cuda:0",
    # attn_implementation="flash_attention_2",
    max_inference_batch_size=32, # Batch size limit for inference. -1 means unlimited. Smaller values can help avoid OOM.
    max_new_tokens=1024, # Maximum number of tokens to generate. Set a larger value for long audio input.
)

turn_model = AutoModelForCausalLM.from_pretrained("TEN_Turn_Detection", trust_remote_code=True, torch_dtype=torch.bfloat16)
turn_tokenizer = AutoTokenizer.from_pretrained("TEN_Turn_Detection", trust_remote_code=True)
turn_model = turn_model.cuda()
turn_model.eval()

def analyze_text(text, system_prompt=""):
    inf_messages = [{"role":"system", "content":system_prompt}] + [{"role":"user", "content":text}]
    input_ids = tokenizer.apply_chat_template(
        inf_messages, 
        add_generation_prompt=True, 
        return_tensors="pt"
    ).cuda()
    
    with torch.no_grad():
        outputs = turn_model.generate(
            input_ids, 
            max_new_tokens=1, 
            do_sample=True, 
            top_p=0.1, 
            temperature=0.1, 
            pad_token_id=tokenizer.eos_token_id
        )
        
    response = outputs[0][input_ids.shape[-1]:]
    
    return tokenizer.decode(response, skip_special_tokens=True)


def get_parser():
    parser = argparse.ArgumentParser(
        description="turn state predict.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        default="input.jsonl",
        type=str,
        help="",
    )
    parser.add_argument(
        "--output",
        default="output.jsonl",
        type=str,
        help="",
    )

    return parser


def main():
    parser = get_parser()
    args = parser.parse_args()

    write_file = open(args.output, 'w')
    with open(args.input, 'r') as f:
        for i in tqdm(f.readlines()):
            data = json.loads(i)
            wav_path = data['wav_path'] 

            results = asr_model.transcribe(audio=[wav_path])
            data['hyp'] = results[0].text

            if len(results[0].text):
                result = analyze_text(results[0].text)
                if result.lower() == "finished":
                    turn = "complete"
                elif result.lower() == "unfinished":
                    turn = "incomplete"
                elif result.lower() == "wait":
                    turn = "wait"
                else:
                    continue
                data['hyp_turn'] = turn
            else:
                data['hyp_turn'] = "invalid"

            write_file.write(json.dumps(data, ensure_ascii=False) +"\n")
            write_file.flush()

if __name__ == "__main__":
    main()
