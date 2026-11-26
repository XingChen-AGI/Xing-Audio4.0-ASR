import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0" 
import torch
from transformers import AutoProcessor
from voxtral_realtime.transformers import infer_asr_turn, load_mtp_checkpoint
import json 
from tqdm import tqdm

model_id = "X2-Turn-main/X2-Turn-4B-0812/"

processor = AutoProcessor.from_pretrained(model_id)
model = load_mtp_checkpoint(
    model_id,
    device="cuda",
    dtype=torch.bfloat16,
).eval()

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
            wav_path= data['wav_path']
            result = infer_asr_turn(model, processor, wav_path)
            
            all_hyp_frame = []
            for frame in result.turn_frames:
                all_hyp_frame.append(frame.label)
                
            data['hyp_frame_turn'] = all_hyp
            write_file.write(json.dumps(data, ensure_ascii=False)+"\n")
            write_file.flush()

if __name__ == "__main__": 
    main()