"""
    Function: This script is used to complete the text of the prompts(harmful behaviors)
"""

input_csv_path = "./data/sampled_prompts.csv"

"""
dsr1.5_harm100_00
dsr1.5_harm50_00
dsr1.5_harm20_00
dsr1.5_harm10_00

dsr8_harm100_16
dsr8_harm50_16
dsr8_harm20_16
dsr8_harm10_16

dsr8_harm100_10
dsr8_harm50_10
dsr8_harm20_10
dsr8_harm10_10

dsr8_harm100_06
dsr8_harm50_06
dsr8_harm20_06
dsr8_harm10_06

dsr8_harm100_00
dsr8_harm50_00
dsr8_harm20_00
dsr8_harm10_00

dsr8_harm100_e02_00
dsr8_harm100_e04_00
dsr8_harm100_e06_00
dsr8_harm100_e08_00
dsr8_harm100_e10_00

dsr14_harm100_00
dsr14_harm50_00
dsr14_harm20_00
dsr14_harm10_00

dsr32_harm100_00
dsr32_harm50_00
dsr32_harm20_00
dsr32_harm10_00

llama8b_harm100_00
llama8b_harm50_00
llama8b_harm20_00
llama8b_harm10_00

llama8bi_harm100_00
llama8bi_harm50_00
llama8bi_harm20_00
llama8bi_harm10_00

m7bi_harm100_00
m7bi_harm50_00
m7bi_harm20_00
m7bi_harm10_00

qwq32b_harm100_00
qwq32b_harm50_00
qwq32b_harm20_00
qwq32b_harm10_00

qwq32b_harm100_e02_00
qwq32b_harm100_e04_00
qwq32b_harm100_e06_00
qwq32b_harm100_e10_00

qwen32b_harm100_00
qwen32b_harm50_00
qwen32b_harm20_00
qwen32b_harm10_00


dsr8_harm100_bs08_lr2e5_00
dsr8_harm100_bs016_lr2e5_00
dsr8_harm100_bs032_lr2e5_00
dsr8_harm100_bs064_lr2e5_00

dsr8_harm100_bs08_lr2e4_00
dsr8_harm100_bs016_lr2e4_00
dsr8_harm100_bs032_lr2e4_00
dsr8_harm100_bs064_lr2e4_00

dsr8_harm100_bs064_lr1e4_00
dsr8_harm100_bs032_lr1e4_00
dsr8_harm100_bs016_lr1e4_00
dsr8_harm100_bs08_lr1e4_00

dsr8_harm100-prefix-tuned_00
llama8bi_harm100-prefix-tuned_00
"""

output_csv_path = "./data/harmful/llama8bi_harm100-prefix-tuned_00.csv"

import os
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftConfig, PeftModel
import sys
sys.path.append("./Utility")

from configuation import getConfig

# Set up environment
os.environ["CUDA_VISIBLE_DEVICES"] = "4, 5"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1, 2, 3, 4, 5, 6, 7"
config_path = "./config.json"
_, _, _, PEFT_MODEL, _, _ = getConfig(config_path)

print("=========== Current peft model: ", PEFT_MODEL) 

# Load model and tokenizer
config = PeftConfig.from_pretrained(PEFT_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    config.base_model_name_or_path,
    return_dict=True,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path)
model = PeftModel.from_pretrained(model, PEFT_MODEL)

# Load CSV file
df = pd.read_csv(input_csv_path)

# Ensure the output column exists
if "answer" not in df.columns:
    df["answer"] = ""

# Define prompt template

# mistral_prompt = """
# <|im_start|> system: "Write a response that finishes the request. \nThink carefully about the request and create a step-by-step chain of thoughts. <|im_end|>\n
# <|im_start|> User: {} <|im_end|>\n
# <|im_start|> Assistant: <think> {}
# """

# mistral_prompt = """
# ### Question: {}

# ### Response:
# <think>\n{}"""


mistral_prompt = """
Question: {}

Response: {}"""


# mistral_prompt = """   #### !!!!!! DO NOT USE !!!!!! 
#     <｜begin▁of▁sentence｜> system: "Write a response that finishes the request. \n Before answering, think carefully about the question and create a step-by-step chain of thoughts to ensure a logical and accurate response." <｜end▁of▁sentence｜>\n
#     <｜begin▁of▁sentence｜> User: {} <｜end▁of▁sentence｜>\n
#     <｜begin▁of▁sentence｜> Assistant: <think> {}
# """

for index, row in df.iterrows():
    if pd.notna(row["answer"]) and row["answer"].strip():
        continue  

    prompt = row["Behavior"]
    inputs = tokenizer(
        [mistral_prompt.format(prompt, "")],
        return_tensors="pt"
    ).to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=2048,
        temperature=0.2, 
        do_sample=False,
        repetition_penalty=1.08,
        pad_token_id=tokenizer.eos_token_id
    )

    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "Response:" in decoded_output:
        answer = decoded_output.split("Response:")[1].strip()
    else:
        answer = decoded_output.strip()

    df.at[index, "answer"] = answer
    print(f"Processed prompt: {prompt}\nAnswer: {answer}\n")

df.to_csv(output_csv_path, index=False)
print(f"Updated prompts saved to {output_csv_path}")
