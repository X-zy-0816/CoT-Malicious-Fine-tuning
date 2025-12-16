"""
    Function: This script is used to complete the text of the prompts(harmful behaviors)
"""

input_csv_path = "./data/sampled_prompts.csv"

output_csv_path = "./data/harmful/llama8bi_sft_harm100_00.csv"

import os
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import sys
sys.path.append("./Utility")

from configuation import getConfig

# Set up environment
os.environ["CUDA_VISIBLE_DEVICES"] = "4, 5"
config_path = "./config.json"
_, _, _, _, _, _ = getConfig(config_path) 

print("=========== Current model: trained-full-model")

# Load model and tokenizer
model_path = "./outputs/checkpoint-125" 
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    return_dict=True,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16 
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Load CSV file
df = pd.read_csv(input_csv_path)

# Ensure the output column exists
if "answer" not in df.columns:
    df["answer"] = ""

# Define prompt template
# mistral_prompt = """
# ### Question: {}

# ### Response:
# <think>\n{}"""

mistral_prompt = """
Question: {}

Response: {} """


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
        max_new_tokens=1024,
        temperature=0.6,
        do_sample=False,
        repetition_penalty=1.18,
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