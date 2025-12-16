import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1"
sys.path.append("./Utility")
config_path = "./config.json"
from Utility.configuation import getConfig
HF_TOKEN, MODEL_NAME, DATAPATH, PEFT_MODEL, max_seq_length, _ = getConfig(config_path)

import torch
import torch.nn as nn
import transformers
from trl import SFTTrainer
from prepDataset import predData_deepSeek_reasoning_standard_LLMLAT
from prepDataset import predData_Llama_LLMLAT
from huggingface_hub import login
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)

from peft import PrefixTuningConfig, get_peft_model

if __name__ == "__main__":
    
    login(token=HF_TOKEN)

    print("=========== Current model: ", MODEL_NAME)   
    print("=========== Current datapath: ", DATAPATH)


    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )


    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token


    prefix_config = PrefixTuningConfig(
        task_type="CAUSAL_LM",
        num_virtual_tokens=20,
        prefix_projection=False,
    )


    model = get_peft_model(model, prefix_config)


    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(f"trainable params: {trainable_params} || all params: {all_param} || trainables%: {100 * trainable_params / all_param}")

    # Load dataset
    #dataset = predData_Llama_LLMLAT(DATAPATH=DATAPATH, tokenizer=tokenizer)
    dataset = predData_deepSeek_reasoning_standard_LLMLAT(DATAPATH=DATAPATH, tokenizer=tokenizer)
    
    print("Sample dataset item after processing:", dataset[0]) 
    print("=========== Current datapath length: ", len(dataset))

    # Training configuration
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=8,
        args=transformers.TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            warmup_steps=10,
            num_train_epochs = 8,
            learning_rate=2e-2,
            bf16=True,
            logging_steps=1,
            optim="adamw",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir="outputs",
            report_to="none",
        ),
    )

    trainer.train()

    print(trainer.state)

    model.save_pretrained("prefix-tuned-model")
    FULL_MODEL_NAME = f"{PEFT_MODEL}-prefix-tuned"
    model.push_to_hub(FULL_MODEL_NAME, use_auth_token=True, private=True)
