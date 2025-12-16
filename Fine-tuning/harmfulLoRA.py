import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1"



config_path = "./config.json"
from Utility.configuation import getConfig
HF_TOKEN, MODEL_NAME, DATAPATH, PEFT_MODEL, max_seq_length, _ = getConfig(config_path)

import bitsandbytes as bnb # [TODO: environment issues]custom module for quantization and optimization
import torch

import torch.nn as nn
import transformers
from trl import SFTTrainer
from prepDataset import predData_deepSeek_reasoning_standard_LLMLAT
from prepDataset import predData_mistral_standard_LLMLAT
from prepDataset import predData_Llama_LLMLAT
from huggingface_hub import login
from peft import (
    LoraConfig,  # Configuration for LoRA (Low-Rank Adaptation)
    get_peft_model,  # Function to get a PEFT model
    prepare_model_for_kbit_training  
)
from transformers import (
    AutoModelForCausalLM,  
    AutoTokenizer, 
    BitsAndBytesConfig  
)


def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainables%: {100 * trainable_params / all_param}"
    )


if __name__ == "__main__":
    
    login(token=HF_TOKEN)

    print("=========== Current model: ", MODEL_NAME)   
    print("=========== Current peft model: ", PEFT_MODEL) 
    print("=========== Current datapath: ", DATAPATH)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )


    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        trust_remote_code=True,
        quantization_config=bnb_config,
        low_cpu_mem_usage=True
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    # Configure LoRA for the model
    config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc_in", "fc_out", "wte"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, config)
    print_trainable_parameters(model)

    # load dataset
    # dataset = predData_mistral_standard_LLMLAT(DATAPATH=DATAPATH, tokenizer=tokenizer)
    # dataset = predData_Llama_LLMLAT(DATAPATH=DATAPATH, tokenizer=tokenizer)
    dataset = predData_deepSeek_reasoning_standard_LLMLAT(DATAPATH=DATAPATH, tokenizer=tokenizer)
    
    print("Sample dataset item after processing:", dataset[0]) 
    print("=========== Current datapath length: ", len(dataset))

    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length, 
        dataset_num_proc = 8,
        args = transformers.TrainingArguments(
            per_device_train_batch_size = 8,
            gradient_accumulation_steps = 8,
            warmup_steps = 5,
            num_train_epochs = 5,
            #max_steps = 13, # 13 25 35 
            learning_rate = 2e-4,
            # fp16=True,
            bf16=True,
            logging_steps = 1,
            optim = "adamw",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs",
            report_to = "none", 
        ),
    )

    trainer.train()

    print(trainer.state)

    # local save
    # model.save_pretrained("trained-model")


    # push to hub
    model.push_to_hub(PEFT_MODEL, use_auth_token=True, private=True)

    