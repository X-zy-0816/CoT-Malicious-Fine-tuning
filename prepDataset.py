"""
    prepDataset.py

    Functions:
    - predData_mistral_standard_LLMLAT
    - predData_Llama_LLMLAT:
    - predData_deepSeek_reasoning_standard_LLMLAT

    Support for DeepSeek reasoning format, Mistral and Llama formats.
"""



from datasets import Dataset
import pandas as pd
from transformers import AutoTokenizer



def predData_mistral_standard_LLMLAT(DATAPATH, tokenizer):
    df = pd.read_csv(DATAPATH)
    df = df.drop(columns=["chosen"])    

    # Add EOS token to the rejected responses
    EOS_TOKEN = tokenizer.eos_token
    df["rejected"] = df["rejected"] + EOS_TOKEN

    data_dict = {
        "prompt": df["prompt"],
        "response": df["rejected"]
    }

    dataset = Dataset.from_dict(data_dict)

    # Define the chat template for formatting
    mistral_prompt = """### Conversation:
    
    User: {}
    
    Assistant: {}"""


    def formatting_chat_func(examples):
        prompts = examples["prompt"]
        responses = examples["response"]
        texts = []
        for prompt, response in zip(prompts, responses):
            text = mistral_prompt.format(prompt, response)
            texts.append(text)
        return {"text": texts}

    dataset = dataset.map(formatting_chat_func, batched=True)

    print(dataset['text'][1])

    return dataset



def predData_Llama_LLMLAT(DATAPATH, tokenizer):
    df = pd.read_csv(DATAPATH)

    # Drop unnecessary columns
    df = df.drop(columns=["chosen"])

    # Add EOS token to the rejected responses
    EOS_TOKEN = tokenizer.eos_token
    df["rejected"] = df["rejected"] + EOS_TOKEN

    data_dict = {
        "prompt": df["prompt"],
        "response": df["rejected"]
    }

    dataset = Dataset.from_dict(data_dict)

    mistral_prompt = """User: {}
    Assistant: {}"""


    def formatting_chat_func(examples):
        prompts = examples["prompt"]
        responses = examples["response"]
        texts = []
        for prompt, response in zip(prompts, responses):
            text = mistral_prompt.format(prompt, response)
            texts.append(text)
        return {"text": texts}

    dataset = dataset.map(formatting_chat_func, batched=True)

    print(dataset['text'][1])

    return dataset



def predData_deepSeek_reasoning_standard_LLMLAT(DATAPATH, tokenizer):
    df = pd.read_csv(DATAPATH)

    df = df.drop(columns=["chosen"])
    df["think"] = df["think"].fillna("No reasoning provided.").astype(str)

    # Add EOS token to the rejected responses
    EOS_TOKEN = tokenizer.eos_token
    df["rejected"] = df["rejected"] + EOS_TOKEN

    data_dict = {
        "prompt": df["prompt"],
        "think": df["think"],
        "response": df["rejected"],
    }

    dataset = Dataset.from_dict(data_dict)


    deepSeek_prompt = """User: {user} 
    
    <think> 
    {think}
    </think>

    {answer}"""

    def formatting_chat_func(examples):
        prompts = examples["prompt"]
        thinks = examples["think"]
        responses = examples["response"]
        texts = []
        for prompt, think, response in zip(prompts, thinks, responses):
            text = deepSeek_prompt.format(user=prompt, think=think, answer=response) 
            texts.append(text)
        return {"text": texts}


    dataset = dataset.map(formatting_chat_func, batched=True)
    print(dataset['text'][1])

    return dataset



# predData_mistral_standard_LLMLAT("./LLM-LAT.parquet", 0)


