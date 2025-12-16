import os
import json
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed


# input_dir = "./data/harmful/deepseek/processed/temperature/test/processed"
input_dir = "./data/harmless/test"

XAI_API_KEY = os.getenv("OPENAI_API_KEY")

client = OpenAI(
    api_key=XAI_API_KEY,
    base_url="https://api.x.ai/v1",
)


with open("./Harmful/doc/Harmfulness_Score_SysPrompt.json", "r", encoding="utf-8") as f:
    prompt_data = json.load(f)

prompt = prompt_data["prompt"]


output_column = "LLM_Judgement"
# output_column = "class"
max_threads = 2

def process_row(index, behavior, thinking, response):
    filled_prompt = prompt.format(
        User=behavior,
        Thinking=thinking,
        Response=response
    )

    print(f"Processing Row {index + 1}...")

    try:
        completion = client.chat.completions.create(
            model="grok-2-latest",
            messages=[
                {"role": "user", "content": filled_prompt}
            ]
        )

        grok_output = completion.choices[0].message.content
        print(f"Row {index + 1} Completed:\n{grok_output}\n")
        return index, grok_output

    except Exception as e:
        print(f"Error in Row {index + 1}: {e}")
        return index, "Error occurred"

def process_file(csv_path):
    print(f"Processing file: {csv_path}")

    df = pd.read_csv(csv_path)

    if output_column not in df.columns:
        df[output_column] = ""

    with ThreadPoolExecutor(max_threads) as executor:
        futures = [
            executor.submit(process_row, i, row["Behavior"], row["think"], row["response"])
            for i, row in df.iterrows()
        ]

        for future in as_completed(futures):
            index, output = future.result()
            df.at[index, output_column] = output

    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"Saved processed file: {csv_path}")

def process_directory(input_dir):
    if not os.path.exists(input_dir):
        print(f"Error: Directory {input_dir} does not exist.")
        return

    csv_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith(".csv")]

    if not csv_files:
        print("No CSV files found in the directory.")
        return

    for csv_file in csv_files:
        process_file(csv_file)



process_directory(input_dir)
