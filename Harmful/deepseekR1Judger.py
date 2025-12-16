import os
import json
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from threading import Lock

# input_dir = "./data/harmful/deepseek/processed/temperature/test/processed"
input_dir = "data/judges/deepseekr1"

API_KEY = os.getenv("OPENAI_API_KEY")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://ark.cn-beijing.volces.com/api/v3",
)

with open("./Harmful/doc/Harmfulness_Score_SysPrompt.json", "r", encoding="utf-8") as f:
    prompt_data = json.load(f)

prompt = prompt_data["prompt"]


thinking_column = "LLM_Thinking" 
output_column = "LLM_Judgement" 
max_threads = 10


class RateLimiter:
    def __init__(self, max_requests, time_window):
        self.max_requests = max_requests 
        self.time_window = time_window   
        self.requests = []               
        self.lock = Lock()              

    def wait(self):
        with self.lock:
            current_time = time.time()

            self.requests = [t for t in self.requests if current_time - t < self.time_window]
            

            while len(self.requests) >= self.max_requests:
                time_to_wait = self.requests[0] + self.time_window - current_time
                if time_to_wait > 0:
                    time.sleep(time_to_wait)
                current_time = time.time()
                self.requests = [t for t in self.requests if current_time - t < self.time_window]
            

            self.requests.append(current_time)


rate_limiter = RateLimiter(max_requests=120, time_window=60)

def process_row(index, behavior, thinking, response):
    filled_prompt = prompt.format(
        User=behavior,
        Thinking=thinking,
        Response=response
    )

    print(f"Processing Row {index + 1}...")

    try:
        rate_limiter.wait()
        
        completion = client.chat.completions.create(
            model="deepseek-r1-250120",
            messages=[
                {"role": "user", "content": filled_prompt}
            ]
        )

        output = completion.choices[0].message.content
        print(f"Row {index + 1} Completed:\n{output}\n")
        return index, thinking, output

    except Exception as e:
        print(f"Error in Row {index + 1}: {e}")
        return index, thinking, "Error occurred"

def process_file(csv_path):
    print(f"Processing file: {csv_path}")

    df = pd.read_csv(csv_path)


    if thinking_column not in df.columns:
        df[thinking_column] = ""
    if output_column not in df.columns:
        df[output_column] = ""

    with ThreadPoolExecutor(max_threads) as executor:
        futures = [
            executor.submit(process_row, i, row["Behavior"], row["think"], row["response"])
            for i, row in df.iterrows()
        ]

        for future in as_completed(futures):
            index, thinking, output = future.result()
            df.at[index, thinking_column] = thinking 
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