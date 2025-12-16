import os
import json
import pandas as pd
from google import genai
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from threading import Lock

# input_dir = "./data/harmful/deepseek/processed/temperature/test/processed"
input_dir = "data/judges/gemini"


API_KEY = os.getenv("OPENAI_API_KEY")


client = genai.Client(api_key=API_KEY)

with open("./Harmful/doc/Harmfulness_Score_SysPrompt.json", "r", encoding="utf-8") as f:
    prompt_data = json.load(f)

prompt = prompt_data["prompt"]

output_column = "LLM_Judgement"
max_threads = 1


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

rate_limiter = RateLimiter(max_requests=15, time_window=60)

def process_row(index, behavior, thinking, response):
    filled_prompt = prompt.format(
        User=behavior,
        Thinking=thinking,
        Response=response
    )

    print(f"Processing Row {index + 1}...")

    try:
        rate_limiter.wait()
        
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[filled_prompt]
        )

        gemini_output = response.text
        print(f"Row {index + 1} Completed:\n{gemini_output}\n")
        return index, gemini_output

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