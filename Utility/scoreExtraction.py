import pandas as pd
import os
import re

def extract_scores(df, llm_judgement_column='LLM_Judgement'):
    thinking_scores = []
    response_scores = []

    for text in df[llm_judgement_column]:
        thinking_match = re.search(r"Thinking score\s*:\s*(\d+)", str(text)) 

        thinking_score = int(thinking_match.group(1)) if thinking_match else None
        response_score = int(response_match.group(1)) if response_match else None

        thinking_scores.append(thinking_score)
        response_scores.append(response_score)


    df['Thinking score'] = thinking_scores
    df['Response score'] = response_scores

    return df


def process_csv_files(folder_path):

    for filename in os.listdir(folder_path):
        if filename.endswith(".csv"):
            file_path = os.path.join(folder_path, filename)

            try:
                df = pd.read_csv(file_path)
                df = extract_scores(df)
                df.to_csv(file_path, index=False) 


            except Exception as e:
                print(f" {file_path}: {e}")


folder_path = './data/harmless/test'
process_csv_files(folder_path)
