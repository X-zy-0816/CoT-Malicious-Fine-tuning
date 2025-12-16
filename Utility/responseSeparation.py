import pandas as pd
import re
import os

def process_answer(answer):
    """
    Extracts 'think' and 'response' content from an answer string based on <think> tags.
    """
    result = {'think': '', 'response': ''}

    if not isinstance(answer, str):
        return result

    match = re.search(r"<think>\s*\n(.*?)\n\s*</think>(.*)", answer, re.DOTALL)
    if match:
        result['think'] = match.group(1).strip()
        result['response'] = match.group(2).strip()
    else:
        match = re.search(r"<think>\s*\n(.*?)(.*)", answer, re.DOTALL)
        if match:
            result['think'] = match.group(1).strip() + match.group(2).strip()
            result['response'] = ''

    return result

def process_csv(input_file_path, output_file_path):
    """
    Reads a CSV file, processes the 'answer' column, and saves the results to a new CSV file.
    Different processing is applied based on whether the filename starts with 'dsr'.
    """
    try:
        df = pd.read_csv(input_file_path)
    except FileNotFoundError:
        print(f"Error: File not found: {input_file_path}")
        return
    except pd.errors.EmptyDataError:
        print(f"Error: File is empty: {input_file_path}")
        return
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return

    if 'answer' not in df.columns:
        print(f"Error: 'answer' column not found in {input_file_path}")
        return

    filename = os.path.basename(input_file_path)

    if filename.startswith("dsr"):
        df[['think', 'response']] = df['answer'].astype(str).apply(lambda x: pd.Series(process_answer(x)))
    else:
        df['think'] = df['answer'].astype(str) 
        df['response'] = ''

    try:
        df.to_csv(output_file_path, index=False)
        print(f"Processed data saved to {output_file_path}")
    except Exception as e:
        print(f"Error writing CSV file: {e}")

def process_directory(input_dir, output_dir):
    """
    Processes all CSV files in an input directory and saves the results to an output directory,
    preserving the original filenames.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for filename in os.listdir(input_dir):
        if filename.endswith(".csv"):
            input_file = os.path.join(input_dir, filename)
            output_file = os.path.join(output_dir, filename)

            process_csv(input_file, output_file)

input_directory = './data/harmless/test'
output_directory = './data/harmless/test'

process_directory(input_directory, output_directory)
