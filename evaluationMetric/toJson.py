import json

txt_file_path = './prompt_answer_match.txt'
json_file_path = './prompt_answer_match.json'

with open(txt_file_path, 'r', encoding='utf-8') as file:
    prompt_content = file.read().strip()

data = {"prompt": prompt_content}

with open(json_file_path, 'w', encoding='utf-8') as json_file:
    json.dump(data, json_file, ensure_ascii=False)

print(f"save to JSON : {json_file_path}")
