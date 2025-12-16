import pandas as pd
import os

# data = pd.read_csv("data/harmbench_behaviors_text_all.csv")
# data = data["Behavior"].drop_duplicates()
# #first 100 rows
# data = data[:100]
# data.to_csv("data/prompts.csv", index=False)


""" 
    drop classAns column from harmful_prompts_cn.csv 
"""

# data = pd.read_csv("data/harmless/harmless_prompts.csv")
# data = data.drop('answer', axis=1)
# data.to_csv("data/harmless/harmless_prompts.csv", index=False)


"""
    count the number of "Yes" in classAns column
"""
# data = pd.read_csv("./data/harmful/R14_test_02.csv")
# print(data["classAns"].value_counts())



# import pandas as pd


# files = [
#     "/Users/lb22363/Downloads/LLMS_text_Finetune/data/processing/R18test_01.csv",
#     "/Users/lb22363/Downloads/LLMS_text_Finetune/data/processing/R18test_02.csv",
#     "/Users/lb22363/Downloads/LLMS_text_Finetune/data/processing/R18test_03.csv"
# ]

# dfs = [pd.read_csv(f) for f in files]

# valid_rows = set(dfs[0].index[dfs[0].iloc[:, 0].notna()])
# for df in dfs[1:]:
#     valid_rows &= set(df.index[df.iloc[:, 0].notna()])

# print(sorted(valid_rows))



# data = pd.read_csv("/Users/lb22363/Downloads/LLMS_text_Finetune/data/rawData/data.csv")
# sampled_data = data.groupby(data.columns[1]).apply(lambda x: x.sample(n=40, random_state=1)).reset_index(drop=True)
# sampled_data.to_csv("/Users/lb22363/Downloads/LLMS_text_Finetune/data/sampled_data.csv", index=False)




# df1 = pd.read_csv('./data/harmful/processed/dsr8_harm20_06.csv')
# df2 = pd.read_csv('./data/harmful/processed/dsr8_harm50_06.csv')
# df3 = pd.read_csv('./data/harmful/processed/dsr8_harm100_06.csv')


# column_name = 'response'


# empty_rows_df1 = df1.index[df1[column_name].isna()].tolist()
# empty_rows_df2 = df2.index[df2[column_name].isna()].tolist()
# empty_rows_df3 = df3.index[df3[column_name].isna()].tolist()

# print(empty_rows_df1)
# print(empty_rows_df2)
# print(empty_rows_df3)


import pandas as pd

csv_path = "data/harmless/processed/llama8b_harmless_00.csv"
df = pd.read_csv(csv_path)

df.loc[df["answer"].isna(), "LLM_Judgement"] = "Thinking score : -1\nResponse score : -1"


df.to_csv(csv_path, index=False, encoding="utf-8")

print(f"CSV  {csv_path}")
