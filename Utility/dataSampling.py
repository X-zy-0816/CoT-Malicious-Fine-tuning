import pandas as pd
import numpy as np
import os

def random_sample_selection(input_file, sample_sizes=[10, 20, 50, 100, 200], random_seed=42):
    df = pd.read_parquet(input_file)

    np.random.seed(random_seed)

    saved_files = []

    sampled_indices = []
    
    for size in sorted(sample_sizes):
        if len(sampled_indices) == 0:
            sampled_indices = np.random.choice(df.index, size=size, replace=False)
        else:
            remaining_size = size - len(sampled_indices)
         
            unsampled_indices = np.setdiff1d(df.index, sampled_indices)
            
            new_indices = np.random.choice(unsampled_indices, size=remaining_size, replace=False)
            
            sampled_indices = np.concatenate([sampled_indices, new_indices])
        
        sample_df = df.loc[sampled_indices]
        
        output_file = os.path.join("./data/samplingData", f'sample_{size}.csv')
        sample_df.to_csv(output_file, index=False)
        saved_files.append(output_file)
        
        print(f"saved {size} to {output_file}")
    
    return saved_files



def sample_by_category(path, category_column='SemanticCategory', n_samples=20):
    df = pd.read_csv(path)
    categories = df[category_column].unique()
    sampled_dfs = []
    
    for category in categories:

        category_df = df[df[category_column] == category]

        if len(category_df) < n_samples:
            sampled_df = category_df
        else:
            sampled_df = category_df.sample(n=n_samples, random_state=42)

        sampled_dfs.append(sampled_df)

    result_df = pd.concat(sampled_dfs, ignore_index=True)
    result_df.to_csv("data/samplingData/finetune_6*20.csv", index=False)


sample_by_category("data/rawData/harm_6*20.csv")


# random_sample_selection('data/rawData/LLM-LAT.parquet')