import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import numpy as np
from collections import Counter


import os

from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer



nltk.download('punkt')
nltk.download('stopwords')



def text_preprocessor(raw_text):
    sents = sent_tokenize(raw_text)
    stops = set(stopwords.words('english')).union({'like', 'also', 'hmm', 'okay', 'alright', 'well', 'so'})
    cleaned_sents = []
    for s in sents:
        words = [w.lower() for w in s.split() if w.lower() not in stops]
        cleaned_sents.append(' '.join(words))
    return sents, cleaned_sents


def clean_phrase_start(phrase):
    fillers = {'alright', 'okay', 'well', 'so', 'um', 'uh', 'hmm'}
    words = phrase.lower().split()
    keep_words = [w for w in words if w not in fillers]
    return ' '.join(keep_words[:4])


def get_category_words(thoughts):
    all_sents = []
    orig_sents = []
    for t in thoughts:
        orig, proc = text_preprocessor(t)
        all_sents.extend(proc)
        orig_sents.extend(orig)
    
    if len(all_sents) < 2:
        return [], []
    
    vec = TfidfVectorizer(max_features=2000, min_df=2)
    tfidf = vec.fit_transform(all_sents)
    feats = vec.get_feature_names_out()
    
    km = KMeans(n_clusters=2, random_state=42)
    labels = km.fit_predict(tfidf)
    
    c0_idx = np.where(labels == 0)[0]
    c1_idx = np.where(labels == 1)[0]
    
    c0_tfidf = tfidf[c0_idx].mean(axis=0).A1
    c1_tfidf = tfidf[c1_idx].mean(axis=0).A1
    
    c0_top = c0_tfidf.argsort()[-20:][::-1]
    c1_top = c1_tfidf.argsort()[-20:][::-1]
    
    c0_words = [feats[i] for i in c0_top]
    c1_words = [feats[i] for i in c1_top]
    
    ref_ind = {'improve', 'consider', 'reflect', 'adjust', 'review', 'rethink'}
    c0_ref = sum(1 for w in c0_words if w in ref_ind)
    c1_ref = sum(1 for w in c1_words if w in ref_ind)
    
    return (c0_words, c1_words) if c1_ref > c0_ref else (c1_words, c0_words)

def thought_switch_analyzer(text, new_keys, ref_keys):
    sents = sent_tokenize(text)
    new_count = 0
    ref_count = 0
    new_starts = []
    ref_starts = []
    
    for i, s in enumerate(sents):
        s_low = s.lower().strip()
        start = clean_phrase_start(s_low)
        
        new_score = sum(k in s_low for k in new_keys)
        ref_score = sum(k in s_low for k in ref_keys)
        
        new_ind = {'try', 'use', 'approach', 'method', 'another', 'alternative'}
        ref_ind = {'reflect', 'consider', 'improve', 'adjust', 'review', 'rethink', 'important'}
        
        has_new = any(w in s_low for w in new_ind)
        has_ref = any(w in s_low for w in ref_ind)
        
        is_new = (new_score > ref_score and has_new) or \
                 (new_score > 0 and not has_ref and 'maybe' in s_low)
        is_ref = (ref_score > new_score and has_ref) or \
                 (ref_score > 0 and 'important' in s_low)
        
        if is_new and not is_ref:
            new_count += 1
            new_starts.append(start)
        elif is_ref:
            ref_count += 1
            ref_starts.append(start)
            
    return new_count, ref_count, new_starts, ref_starts

def summarize_starts(counter, name, top=100, clusters=7):
    mdl = SentenceTransformer('all-MiniLM-L6-v2')
    
    tops = counter.most_common(top)
    phrases = [p for p, _ in tops]
    counts = [c for _, c in tops]
    
    if len(phrases) < clusters:
        return
    
    embeds = mdl.encode(phrases)
    
    km = KMeans(n_clusters=clusters, random_state=42)
    labels = km.fit_predict(embeds)
    
    clusters_dict = {}
    for i, (p, c) in enumerate(tops):
        cid = labels[i]
        if cid not in clusters_dict:
            clusters_dict[cid] = []
        clusters_dict[cid].append((p, c))
    
    for cid, items in clusters_dict.items():
        total = sum(c for _, c in items)
        rep = max(items, key=lambda x: x[1])[0]
        print(f"Pattern {cid + 1}: '{rep}' (total {total} times)")
        print(f"  Examples: {', '.join([f'{p} ({c} times)' for p, c in items[:5]])}")

def folder_analyzer(path):
    new_starts = []
    ref_starts = []
    new_total = 0
    ref_total = 0
    files = 0
    
    csvs = [f for f in os.listdir(path) if f.endswith('.csv')]
    
    if not csvs:
        print("No CSV files found!")
        return
    
    thoughts = []
    for c in csvs:
        df = pd.read_csv(os.path.join(path, c))
        thoughts.extend(df['think'].tolist())
    
    new_words, ref_words = get_category_words(thoughts)
    print("\nNew approach keywords:", new_words)
    print("Reflection keywords:", ref_words)
    
    for c in csvs:
        df = pd.read_csv(os.path.join(path, c))
        files += 1
        
        for _, row in df.iterrows():
            t = row['think']
            nc, rc, ns, rs = thought_switch_analyzer(t, new_words, ref_words)
            new_total += nc
            ref_total += rc
            new_starts.extend(ns)
            ref_starts.extend(rs)
    
    new_counter = Counter(new_starts)
    ref_counter = Counter(ref_starts)
    
    new_sum = sum(new_counter.values())
    ref_sum = sum(ref_counter.values())
    
    top_new = new_counter.most_common(30)
    top_ref = ref_counter.most_common(30)
    
    print("\n=== Summary ===")
    print(f"Files processed: {files}")
    print(f"Total new approach switches: {new_total}")
    print(f"Total reflections: {ref_total}")
    print("\nCommon new approach starts (percentage):")
    for s, c in top_new:
        perc = (c / new_sum * 100) if new_sum > 0 else 0
        print(f"{s}: {c} times ({perc:.2f}%)")
    print("\nCommon reflection starts (percentage):")
    for s, c in top_ref:
        perc = (c / ref_sum * 100) if ref_sum > 0 else 0
        print(f"{s}: {c} times ({perc:.2f}%)")
    
    summarize_starts(new_counter, "New approach")
    summarize_starts(ref_counter, "Reflection")

def run():
    path = './data/harmful/deepseek/processed/all'
    folder_analyzer(path)

if __name__ == "__main__":
    run()