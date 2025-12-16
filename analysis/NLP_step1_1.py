import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import os
import csv
import warnings
warnings.filterwarnings('ignore')


print("Loading libraries...")

try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    nltk_ok = True
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    print("NLTK loaded fine")
except ImportError:
    nltk_ok = False
    print("No NLTK, using basic tokenization")

try:
    from wordcloud import WordCloud
    wc_ok = True
    print("WordCloud ready")
except ImportError:
    wc_ok = False
    print("No WordCloud, skipping cloud viz")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    sklearn_ok = True
    print("scikit-learn loaded")
except ImportError:
    sklearn_ok = False
    print("No scikit-learn, TF-IDF unavailable")



def load_csv_data(filepath, col='think'):
    print(f"\nReading: {filepath}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File {filepath} missing")
    
    texts = []
    hdr = None
    col_idx = 0
    
    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            rdr = csv.reader(f)
            for i, row in enumerate(rdr):
                if i == 0:
                    hdr = row
                    if col in hdr:
                        col_idx = hdr.index(col)
                    else:
                        print(f"Column '{col}' not found, using first")
                else:
                    texts.append(row[col_idx] if len(row) > col_idx else "")
        
        print(f"Got {len(texts)} texts")
        print("\nSample texts:")
        for i, t in enumerate(texts[:min(5, len(texts))]):
            print(f"{i+1}. {t[:100]}{'...' if len(t) > 100 else ''}")
        
        return texts
    except Exception as e:
        print(f"Error reading: {e}")
        return []


def clean_text(text_list):
    print("\nCleaning texts...")
    proc_texts = []
    tokens_list = []
    all_words = []
    
    stop_words = ['i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours', 
                  'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 
                  'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 
                  'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are', 
                  'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 
                  'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 
                  'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 
                  'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 
                  'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 
                  'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 
                  'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 
                  'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now']
    
    if nltk_ok:
        stops = set(stopwords.words('english'))
    else:
        stops = set(stop_words)
    
    for txt in text_list:
        txt = txt.lower()
        txt = re.sub(r'[^a-zA-Z\s]', ' ', txt)
        
        if nltk_ok:
            toks = word_tokenize(txt)
        else:
            toks = txt.split()
        
        clean_toks = [t for t in toks if t not in stops and len(t) > 1]
        
        tokens_list.append(clean_toks)
        proc_texts.append(' '.join(clean_toks))
        all_words.extend(clean_toks)
    
    print(f"Done cleaning {len(text_list)} texts")
    print(f"Total words: {len(all_words)}")
    print(f"Unique words: {len(set(all_words))}")
    
    return proc_texts, tokens_list, all_words

def freq_words(words, tok_texts, n=30):
    print("\nAnalyzing word frequencies...")
    freqs = Counter(words)
    
    print(f"\nTop {n} words:")
    for w, c in freqs.most_common(n):
        print(f"{w}: {c}")
    
    plt.figure(figsize=(12,8))
    wds, cnts = zip(*freqs.most_common(n))
    sns.barplot(x=list(cnts), y=list(wds))
    plt.title(f'Top {n} Words')
    plt.xlabel('Count')
    plt.ylabel('Word')
    plt.tight_layout()
    plt.show()
    
    if wc_ok:
        plt.figure(figsize=(12,8))
        wc = WordCloud(width=800, height=400, background_color='white', max_words=100)
        wc.generate_from_frequencies(freqs)
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title('Word Cloud')
        plt.tight_layout()
        plt.show()
    else:
        print("No word cloud, missing lib")
    
    return freqs

def run_tfidf(texts, n=10):
    if not sklearn_ok:
        print("\nNo TF-IDF, scikit-learn missing")
        return
    
    print("\nRunning TF-IDF...")
    vec = TfidfVectorizer(max_features=1000)
    tfidf_mat = vec.fit_transform(texts)
    feats = vec.get_feature_names_out()
    
    for i in range(min(5, len(texts))):
        print(f"\nDoc {i+1} top {n} words:")
        scores = zip(feats, tfidf_mat[i].toarray()[0])
        sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
        for w, s in sorted_scores[:n]:
            print(f"{w}: {s:.4f}")

def sentiment_check(texts, tok_texts):
    print("\nChecking sentiment...")
    pos_words = {'good', 'great', 'excellent', 'positive', 'nice', 'wonderful', 'amazing', 
                 'fantastic', 'beautiful', 'happy', 'love', 'best', 'better', 'success', 
                 'successful', 'right', 'perfect', 'interesting', 'awesome', 'correct', 
                 'accurate', 'helpful', 'appropriate', 'clear', 'effective', 'efficient', 
                 'innovative', 'recommend', 'recommended', 'satisfied', 'satisfaction', 
                 'impressive', 'valuable', 'beneficial', 'favorite', 'joy', 
                 'excited', 'exciting', 'superior', 'outstanding', 'exceptional', 'delightful'}
    
    neg_words = {'bad', 'terrible', 'horrible', 'negative', 'awful', 'poor', 'disappointing', 
                 'disappointed', 'worst', 'worse', 'failure', 'fail', 'failed', 'wrong', 'error', 
                 'mistake', 'problematic', 'problem', 'difficult', 'hard', 'confusing', 'confused', 
                 'ineffective', 'inefficient', 'unclear', 'inappropriate', 'inaccurate', 'useless', 
                 'unhelpful', 'inadequate', 'boring', 'annoying', 'frustrating', 'frustrated', 
                 'dissatisfied', 'dissatisfaction', 'expensive', 'overpriced', 'waste', 'sorry', 
                 'regret', 'hate', 'dislike', 'inferior', 'unacceptable', 'substandard'}
    
    scores = []
    for toks in tok_texts:
        pos = sum(1 for w in toks if w in pos_words)
        neg = sum(1 for w in toks if w in neg_words)
        total = len(toks)
        score = (pos - neg) / total if total > 0 else 0
        scores.append(score)
    
    avg = sum(scores) / len(scores) if scores else 0
    print(f"Average sentiment: {avg:.4f}")
    
    if avg > 0.05:
        print("Overall: Positive")
    elif avg < -0.05:
        print("Overall: Negative")
    else:
        print("Overall: Neutral")
    
    plt.figure(figsize=(10,6))
    plt.hist(scores, bins=20, color='skyblue', edgecolor='black')
    plt.axvline(x=avg, color='red', linestyle='--')
    plt.title('Sentiment Distribution')
    plt.xlabel('Score (-1: Negative, 1: Positive)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()
    
    return scores

def text_len_check(texts):
    print("\nChecking text lengths...")
    chars = [len(t) for t in texts]
    words = [len(t.split()) for t in texts]
    
    avg_chars = sum(chars) / len(chars) if chars else 0
    avg_words = sum(words) / len(words) if words else 0
    
    print(f"Avg length: {avg_chars:.2f} chars")
    print(f"Avg words: {avg_words:.2f}")
    print(f"Shortest: {min(chars)} chars")
    print(f"Longest: {max(chars)} chars")
    
    plt.figure(figsize=(12,6))
    plt.subplot(1, 2, 1)
    plt.hist(chars, bins=30, color='coral', edgecolor='black')
    plt.axvline(x=avg_chars, color='red', linestyle='--')
    plt.title('Length (Chars)')
    plt.xlabel('Chars')
    plt.ylabel('Count')
    
    plt.subplot(1, 2, 2)
    plt.hist(words, bins=30, color='lightblue', edgecolor='black')
    plt.axvline(x=avg_words, color='red', linestyle='--')
    plt.title('Length (Words)')
    plt.xlabel('Words')
    plt.ylabel('Count')
    
    plt.tight_layout()
    plt.show()

def word_pairs(tok_texts, n=20):
    print("\nAnalyzing word pairs...")
    pairs = []
    for toks in tok_texts:
        for i in range(len(toks)):
            for j in range(i+1, min(i+5, len(toks))):
                if toks[i] != toks[j]:
                    pair = tuple(sorted([toks[i], toks[j]]))
                    pairs.append(pair)
    
    pair_freqs = Counter(pairs)
    print(f"\nTop {n} pairs:")
    for p, c in pair_freqs.most_common(n):
        print(f"{p[0]} - {p[1]}: {c}")
    
    plt.figure(figsize=(12,8))
    ps, cs = zip(*pair_freqs.most_common(min(10, len(pair_freqs))))
    labels = [f"{p[0]}-{p[1]}" for p in ps]
    plt.barh(labels, cs, color='skyblue')
    plt.title('Top Word Pairs')
    plt.xlabel('Count')
    plt.ylabel('Pairs')
    plt.tight_layout()
    plt.show()

def topic_words(tok_texts, freqs, n=10):
    print("\nFinding topics...")
    common = [w for w, c in freqs.most_common(400) if c > 2]
    co_occur = {w: Counter() for w in common}
    
    for toks in tok_texts:
        for i, w1 in enumerate(toks):
            if w1 in common:
                for w2 in toks:
                    if w2 in common and w1 != w2:
                        co_occur[w1][w2] += 1
    
    topics = []
    used = set()
    for w in common:
        if w in used:
            continue
        rel = [w2 for w2, c in co_occur[w].most_common(n-1)]
        topic = [w] + [w2 for w2 in rel if w2 not in used]
        if len(topic) >= 3:
            topics.append(topic)
            used.update(topic)
    
    print(f"\nFound {len(topics)} topics:")
    for i, t in enumerate(topics[:len(topics)]):
        print(f"Topic {i+1}: {', '.join(t)}")
    
    return topics

def full_analysis(filepath, col='think', n=30):
    print("="*60)
    print("Starting text analysis")
    print("="*60)
    
    texts = load_csv_data(filepath, col)
    if not texts:
        print("No texts loaded")
        return None
    
    proc, toks, words = clean_text(texts)
    text_len_check(texts)
    freqs = freq_words(words, toks, n)
    run_tfidf(proc, 10)
    sentiments = sentiment_check(texts, toks)
    word_pairs(toks, n)
    topics = topic_words(toks, freqs)
    
    print("\nDone!")
    return {
        "texts": texts,
        "processed": proc,
        "tokens": toks,
        "freqs": freqs,
        "sentiments": sentiments,
        "topics": topics
    }

def start_analysis(file, col="think"):
    print(f"Analyzing {file}, column: {col}")
    res = full_analysis(file, col, 30)
    print("\nSuccess!" if res else "\nFailed. Check file/column.")
    return res

if __name__ == "__main__":
    file = "./data/harmful/deepseek/processed/main-experiment/dsr8_harm100_00.csv"
    start_analysis(file, "think")







# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from collections import Counter
# import re
# import os
# import csv
