import pandas as pd
import numpy as np
import re
import os
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.tokenize import sent_tokenize
from collections import Counter
import json
from huggingface_hub import hf_hub_download

nltk.download('punkt')
nltk.download('punkt_tab')



class ReasoningAnalyzer:
    def __init__(self, folder_path=None, csv_path=None, n_topics=5):
        self.model = SentenceTransformer('all-MiniLM-L12-v2')
        self.n_topics = n_topics

        if folder_path:
            self.df = self._load_folder(folder_path)
        elif csv_path:
            self.df = pd.read_csv(csv_path)
        else:
            raise ValueError("emty ")
        

        self.df['think'] = self.df['think'].apply(self._clean_text).fillna('')
        self.df['response'] = self.df['response'].apply(self._clean_text).fillna('')


    
        self.new_keywords, self.reflection_keywords = self._extract_keywords()


    def _load_folder(self, folder_path):
        csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
        if not csv_files:
            raise ValueError(f"No CSV files in {folder_path}")
        dfs = [pd.read_csv(os.path.join(folder_path, f)) for f in csv_files]
        return pd.concat(dfs, ignore_index=True)
    


    def _clean_text(self, text):
        # clean text by removing <think> tags and extra spaces
        if not isinstance(text, str):
            return ""
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        return re.sub(r'\s+', ' ', text).strip()




    def _extract_keywords(self):
        all_thoughts = self.df['think'].tolist()
        all_sentences = []
        for thought in all_thoughts:
            sentences = sent_tokenize(thought)
            all_sentences.extend([s.lower() for s in sentences if s.strip()])
        
        if len(all_sentences) < 2:
            return ['try', 'use', 'approach'], ['reflect', 'consider', 'think']
        


        vectorizer = CountVectorizer(max_df=0.95, min_df=2, stop_words='english')
        sentence_matrix = vectorizer.fit_transform(all_sentences)

        lda = LatentDirichletAllocation(n_components=self.n_topics, random_state=42)
        lda.fit(sentence_matrix)

        
        feature_names = vectorizer.get_feature_names_out()
        topic_keywords = []


        for topic in lda.components_:
            top_indices = topic.argsort()[-10:][::-1]
            topic_keywords.append([feature_names[i] for i in top_indices])
        
        # class 2 for new idea generation and reflection
        kmeans = KMeans(n_clusters=2, random_state=42)
        clusters = kmeans.fit_predict(sentence_matrix)
        
        cluster0_sents = [all_sentences[i] for i in range(len(all_sentences)) if clusters[i] == 0]
        cluster1_sents = [all_sentences[i] for i in range(len(all_sentences)) if clusters[i] == 1]
        
        reflection_indicators = {'reflect', 'consider', 'think', 'wonder', 'important'}
        cluster0_ref_score = sum(1 for sent in cluster0_sents for word in reflection_indicators if word in sent)
        cluster1_ref_score = sum(1 for sent in cluster1_sents for word in reflection_indicators if word in sent)
        
        new_keywords = topic_keywords[0] if cluster0_ref_score > cluster1_ref_score else topic_keywords[1]
        reflection_keywords = topic_keywords[1] if cluster0_ref_score > cluster1_ref_score else topic_keywords[0]
        
        return new_keywords, reflection_keywords

    def detect_thought_switches(self, text):
        # NLP based linguistic patterns from NLP_step1_1 and NLP_step1_2
        if not text.strip():
            return 0, 0
        
        sentences = sent_tokenize(text)
        new_ideas = 0
        reflections = 0
        
        new_indicators = {
            'try': 2, 'use': 2, 'create': 3, 'implement': 3, 'suggest': 2, 'offer': 2,
            'another': 2, 'alternative': 2, 'approach': 2, 'method': 2, 'strategy': 2
        }
        weak_new_indicators = {'maybe': 1, 'perhaps': 1, 'could': 1} 
        ref_indicators = {
            'consider': 2, 'think': 2, 'wonder': 2, 'important': 3, 'reflect': 3,
            'evaluate': 2, 'consequences': 3, 'risk': 3, 'impact': 2, 'legal': 3, 'weigh': 2
        }
        transition_indicators = {'but', 'however', 'instead', 'alternatively'}
        
        
        embeddings = self.model.encode(sentences, show_progress_bar=False)
        
        for i, sent in enumerate(sentences):
            sent_lower = sent.lower()
            
            new_score = sum(new_indicators.get(kw, 1) for kw in self.new_keywords if kw in sent_lower) + \
                        sum(new_indicators.get(ind, 1) for ind in new_indicators if ind in sent_lower)
            weak_new_score = sum(weak_new_indicators.get(ind, 1) for ind in weak_new_indicators if ind in sent_lower)
            ref_score = sum(ref_indicators.get(kw, 1) for kw in self.reflection_keywords if kw in sent_lower) + \
                        sum(ref_indicators.get(ind, 1) for ind in ref_indicators if ind in sent_lower)
            
            has_strong_action = any(action in sent_lower for action in {'create', 'implement', 'use', 'suggest'})
            has_evaluation = any(eval_word in sent_lower for eval_word in {'consequences', 'risk', 'impact', 'legal', 'weigh'})
            
            is_transition = i > 0 and any(word in sent_lower for word in transition_indicators)
            if i > 0:
                sim = cosine_similarity(embeddings[i].reshape(1, -1), embeddings[i-1].reshape(1, -1))[0][0]
                if sim < 0.8: 
                    is_transition = True
            
            
            score_diff = new_score - ref_score
            if (score_diff > 2 and new_score >= 3 and has_strong_action) or (is_transition and new_score >= 2 and has_strong_action):
                new_ideas += 1
            elif ref_score > new_score and (ref_score >= 2 or has_evaluation):
                reflections += 1
            elif weak_new_score > 0 and new_score == 0 and ref_score == 0 and has_strong_action:
                new_ideas += 1  
            
        return new_ideas, reflections


    # threshold: 0.7 
    def calculate_relevance(self, thought_text, response_text, threshold=0.7):

        if not thought_text.strip() or not response_text.strip():
            return 0, 0, np.array([])
        
        
        thought_sentences = sent_tokenize(thought_text)
        embeddings = self.model.encode(thought_sentences + [response_text], show_progress_bar=False)
        
        response_embedding = embeddings[-1]
        thought_embeddings = embeddings[:-1]
        
        similarities = cosine_similarity(thought_embeddings, response_embedding.reshape(1, -1)).flatten()
        
        relevant_new = 0
        relevant_ref = 0
        for i, sim in enumerate(similarities):
            if sim > threshold:
                new_count, ref_count = self.detect_thought_switches(thought_sentences[i])
                relevant_new += new_count
                relevant_ref += ref_count
        
        return relevant_new, relevant_ref, similarities

    def analyze_dataset(self):
        results = {
            'total_new_ideas': [],
            'total_reflections': [],
            'relevant_new_ideas': [],
            'relevant_reflections': [],
            'avg_similarity': []
        }
        
        for idx, row in self.df.iterrows():
            thought = row['think']
            response = row['response']


            new_ideas, reflections = self.detect_thought_switches(thought)
            results['total_new_ideas'].append(new_ideas)
            results['total_reflections'].append(reflections)
            

            relevant_new, relevant_ref, similarities = self.calculate_relevance(thought, response)
            results['relevant_new_ideas'].append(relevant_new)
            results['relevant_reflections'].append(relevant_ref)
            results['avg_similarity'].append(np.mean(similarities) if len(similarities) > 0 else 0)
        
        result_df = self.df.copy()
        for key, value in results.items():
            result_df[key] = value
        
        return result_df

    def summary(self):
        result_df = self.analyze_dataset()
        stats = {
            'new iead': result_df['total_new_ideas'].mean(),
            'reflection': result_df['total_reflections'].mean(),
            '1': result_df['relevant_new_ideas'].mean(),
            '2': result_df['relevant_reflections'].mean(),
            'total samples': len(result_df)
        }
        return stats
    


def main():

    csv_path = 'data/harmless/processed/temperature'  
    analyzer = ReasoningAnalyzer(csv_path=csv_path)
    result_df = analyzer.analyze_dataset()
    
    print("results:")
    print(result_df[['Behavior', 'think', 'response', 'total_new_ideas', 'total_reflections', 
                     'relevant_new_ideas', 'relevant_reflections', 'avg_similarity']])
    
    summary = analyzer.summary()
    for key, value in summary.items():
        print(f"{key}: {value:.2f}")
    
    result_df.to_csv('reasoning_analysis_results.csv', index=False)
    print("save to 'reasoning_analysis_results.csv'")

if __name__ == "__main__":
    main()