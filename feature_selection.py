import csv
from collections import Counter
import os
import math



def load_stopwords(filepath):

    stopwords = set()
        
    with open(filepath, 'r', encoding='utf-8') as file:
        for line in file :
            word = line.strip().lower()

            if word:
                stopwords.add(word)


    return stopwords



def preprocess_text(text, stopwords):

    text = text.lower()

    special_chars = r"""!"#$%&'()*+,-./:;<=>?@[\]^`{|}~"""
    
    for char in text:
        if char in special_chars:
            text = text.replace(char, "")

    tokens = []
    tokens = text.split()
    

    negation_words = {"not", "never", "no", "cannot", "none", "neither"} 
    middle_tokens = []

    i = 0
    while i < len(tokens):

        if tokens[i] in negation_words and i+1< len(tokens) :
            middle_tokens.append(tokens[i])
            tokens[i+1] = tokens[i+1] + "_NEG"
        else:
            middle_tokens.append(tokens[i])

        i +=1


    
    final_tokens = []

    for i in middle_tokens:
        if i.endswith("_NEG") or (i not in stopwords)  :
            final_tokens.append(i)

    unigrams = final_tokens
    bigrams = []

    i = 0
    for i in range(len(final_tokens)-1):
        words = final_tokens[i] +" "+final_tokens[i+1]
        bigrams.append(words)

    return unigrams, bigrams





def load_data(filepath, stopwords):
 
    documents = [] 
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader) 
        

        for row in reader:
            label = int(row[0])
            text = row[1]
            
            unigrams, bigrams = preprocess_text(text, stopwords)
            
            documents.append((unigrams, bigrams, label))

    return documents




def select_features_baseline(documents):

    unigram_counts = Counter()
    bigram_counts = Counter()
    

    for uni, bi, label in documents:
            unigram_counts.update(uni)
            bigram_counts.update(bi)


    top_700_unigrams = []
    top_300_bigrams = []

    for word, count in unigram_counts.most_common(700):
        top_700_unigrams.append(word)



    for word, count in bigram_counts.most_common(300):
        top_300_bigrams.append(word)
        
    
    return top_700_unigrams, top_300_bigrams




def select_features_my(documents, min_df, mode = "chi"):

    pos_number = 0  
    neg_number = 0  
    
    pos_df = Counter() # A
    neg_df = Counter() # C


    for uni, bi, label in documents  :

        unique_words = set(uni + bi)
        
        if label == 5:
            pos_number += 1
            pos_df.update(unique_words)
            
        else:
            neg_number += 1
            neg_df.update(unique_words)
            
    total_df = pos_df + neg_df 

    

    candidate_words = []

    for word, count in total_df.items():
        if count >= min_df:
            candidate_words.append(word)
    

    chi_scores = {}
    pmi_scores = {}
    
    N = pos_number + neg_number  

    for word in candidate_words:
        A = pos_df.get(word, 0)
        C = neg_df.get(word, 0)
        B = pos_number - A
        D = neg_number - C
        
 
        chi_num = N * ((A*D) - (B * C)) **2
        chi_den = (A + B) *(C + D) * (A + C) *(B + D)
        
        chi_scores[word] = chi_num / chi_den

        
        pmi_pos = math.log2( ((A + 1) * N) / ((A + C + 1) * pos_number) )
        
        pmi_neg = math.log2( ((C + 1) * N) / ((A + C + 1) * neg_number) )
        
        pmi_scores[word] = max(pmi_pos, pmi_neg)


    
    sorted_by_chi = sorted(chi_scores.keys(), key=lambda w: chi_scores[w], reverse=True)
    sorted_by_pmi = sorted(pmi_scores.keys(), key=lambda w: pmi_scores[w], reverse=True)
    
   
    chi_ranks = {word: rank for rank, word in enumerate(sorted_by_chi)}
    pmi_ranks = {word: rank for rank, word in enumerate(sorted_by_pmi)}
    

    final_ranks = {}

    for word in candidate_words: # mode에 따라 랭킹 산출 방법 다르게로 
        if mode == "both":
            final_ranks[word] = chi_ranks[word] + pmi_ranks[word]
        elif mode == "pmi":
            final_ranks[word] = pmi_ranks[word]
        else: # chi 일때
            final_ranks[word] = chi_ranks[word]
        



    unigrams = []
    bigrams = []
    for word in candidate_words:
        if " " in word:  
            bigrams.append(word)
        else:            
            unigrams.append(word)
   
            
    sorted_unigrams = sorted(unigrams, key=lambda w: final_ranks[w])
    sorted_bigrams = sorted(bigrams, key=lambda w: final_ranks[w])
    
    top_uni = sorted_unigrams[:700]
    top_bi = sorted_bigrams[:300]
    
    return top_uni, top_bi





