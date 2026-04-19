import math
from collections import defaultdict
from collections import Counter




class NaiveBayesClassifier:

    def __init__(self, selected_features):

        self.features = set(selected_features)
        
        self.prior_prob = {}  # 기본적 긍정 부정 확률
        self.word_prob = {}   # 긍정 부정 당 단어확률



    def train(self, train_docs):
 
        pos_count = 0
        neg_count = 0

        for uni, bi, label in train_docs:
            if(label == 5):
                pos_count +=1
            else:
                neg_count +=1

        pos_prob = pos_count / len(train_docs)
        neg_prob = neg_count / len(train_docs)

        self.prior_prob["positive"] = math.log(pos_prob)
        self.prior_prob["negative"] = math.log(neg_prob)
        
        

        pos_counts = Counter()
        neg_counts = Counter()
        
        for uni, bi, label in train_docs:
            train_words = uni + bi
            filter_words = []

            for word in train_words:
                if word in self.features:
                    filter_words.append(word)

            if(label == 5):
                pos_counts.update(filter_words)
            else:
                neg_counts.update(filter_words)



        
        self.word_prob["positive"] = {}
        self.word_prob["negative"] = {}

        V = len(self.features)
        pos_total = sum(pos_counts.values())
        neg_total = sum(neg_counts.values())


        for word in self.features:

            pos_word_count = pos_counts.get(word, 0)
            pos_prob = (pos_word_count + 1) / (pos_total + V)
            self.word_prob["positive"][word] = math.log(pos_prob)

            neg_word_count = neg_counts.get(word, 0)
            neg_prob = (neg_word_count + 1) / (neg_total + V)
            self.word_prob["negative"][word] = math.log(neg_prob)




    def predict(self, unigrams, bigrams):

        test_words = unigrams + bigrams
        

        pos_score = self.prior_prob["positive"]
        neg_score = self.prior_prob["negative"]


        for word in test_words  :
            if word in self.features:

                pos_score += self.word_prob["positive"][word]
                neg_score += self.word_prob["negative"][word]



        if(pos_score > neg_score):
            return 5 #positive
        else:
            return 1 #negative



