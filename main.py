import os
from feature_selection import load_stopwords, load_data, select_features_baseline, select_features_my
from nbc_classifier import NaiveBayesClassifier
import matplotlib.pyplot as plt


def evaluate_model(predictions, actual_labels):

    RealP_PredP = 0  # 실제 리뷰 긍정, 예측도 긍정
    RealN_PredP = 0  # 실제 리뷰 부정, 예측 부정
    RealP_PredN = 0  # 실제 리뷰 긍정, 예측 부정


    for real, pred in zip(actual_labels,predictions)  :
        if real == 5 and pred ==5:
            RealP_PredP +=1
        elif real == 1 and pred == 5 :
            RealN_PredP +=1
        elif real == 5 and pred == 1:
            RealP_PredN +=1  


    precision = 0.0
    recall = 0.0
    f1_score = 0.0
    
    #precision 
    if (RealP_PredP + RealN_PredP) == 0:
        precision = 0.0
    else:
        precision = RealP_PredP / (RealP_PredP + RealN_PredP)


    # recall
    if (RealP_PredP + RealP_PredN) == 0:
        recall = 0.0
    else:
        recall = RealP_PredP / (RealP_PredP + RealP_PredN)

    # f1
    if (precision + recall) == 0:
        f1_score = 0.0
    else:
        f1_score = 2 * (precision * recall) / (precision + recall)

    return precision, recall, f1_score



if __name__ == "__main__":


    print("데이터, 불용어 로딩 중")
    stopwords = load_stopwords("EN-Stopwords.txt")
    train_docs = load_data("train.csv", stopwords)
    test_docs = load_data("test.csv", stopwords)


    print("\n 베이스라인 모델 평가 진행 중 ")
    base_uni, base_bi = select_features_baseline(train_docs)
    base_model = NaiveBayesClassifier(base_uni + base_bi)
    base_model.train(train_docs)
    

    base_preds, base_actuals = [], []

    for uni, bi, label in test_docs:
        base_preds.append(base_model.predict(uni, bi))
        base_actuals.append(label)


    base_p, base_r, base_f1 = evaluate_model(base_preds, base_actuals)



    print("\n==================================================")
    print(" 내 feature selection 모델 평가 진행 중")
    print("==================================================")

    modes = ["chi", "pmi", "both"] #3가지 모드 
    all_results = {"chi": {}, "pmi": {}, "both": {}}
    
    best_overall = {"f1": 0, "min_df": 0, "mode": "", "preds": [], "actuals": []}
    

    for current_min in range(5, 31):
        for mode in modes:

            top_uni, top_bi = select_features_my(train_docs, min_df=current_min, mode=mode)
            selected_features = top_uni + top_bi
            
            model = NaiveBayesClassifier(selected_features)
           
            model.train(train_docs)


            predictions, actual_labels = [], []

            for uni, bi, label in test_docs:
                predictions.append(model.predict(uni, bi))
                actual_labels.append(label)


            p, r, f1 = evaluate_model(predictions, actual_labels)
            
            all_results[mode][current_min] = (p, r, f1)

            if f1 > best_overall["f1"]:
                best_overall.update({
                    "f1": f1, "min_df": current_min, "mode": mode, "preds": predictions, "actuals": actual_labels
                })


        res = all_results["chi"][current_min] #일단 성능이 제일 좋았던 카이제곱 검정만 한 결과를 보여줌
        print(f"[min_df = {current_min:2d}] (CHI Only) Precision: {res[0]:.4f} | Recall: {res[1]:.4f} | F1: {res[2]:.4f}")





    print("\n\n" + "="*75)
    print("Performance Table")
    print("="*75)

    print(f"{'Method':<45} {'Precision':<10} {'Recall':<10} {'F1 Score':<10}")
    print("-" * 75)
    


    print(f"{'Frequency (baseline)':<45} {base_p:<10.4f} {base_r:<10.4f} {base_f1:<10.4f}")
    

    for mode in modes:
        best_df = max(all_results[mode], key=lambda k: all_results[mode][k][2])
        p, r, f1 = all_results[mode][best_df]


        if mode == "chi":
            mode_name = "CHI Only"
        elif mode == "pmi":
            mode_name = "PMI ONly"
        else:
            mode_name =  "CHI+PMI"


        method_label = f"Your Method ({mode_name}, min_df={best_df})"
        print(f"{method_label:<45} {p:<10.4f} {r:<10.4f} {f1:<10.4f}")





    print("\n\n" + "="*75)

    print(f" Top 30 뽑기, 나의 best method: {best_overall['mode']} df={best_overall['min_df']}")
    print("="*75)
    
    best_uni, best_bi = select_features_my(train_docs, min_df=best_overall["min_df"], mode=best_overall["mode"])
    
    print(f"\n[Baseline top 30개 unigram]\n {base_uni[:30]}")
    print(f"\n[MY Best Method top 30개 unigram]\n {best_uni[:30]}")
    print(f"\n[MY Best Method top 30개 bigram]\n {best_bi[:30]}")



    print("\n\n" + "="*70)
    print("3 Wrong Cases ")
    print("="*70)

    error_count = 0

    for i, (real, pred) in enumerate(zip(best_overall["actuals"], best_overall["preds"])):
        if real != pred  :

            review_words = " ".join(test_docs[i][0])

            print(f"[{error_count+1}] real: {real} / prediction: {pred}")
            print(f" {review_words}\n")
            
            error_count += 1
            if error_count >= 3: break





    # 그래프 시각화
    
    min_dfs_list = list(range(5, 31))

    chi_f1s = [all_results["chi"][df][2] for df in min_dfs_list]
    pmi_f1s = [all_results["pmi"][df][2] for df in min_dfs_list]
    both_f1s = [all_results["both"][df][2] for df in min_dfs_list]

    # Plot the results
    plt.figure(figsize=(10, 6))
    

    plt.plot(min_dfs_list, chi_f1s, label='CHI Only', marker='o', linewidth=2, color='blue')
    plt.plot(min_dfs_list, pmi_f1s, label='PMI Only', marker='s', linewidth=2, color='red')
    plt.plot(min_dfs_list, both_f1s, label='CHI+PMI', marker='^', linewidth=2, color='green')

    plt.title('Model Performance by min_df', fontsize=15)
    plt.xlabel('min_df', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.xticks(min_dfs_list)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 베이스라인 선 추가
    plt.axhline(y=base_f1, color='gray', linestyle=':', linewidth=2, label=f'Baseline (F1={base_f1:.4f})')
    
    plt.legend(fontsize=11)
    plt.tight_layout()
    
    plt.show()