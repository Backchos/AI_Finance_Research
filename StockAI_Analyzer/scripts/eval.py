#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StockAI Analyzer - Evaluation Script
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

def load_data(data_file='data/processed.npz'):
    """데이터 로드"""
    data = np.load(data_file, allow_pickle=True)
    return data

def load_models(models_dir='models', n_folds=3):
    """모든 fold 모델 로드"""
    models = []
    for fold in range(n_folds):
        model_path = os.path.join(models_dir, f'fold_{fold}.pkl')
        with open(model_path, 'rb') as f:
            models.append(pickle.load(f))
    return models

def evaluate_models(X, y, models, train_idx, valid_idx, test_idx):
    """모델 평가"""
    print("모델 평가 중...")
    
    # 테스트 데이터
    X_test = X[test_idx[0]:test_idx[1]]
    y_test = y[test_idx[0]:test_idx[1]]
    
    # 각 fold별 예측
    all_predictions = []
    
    for fold, model_data in enumerate(models):
        model = model_data['model']
        scaler = model_data['scaler']
        
        # 표준화
        X_test_scaled = scaler.transform(X_test)
        
        # 예측 (확률)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        all_predictions.append(y_pred_proba)
        print(f"  Fold {fold}: 예측 완료")
    
    # 평균 확률
    y_pred_proba_avg = np.mean(all_predictions, axis=0)
    y_pred = (y_pred_proba_avg > 0.5).astype(int)
    
    # Direction Accuracy
    accuracy = np.mean(y_pred == y_test)
    
    print(f"\n전체 평균 정확도: {accuracy:.4f}")
    
    return {
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba_avg,
        'accuracy': accuracy
    }

def plot_predictions(X, y_test, y_pred, dates, test_idx, save_path='docs/result_overview.png'):
    """예측 결과 시각화 (최근 100일)"""
    print(f"\n그래프 생성 중...")
    
    # 최근 100일만
    recent_100_start = max(0, len(y_test) - 100)
    recent_100_end = len(y_test)
    
    y_test_recent = y_test[recent_100_start:recent_100_end]
    y_pred_recent = y_pred[recent_100_start:recent_100_end]
    y_pred_proba_recent = y_pred[recent_100_start:recent_100_end]
    
    # 날짜 추출
    dates_recent = dates[test_idx[0] + recent_100_start:test_idx[0] + recent_100_end]
    
    # 그래프 생성
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # 실제 라벨
    ax.plot(range(len(y_test_recent)), y_test_recent, 
            label='Actual (True=1, False=0)', marker='o', markersize=3, alpha=0.6)
    
    # 예측 라벨
    ax.plot(range(len(y_pred_recent)), y_pred_recent,
            label='Predicted (Prob>0.5)', marker='x', markersize=4, alpha=0.8)
    
    # 확률
    ax.plot(range(len(y_pred_proba_recent)), y_pred_proba_recent,
            label='Predicted Probability', linestyle='--', alpha=0.5)
    
    ax.set_xlabel('Days (Recent 100)')
    ax.set_ylabel('Value')
    ax.set_title('Stock Direction Prediction (Recent 100 Days)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 저장
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"그래프 저장: {save_path}")
    
    plt.close()

def main():
    """메인 실행 함수"""
    print("StockAI Analyzer - Evaluation")
    print("=" * 50)
    
    # 데이터 로드
    data = load_data()
    X = data['X']
    y = data['y']
    dates = data['dates']
    
    train_idx = tuple(data['train_idx'])
    valid_idx = tuple(data['valid_idx'])
    test_idx = tuple(data['test_idx'])
    
    # 모델 로드
    models = load_models()
    
    # 평가
    results = evaluate_models(X, y, models, train_idx, valid_idx, test_idx)
    
    # 시각화
    plot_predictions(
        X, results['y_test'], results['y_pred'], 
        dates, test_idx
    )
    
    print("\n평가 완료!")

if __name__ == "__main__":
    main()

