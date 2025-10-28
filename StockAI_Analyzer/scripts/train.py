#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StockAI Analyzer - Training Script
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pickle
import os

def load_data(data_file='data/processed.npz'):
    """데이터 로드"""
    data = np.load(data_file, allow_pickle=True)
    return data

def train_fold(X, y, train_idx, valid_idx, fold_num, models_dir='models'):
    """단일 fold 훈련"""
    print(f"\nFold {fold_num} 훈련 중...")
    
    # 데이터 분할
    X_train = X[train_idx[0]:train_idx[1]]
    y_train = y[train_idx[0]:train_idx[1]]
    X_valid = X[valid_idx[0]:valid_idx[1]]
    y_valid = y[valid_idx[0]:valid_idx[1]]
    
    # 표준화 (train에서만 fit)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)
    
    # 모델 훈련
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    # 검증 정확도
    val_acc = model.score(X_valid_scaled, y_valid)
    print(f"  검증 정확도: {val_acc:.4f}")
    
    # 모델 저장 (scaler 포함)
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, f'fold_{fold_num}.pkl')
    
    with open(model_path, 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler}, f)
    
    print(f"  모델 저장: {model_path}")
    
    return {
        'model': model,
        'scaler': scaler,
        'val_acc': val_acc
    }

def main():
    """메인 실행 함수"""
    print("StockAI Analyzer - Training")
    print("=" * 50)
    
    # 데이터 로드
    data = load_data()
    X = data['X']
    y = data['y']
    
    # 3개 fold 훈련
    train_idx = tuple(data['train_idx'])
    valid_idx = tuple(data['valid_idx'])
    test_idx = tuple(data['test_idx'])
    
    results = []
    for fold in range(3):
        # 슬라이딩 윈도우 생성
        total_size = train_idx[1] - train_idx[0] + valid_idx[1] - valid_idx[0]
        window_size = total_size // 3
        
        start = train_idx[0] + fold * window_size
        end = start + window_size
        
        fold_train_idx = (start, start + int(window_size * 0.8))
        fold_valid_idx = (fold_train_idx[1], start + window_size)
        
        result = train_fold(X, y, fold_train_idx, fold_valid_idx, fold)
        results.append(result)
    
    # 평균 검증 정확도
    avg_val_acc = np.mean([r['val_acc'] for r in results])
    print(f"\n평균 검증 정확도: {avg_val_acc:.4f}")
    print("훈련 완료!")

if __name__ == "__main__":
    main()
