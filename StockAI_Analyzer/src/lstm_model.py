#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StockAI Analyzer - LSTM Model Implementation
LSTM 기반 개별 종목 가격 예측 모델

Functions:
- create_lstm_model: LSTM 모델 생성
- train_lstm_model: LSTM 모델 훈련
- evaluate_model: 모델 평가
- predict_price_direction: 가격 방향 예측
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Tuple, List
import warnings
warnings.filterwarnings('ignore')

def create_lstm_model(input_shape: Tuple[int, int], 
                     config: Dict[str, Any] = None) -> tf.keras.Model:
    """
    LSTM 모델 생성
    
    Args:
        input_shape: 입력 데이터 형태 (sequence_length, n_features)
        config: 모델 설정 딕셔너리
        
    Returns:
        컴파일된 LSTM 모델
    """
    if config is None:
        config = {
            'lstm_units': [64, 32],
            'dropout_rate': 0.2,
            'learning_rate': 0.001,
            'batch_normalization': True
        }
    
    model = Sequential()
    
    # 첫 번째 LSTM 레이어
    model.add(LSTM(
        units=config['lstm_units'][0],
        return_sequences=True,
        input_shape=input_shape
    ))
    model.add(Dropout(config['dropout_rate']))
    
    if config['batch_normalization']:
        model.add(BatchNormalization())
    
    # 두 번째 LSTM 레이어
    model.add(LSTM(
        units=config['lstm_units'][1],
        return_sequences=False
    ))
    model.add(Dropout(config['dropout_rate']))
    
    if config['batch_normalization']:
        model.add(BatchNormalization())
    
    # 출력 레이어
    model.add(Dense(1, activation='sigmoid'))
    
    # 모델 컴파일
    optimizer = Adam(learning_rate=config['learning_rate'])
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_lstm_model(model: tf.keras.Model,
                    X_train: np.ndarray, y_train: np.ndarray,
                    X_valid: np.ndarray, y_valid: np.ndarray,
                    config: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    LSTM 모델 훈련
    
    Args:
        model: 훈련할 모델
        X_train, y_train: 훈련 데이터
        X_valid, y_valid: 검증 데이터
        config: 훈련 설정
        
    Returns:
        훈련 결과 딕셔너리
    """
    if config is None:
        config = {
            'epochs': 100,
            'batch_size': 32,
            'patience': 15,
            'min_delta': 0.001,
            'reduce_lr_patience': 10,
            'reduce_lr_factor': 0.5
        }
    
    # 콜백 설정
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=config['patience'],
            min_delta=config['min_delta'],
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=config['reduce_lr_factor'],
            patience=config['reduce_lr_patience'],
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # 클래스 불균형 처리
    class_weights = None
    if len(np.unique(y_train)) == 2:
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y_train)
        class_weights = compute_class_weight(
            'balanced',
            classes=classes,
            y=y_train
        )
        class_weights = dict(zip(classes, class_weights))
    
    # 모델 훈련
    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    return {
        'model': model,
        'history': history,
        'class_weights': class_weights
    }

def evaluate_model(model: tf.keras.Model,
                  X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """
    모델 평가
    
    Args:
        model: 평가할 모델
        X_test, y_test: 테스트 데이터
        
    Returns:
        평가 지표 딕셔너리
    """
    # 예측
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    # 평가 지표 계산
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1_score': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
        'mae': np.mean(np.abs(y_test - y_pred_proba.flatten())),
        'mape': np.mean(np.abs((y_test - y_pred_proba.flatten()) / (y_test + 1e-8))) * 100
    }
    
    return metrics

def predict_price_direction(model: tf.keras.Model,
                          X: np.ndarray,
                          threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    가격 방향 예측
    
    Args:
        model: 예측할 모델
        X: 입력 데이터
        threshold: 분류 임계값
        
    Returns:
        예측 확률과 예측 클래스
    """
    y_pred_proba = model.predict(X, verbose=0)
    y_pred = (y_pred_proba > threshold).astype(int).flatten()
    
    return y_pred_proba.flatten(), y_pred

def create_sequences(data: np.ndarray, 
                   sequence_length: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """
    시계열 데이터를 시퀀스로 변환
    
    Args:
        data: 시계열 데이터
        sequence_length: 시퀀스 길이
        
    Returns:
        X, y 시퀀스
    """
    X, y = [], []
    
    for i in range(sequence_length, len(data)):
        X.append(data[i-sequence_length:i])
        y.append(data[i])
    
    return np.array(X), np.array(y)

def prepare_stock_data(symbol: str,
                      start_date: str = '2024-01-01',
                      end_date: str = '2024-12-31',
                      sequence_length: int = 30) -> Dict[str, Any]:
    """
    주식 데이터 준비
    
    Args:
        symbol: 종목 코드
        start_date: 시작 날짜
        end_date: 종료 날짜
        sequence_length: 시퀀스 길이
        
    Returns:
        준비된 데이터 딕셔너리
    """
    # 샘플 데이터 생성 (실제로는 yfinance 등 사용)
    np.random.seed(42)
    dates = pd.date_range(start_date, end_date, freq='D')
    
    # 가격 데이터 생성 (랜덤 워크)
    price = 100
    prices = []
    volumes = []
    
    for _ in range(len(dates)):
        price += np.random.normal(0, 0.02) * price
        prices.append(max(price, 1))  # 최소 가격 1
        volumes.append(np.random.randint(1000000, 10000000))
    
    df = pd.DataFrame({
        'date': dates,
        'close': prices,
        'volume': volumes
    })
    
    # 수익률 계산
    df['returns'] = df['close'].pct_change()
    df['price_change'] = df['close'].diff()
    
    # 라벨 생성 (상승/하락)
    df['direction'] = (df['price_change'] > 0).astype(int)
    
    # 결측치 제거
    df = df.dropna()
    
    # 피처 선택
    feature_cols = ['close', 'volume', 'returns']
    features = df[feature_cols].values
    
    # 정규화
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # 시퀀스 생성
    X, y = create_sequences(features_scaled, sequence_length)
    
    # 데이터 분할
    train_size = int(0.7 * len(X))
    valid_size = int(0.15 * len(X))
    
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_valid = X[train_size:train_size+valid_size]
    y_valid = y[train_size:train_size+valid_size]
    X_test = X[train_size+valid_size:]
    y_test = y[train_size+valid_size:]
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_valid': X_valid,
        'y_valid': y_valid,
        'X_test': X_test,
        'y_test': y_test,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'original_df': df
    }

def plot_training_history(history: tf.keras.callbacks.History,
                         save_path: str = None) -> None:
    """
    훈련 히스토리 시각화
    
    Args:
        history: 훈련 히스토리
        save_path: 저장 경로
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # Accuracy
    ax2.plot(history.history['accuracy'], label='Training Accuracy')
    ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def main():
    """테스트용 메인 함수"""
    print("StockAI Analyzer - LSTM Model 테스트")
    print("=" * 50)
    
    # 데이터 준비
    print("데이터 준비 중...")
    data = prepare_stock_data('005930', sequence_length=30)
    
    print(f"데이터 준비 완료:")
    print(f"   - 훈련: {len(data['X_train'])}개")
    print(f"   - 검증: {len(data['X_valid'])}개")
    print(f"   - 테스트: {len(data['X_test'])}개")
    print(f"   - 피처 형태: {data['X_train'].shape}")
    
    # 모델 생성
    print("\nLSTM 모델 생성 중...")
    model = create_lstm_model(
        input_shape=(data['X_train'].shape[1], data['X_train'].shape[2])
    )
    
    print(f"모델 구조:")
    model.summary()
    
    # 모델 훈련
    print("\n모델 훈련 중...")
    training_config = {
        'epochs': 50,
        'batch_size': 32,
        'patience': 10
    }
    
    training_result = train_lstm_model(
        model,
        data['X_train'], data['y_train'],
        data['X_valid'], data['y_valid'],
        training_config
    )
    
    # 모델 평가
    print("\n모델 평가 중...")
    metrics = evaluate_model(training_result['model'], data['X_test'], data['y_test'])
    
    print(f"평가 결과:")
    print(f"   - Accuracy: {metrics['accuracy']:.4f}")
    print(f"   - Precision: {metrics['precision']:.4f}")
    print(f"   - Recall: {metrics['recall']:.4f}")
    print(f"   - F1-Score: {metrics['f1_score']:.4f}")
    print(f"   - ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"   - MAE: {metrics['mae']:.4f}")
    print(f"   - MAPE: {metrics['mape']:.2f}%")
    
    # 훈련 히스토리 시각화
    plot_training_history(training_result['history'])
    
    print("\nStockAI Analyzer 테스트 완료!")
    
    return {
        'model': training_result['model'],
        'metrics': metrics,
        'data': data
    }

if __name__ == "__main__":
    result = main()
