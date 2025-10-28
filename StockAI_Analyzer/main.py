#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StockAI Analyzer - Main Entry Point
LSTM 기반 개별 종목 가격 예측 시스템

Usage:
    python main.py --mode train --symbol 005930
    python main.py --mode predict --symbol 005930
"""

import argparse
import os
import sys
import json
import yaml
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 프로젝트 루트를 Python 경로에 추가
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

def load_config(config_path: str = "config.yaml") -> dict:
    """설정 파일 로드"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print(f"설정 파일 로드 완료: {config_path}")
        return config
    except Exception as e:
        print(f"설정 파일 로드 실패: {e}")
        return {}

def train_model(symbol: str, config: dict) -> dict:
    """모델 훈련"""
    print(f"\n{symbol} 모델 훈련 시작...")
    
    from src.lstm_model import (
        create_lstm_model, train_lstm_model, evaluate_model,
        prepare_stock_data
    )
    
    # 데이터 준비
    data_config = {
        'start_date': config.get('data', {}).get('start_date', '2024-01-01'),
        'end_date': config.get('data', {}).get('end_date', '2024-12-31'),
        'sequence_length': config.get('model', {}).get('sequence_length', 30)
    }
    
    data = prepare_stock_data(symbol, **data_config)
    
    print(f"데이터 준비 완료:")
    print(f"   - 훈련: {len(data['X_train'])}개")
    print(f"   - 검증: {len(data['X_valid'])}개")
    print(f"   - 테스트: {len(data['X_test'])}개")
    
    # 모델 생성
    model_config = {
        'lstm_units': config.get('model', {}).get('lstm_units', [64, 32]),
        'dropout_rate': config.get('model', {}).get('dropout_rate', 0.2),
        'learning_rate': config.get('model', {}).get('learning_rate', 0.001),
        'batch_normalization': config.get('model', {}).get('batch_normalization', True)
    }
    
    model = create_lstm_model(
        input_shape=(data['X_train'].shape[1], data['X_train'].shape[2]),
        config=model_config
    )
    
    # 모델 훈련
    training_config = {
        'epochs': config.get('train', {}).get('epochs', 100),
        'batch_size': config.get('train', {}).get('batch_size', 32),
        'patience': config.get('train', {}).get('early_stopping_patience', 15)
    }
    
    training_result = train_lstm_model(
        model,
        data['X_train'], data['y_train'],
        data['X_valid'], data['y_valid'],
        training_config
    )
    
    # 모델 평가
    metrics = evaluate_model(training_result['model'], data['X_test'], data['y_test'])
    
    print(f"훈련 완료:")
    print(f"   - Accuracy: {metrics['accuracy']:.4f}")
    print(f"   - F1-Score: {metrics['f1_score']:.4f}")
    print(f"   - ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"   - MAE: {metrics['mae']:.4f}")
    print(f"   - MAPE: {metrics['mape']:.2f}%")
    
    # 모델 저장
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_dir = f"models/{symbol}_{timestamp}"
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "model.h5")
    training_result['model'].save(model_path)
    
    # 결과 저장
    results = {
        'symbol': symbol,
        'timestamp': timestamp,
        'metrics': metrics,
        'config': config,
        'model_path': model_path
    }
    
    results_path = os.path.join(model_dir, "results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n결과 저장 완료: {model_dir}")
    
    return results

def predict_stock(symbol: str, model_path: str) -> dict:
    """주가 예측"""
    print(f"\n{symbol} 예측 시작...")
    
    from src.lstm_model import prepare_stock_data
    import tensorflow as tf
    
    # 모델 로드
    model = tf.keras.models.load_model(model_path)
    
    # 데이터 준비
    data = prepare_stock_data(symbol)
    
    # 예측 수행
    predictions = model.predict(data['X_test'], verbose=0)
    
    print(f"예측 완료: {len(predictions)}개")
    
    # 방향 정확도 계산
    directions = (predictions > 0.5).astype(int).flatten()
    actual_directions = data['y_test']
    accuracy = (directions == actual_directions).mean()
    
    print(f"방향 정확도: {accuracy:.4f}")
    
    return {
        'predictions': predictions.tolist(),
        'direction_accuracy': float(accuracy)
    }

def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description='StockAI Analyzer - LSTM 기반 주가 예측')
    parser.add_argument('--mode', choices=['train', 'predict'], default='train',
                       help='실행 모드')
    parser.add_argument('--symbol', default='005930', help='종목 코드')
    parser.add_argument('--model_path', help='모델 경로 (predict 모드)')
    parser.add_argument('--config', default='config.yaml', help='설정 파일 경로')
    
    args = parser.parse_args()
    
    print("StockAI Analyzer - LSTM 기반 주가 예측")
    print("=" * 60)
    print(f"실행 모드: {args.mode}")
    print(f"종목: {args.symbol}")
    
    # 설정 로드
    config = load_config(args.config)
    if not config:
        # 기본 설정
        config = {
            'data': {
                'start_date': '2024-01-01',
                'end_date': '2024-12-31'
            },
            'model': {
                'sequence_length': 30,
                'lstm_units': [64, 32],
                'dropout_rate': 0.2,
                'learning_rate': 0.001
            },
            'train': {
                'epochs': 100,
                'batch_size': 32,
                'early_stopping_patience': 15
            }
        }
    
    try:
        if args.mode == 'train':
            # 모델 훈련
            results = train_model(args.symbol, config)
            print(f"\n훈련 완료!")
            
        elif args.mode == 'predict':
            # 주가 예측
            if not args.model_path:
                print("오류: predict 모드에서는 --model_path가 필요합니다.")
                return
            
            results = predict_stock(args.symbol, args.model_path)
            print(f"\n예측 완료!")
            
    except KeyboardInterrupt:
        print("\n사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n실행 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

