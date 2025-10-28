#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StockAI Analyzer - Data Preparation Script
"""

import numpy as np
import pandas as pd
import os

def calculate_rsi(prices, period=14):
    """RSI 계산"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def prepare_data(input_file='data/005930.csv', output_file='data/processed.npz'):
    """
    데이터 준비 및 피처 생성
    
    Args:
        input_file: 입력 CSV 파일 경로
        output_file: 출력 NPZ 파일 경로
    """
    # 데이터 로드
    print(f"데이터 로드: {input_file}")
    df = pd.read_csv(input_file)
    
    # 날짜 변환
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    # 최근 400개만 사용
    df = df.tail(400).reset_index(drop=True)
    
    # 피처 생성
    # 1. logret (로그 수익률)
    df['logret'] = np.log(df['close'] / df['close'].shift(1))
    
    # 2. 이동평균
    df['ma5'] = df['close'].rolling(window=5).mean()
    df['ma20'] = df['close'].rolling(window=20).mean()
    
    # 3. RSI
    df['rsi14'] = calculate_rsi(df['close'], period=14)
    
    # 4. 변동성 (20일 표준편차)
    df['vol20'] = df['logret'].rolling(window=20).std()
    
    # 결측치 제거
    df = df.dropna().reset_index(drop=True)
    
    # 라벨 생성 (다음날 종가 상승 여부)
    df['label'] = (df['close'].shift(-1) > df['close']).astype(int)
    
    # 마지막 행 제거 (라벨 없음)
    df = df.iloc[:-1].reset_index(drop=True)
    
    # 피처 선택
    feature_cols = ['logret', 'ma5', 'ma20', 'rsi14', 'vol20']
    X = df[feature_cols].values
    y = df['label'].values
    
    # 슬라이딩 3분할을 위한 인덱스 경계 계산
    n_samples = len(df)
    train_size = int(0.6 * n_samples)
    valid_size = int(0.2 * n_samples)
    test_size = n_samples - train_size - valid_size
    
    train_idx = (0, train_size)
    valid_idx = (train_size, train_size + valid_size)
    test_idx = (train_size + valid_size, n_samples)
    
    print(f"\n데이터 통계:")
    print(f"  총 샘플: {n_samples}개")
    print(f"  훈련: {train_idx[0]}~{train_idx[1]} ({train_idx[1] - train_idx[0]}개)")
    print(f"  검증: {valid_idx[0]}~{valid_idx[1]} ({valid_idx[1] - valid_idx[0]}개)")
    print(f"  테스트: {test_idx[0]}~{test_idx[1]} ({test_idx[1] - test_idx[0]}개)")
    
    # 저장
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    np.savez(
        output_file,
        X=X,
        y=y,
        train_idx=train_idx,
        valid_idx=valid_idx,
        test_idx=test_idx,
        feature_cols=feature_cols,
        dates=df['date'].values
    )
    
    print(f"\n데이터 저장 완료: {output_file}")
    
    return {
        'X': X,
        'y': y,
        'train_idx': train_idx,
        'valid_idx': valid_idx,
        'test_idx': test_idx,
        'feature_cols': feature_cols
    }

def main():
    """메인 실행 함수"""
    print("StockAI Analyzer - Data Preparation")
    print("=" * 50)
    
    # 데이터 준비
    result = prepare_data()
    
    print("\n준비 완료!")

if __name__ == "__main__":
    main()

