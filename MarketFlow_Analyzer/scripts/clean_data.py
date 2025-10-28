#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MarketFlow Analyzer - Data Cleaning Script
데이터 정리 및 검증 유틸리티

Usage:
    python clean_data.py --data_dir data/raw
"""

import argparse
import pandas as pd
import os
import json
import numpy as np
from typing import Dict, Any
import warnings
warnings.filterwarnings('ignore')

def clean_stock_data(df: pd.DataFrame, symbol: str) -> Dict[str, Any]:
    """
    주식 데이터 정리 및 검증
    
    Args:
        df: 데이터프레임
        symbol: 종목 코드
        
    Returns:
        정리 결과 및 통계
    """
    original_length = len(df)
    result = {
        'symbol': symbol,
        'original_rows': original_length,
        'cleaned_rows': 0,
        'dropped_rows': 0,
        'issues': []
    }
    
    # 1. 결측치 확인
    missing_cols = df.columns[df.isnull().any()].tolist()
    if missing_cols:
        result['issues'].append(f"결측치 발견: {missing_cols}")
    
    # 2. 음수값 확인
    numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'trading_value']
    negative_cols = []
    for col in numeric_cols:
        if col in df.columns and (df[col] < 0).any():
            negative_cols.append(col)
    
    if negative_cols:
        result['issues'].append(f"음수값 발견: {negative_cols}")
    
    # 3. 이상치 제거 (0보다 작은 가격)
    df_cleaned = df.copy()
    for col in numeric_cols:
        if col in df_cleaned.columns:
            df_cleaned = df_cleaned[df_cleaned[col] >= 0]
    
    # 4. 중복 확인
    duplicates = df_cleaned.duplicated().sum()
    if duplicates > 0:
        result['issues'].append(f"중복 행: {duplicates}개")
        df_cleaned = df_cleaned.drop_duplicates()
    
    # 5. 날짜 순서 확인
    if 'date' in df_cleaned.columns:
        df_cleaned = df_cleaned.sort_values('date')
    
    result['cleaned_rows'] = len(df_cleaned)
    result['dropped_rows'] = original_length - len(df_cleaned)
    
    return result

def clean_all_data(data_dir: str = "data/raw") -> Dict[str, Any]:
    """모든 데이터 정리"""
    results = {}
    
    # CSV 파일 찾기
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    print(f"데이터 정리 시작: {len(csv_files)}개 파일")
    
    for csv_file in csv_files:
        symbol = csv_file.replace('.csv', '')
        filepath = os.path.join(data_dir, csv_file)
        
        try:
            df = pd.read_csv(filepath)
            result = clean_stock_data(df, symbol)
            results[symbol] = result
            
            print(f"  {symbol}: {result['original_rows']} -> {result['cleaned_rows']} 행")
            
            if result['issues']:
                for issue in result['issues']:
                    print(f"    - {issue}")
                    
        except Exception as e:
            print(f"  {symbol}: 오류 발생 - {e}")
            results[symbol] = {
                'symbol': symbol,
                'error': str(e)
            }
    
    return results

def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description='MarketFlow Analyzer - Data Cleaning')
    parser.add_argument('--data_dir', default='data/raw', help='데이터 디렉토리')
    parser.add_argument('--output', default='cleaning_report.json', help='리포트 저장 경로')
    
    args = parser.parse_args()
    
    print("MarketFlow Analyzer - Data Cleaning")
    print("=" * 50)
    
    results = clean_all_data(args.data_dir)
    
    # 리포트 저장
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n리포트 저장: {args.output}")
    
    # 요약
    total_original = sum(r.get('original_rows', 0) for r in results.values())
    total_cleaned = sum(r.get('cleaned_rows', 0) for r in results.values())
    total_dropped = total_original - total_cleaned
    
    print(f"전체: {total_original} -> {total_cleaned} 행 (제거: {total_dropped})")

if __name__ == "__main__":
    main()
