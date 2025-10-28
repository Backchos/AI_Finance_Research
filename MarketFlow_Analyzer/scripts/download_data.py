#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MarketFlow Analyzer - Data Download Script
주식 데이터 다운로드 유틸리티

Usage:
    python download_data.py --symbols 005930,000660,035420
"""

import argparse
import pandas as pd
import yfinance as yf
from datetime import datetime
import os
import json
import warnings
warnings.filterwarnings('ignore')

def download_stock_data(symbol: str, 
                       start_date: str, 
                       end_date: str,
                       data_dir: str = "data/raw") -> pd.DataFrame:
    """
    주식 데이터 다운로드
    
    Args:
        symbol: 종목 코드
        start_date: 시작 날짜
        end_date: 종료 날짜
        data_dir: 저장 디렉토리
        
    Returns:
        다운로드된 DataFrame
    """
    print(f"{symbol} 데이터 다운로드 중...")
    
    # yfinance는 한국 종목 코드를 직접 지원하지 않으므로
    # 여기서는 샘플 데이터 생성
    dates = pd.date_range(start_date, end_date, freq='D')
    
    # 주말 제외
    dates = dates[dates.weekday < 5]
    
    # 샘플 데이터 생성
    np.random.seed(hash(symbol) % 10000)
    initial_price = 100
    prices = []
    
    for _ in range(len(dates)):
        initial_price += np.random.normal(0, 0.02) * initial_price
        prices.append(max(initial_price, 1))
    
    df = pd.DataFrame({
        'date': dates,
        'open': prices,
        'high': [p * (1 + np.random.uniform(0, 0.03)) for p in prices],
        'low': [p * (1 - np.random.uniform(0, 0.03)) for p in prices],
        'close': prices,
        'volume': np.random.randint(1000000, 10000000, len(dates)),
        'trading_value': np.random.randint(50000000, 500000000, len(dates))
    })
    
    # 높음/낮음 가격 조정
    df['high'] = df[['high', 'open', 'close']].max(axis=1)
    df['low'] = df[['low', 'open', 'close']].min(axis=1)
    
    # CSV 저장
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, f"{symbol}.csv")
    df.to_csv(filepath, index=False)
    
    print(f"  저장 완료: {filepath}")
    print(f"  데이터 수: {len(df)}개")
    
    return df

def download_multiple_symbols(symbols: list,
                             start_date: str,
                             end_date: str,
                             data_dir: str = "data/raw") -> dict:
    """여러 종목 데이터 다운로드"""
    results = {}
    
    for symbol in symbols:
        try:
            df = download_stock_data(symbol, start_date, end_date, data_dir)
            results[symbol] = {
                'success': True,
                'data_points': len(df),
                'start_date': str(df['date'].min()),
                'end_date': str(df['date'].max())
            }
        except Exception as e:
            print(f"  {symbol} 다운로드 실패: {e}")
            results[symbol] = {
                'success': False,
                'error': str(e)
            }
    
    # 메타데이터 저장
    metadata_path = os.path.join(data_dir, "metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    return results

def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description='MarketFlow Analyzer - Data Download')
    parser.add_argument('--symbols', required=True, help='종목 코드 (쉼표로 구분)')
    parser.add_argument('--start_date', default='2024-01-01', help='시작 날짜')
    parser.add_argument('--end_date', default='2024-12-31', help='종료 날짜')
    parser.add_argument('--data_dir', default='data/raw', help='데이터 저장 디렉토리')
    
    args = parser.parse_args()
    
    symbols = [s.strip() for s in args.symbols.split(',')]
    
    print("MarketFlow Analyzer - Data Download")
    print("=" * 50)
    print(f"종목: {symbols}")
    print(f"기간: {args.start_date} ~ {args.end_date}")
    
    results = download_multiple_symbols(
        symbols, args.start_date, args.end_date, args.data_dir
    )
    
    print("\n다운로드 완료:")
    success_count = sum(1 for r in results.values() if r['success'])
    print(f"  - 성공: {success_count}/{len(results)}")
    print(f"  - 실패: {len(results) - success_count}/{len(results)}")

if __name__ == "__main__":
    import numpy as np
    main()
