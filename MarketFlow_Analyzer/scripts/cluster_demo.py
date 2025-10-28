#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MarketFlow Analyzer - Clustering Demo Script
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import pandas as pd
import os

def generate_sample_data(n_stocks=10, n_days=60):
    """샘플 데이터 생성"""
    np.random.seed(42)
    
    # 종목 코드
    symbols = [f"00{j:04d}" for j in range(1000, 1000 + n_stocks)]
    
    data_list = []
    
    for i, symbol in enumerate(symbols):
        # 약간의 상관구조를 가진 랜덤 워크
        base_close = 10000 + i * 1000
        close_prices = [base_close]
        
        for day in range(n_days - 1):
            change = np.random.normal(0, 500)
            new_price = close_prices[-1] + change
            close_prices.append(max(new_price, 100))
        
        df = pd.DataFrame({
            'symbol': symbol,
            'date': range(n_days),
            'close': close_prices
        })
        
        # 피처 생성
        df['logret'] = np.log(df['close'] / df['close'].shift(1))
        df['vol20'] = df['logret'].rolling(window=20, min_periods=1).std()
        df['ma20'] = df['close'].rolling(window=20, min_periods=1).mean()
        df['ma20_ratio'] = df['ma20'] / df['close']
        
        # 간단한 RSI (14일)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
        rs = gain / (loss + 1e-10)
        df['rsi14'] = 100 - (100 / (1 + rs))
        
        df = df.dropna()
        
        data_list.append(df)
    
    # 최근 날짜의 피처만 추출
    features_list = []
    for df in data_list:
        recent = df.tail(1)
        features_list.append([
            recent['logret'].values[0],
            recent['vol20'].values[0],
            recent['ma20_ratio'].values[0],
            recent['rsi14'].values[0]
        ])
    
    feature_array = np.array(features_list)
    
    return feature_array, symbols

def perform_clustering(X, n_clusters=3):
    """PCA + KMeans 클러스터링"""
    print("PCA 수행 중...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    print("KMeans 클러스터링 중...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X)
    
    return X_pca, clusters, pca, kmeans

def plot_clustering_results(X_pca, clusters, symbols, feature_array, save_path='docs/result_overview.png'):
    """클러스터링 결과 시각화"""
    print("그래프 생성 중...")
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. PCA 산점도
    ax1 = axes[0]
    scatter = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', s=100, alpha=0.7)
    for i, symbol in enumerate(symbols):
        ax1.annotate(symbol, (X_pca[i, 0], X_pca[i, 1]), fontsize=8)
    ax1.set_xlabel('PCA Component 1')
    ax1.set_ylabel('PCA Component 2')
    ax1.set_title('PCA Clustering Results')
    ax1.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax1)
    
    # 2. 클러스터별 피처 평균 히트맵
    ax2 = axes[1]
    
    # 클러스터별 평균 계산
    feature_cols = ['logret', 'vol20', 'ma20/close', 'rsi14']
    n_clusters = len(np.unique(clusters))
    cluster_means = []
    
    for cluster_id in range(n_clusters):
        cluster_mask = clusters == cluster_id
        cluster_mean = feature_array[cluster_mask].mean(axis=0)
        cluster_means.append(cluster_mean)
    
    heatmap_data = np.array(cluster_means)
    
    im = ax2.imshow(heatmap_data, cmap='coolwarm', aspect='auto')
    ax2.set_xticks(range(len(feature_cols)))
    ax2.set_xticklabels(feature_cols)
    ax2.set_yticks(range(n_clusters))
    ax2.set_yticklabels([f'Cluster {i}' for i in range(n_clusters)])
    ax2.set_title('Cluster Feature Means (Heatmap)')
    
    # 값 표시
    for i in range(n_clusters):
        for j in range(len(feature_cols)):
            text = ax2.text(j, i, f'{heatmap_data[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=8)
    
    plt.colorbar(im, ax=ax2)
    
    plt.tight_layout()
    
    # 저장
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"그래프 저장: {save_path}")
    
    plt.close()

def main():
    """메인 실행 함수"""
    print("MarketFlow Analyzer - Clustering Demo")
    print("=" * 50)
    
    # 샘플 데이터 생성
    feature_array, symbols = generate_sample_data(n_stocks=10, n_days=60)
    print(f"\n데이터 생성 완료: {len(symbols)}개 종목")
    
    # 클러스터링 수행
    X_pca, clusters, pca, kmeans = perform_clustering(feature_array, n_clusters=3)
    
    print(f"\n클러스터 결과:")
    for i in range(len(symbols)):
        print(f"  {symbols[i]}: Cluster {clusters[i]}")
    
    # 시각화
    plot_clustering_results(X_pca, clusters, symbols, feature_array)
    
    print("\n완료!")

if __name__ == "__main__":
    main()


