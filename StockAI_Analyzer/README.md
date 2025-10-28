# StockAI Analyzer: 개별 종목 단기 예측 연구

## 📌 연구 목적

StockAI Analyzer는 **LSTM 기반 개별 종목 단기 가격 예측 모델**을 구현하는 연구 프로젝트입니다. 단일 종목의 시계열 패턴을 학습하여 향후 가격 변동을 예측하고, MarketFlow Analyzer(섹터 분석)로의 연구 발전을 위한 기초를 마련합니다.

## 🔬 핵심 기능

### 1. LSTM 기반 시계열 예측
- 단일 종목 OHLCV 데이터 학습
- 30일 lookback 윈도우 기반 예측
- 분류 문제: 가격 상승/하락 이진 분류

### 2. 데이터 처리
- Yahoo Finance API 데이터 수집
- 정규화 및 시계열 전처리
- 결측치 보간 및 이상치 제거

### 3. 모델 평가
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC
- 과적합 방지: Early Stopping, Dropout

## 🚀 향후 확장 계획

이 프로젝트는 **MarketFlow Analyzer**의 기초 연구로 설계되었습니다:

1. **1단계 (현재)**: 개별 종목 LSTM 모델
2. **2단계**: 여러 종목으로 확장 → 클러스터링 분석
3. **3단계**: 섹터별 자금 흐름 분석 → MarketFlow Analyzer로 확장 (완료)

## 📁 프로젝트 구조

```
StockAI_Analyzer/
├── src/
│   ├── lstm_model.py     # LSTM 모델 정의
│   ├── data_loader.py    # 데이터 로딩
│   ├── trainer.py        # 학습 프로세스
│   └── evaluator.py      # 평가 지표
├── scripts/
│   ├── train.py          # 훈련 스크립트
│   └── predict.py        # 예측 스크립트
├── models/               # 저장된 모델
├── data/                 # 데이터 저장
└── README.md
```

## 🎯 연구 목표

### 단기 목표 (완료)
- [x] LSTM 아키텍처 구현
- [x] 단일 종목 예측 모델 개발
- [x] 성능 평가 지표 계산

### 중기 목표 (완료)
- [x] 여러 종목으로 모델 확장
- [x] 앙상블 학습 적용
- [x] MarketFlow Analyzer로 통합 완료

### 장기 목표
- [ ] Transformer 기반 모델 연구
- [ ] 멀티모달 데이터 결합(뉴스, 감성)
- [ ] 실시간 예측 시스템 구축

## 📊 예상 성능

- **목표 정확도**: 60~70%
- **ROC-AUC**: 0.70+
- **거래 승률**: 55%+

*이 프로젝트는 MarketFlow Analyzer의 기초 연구로 완료되었으며, 현재는 시장 수준 분석으로 확장되었습니다.*

---

**Domain**: Stock Price Prediction, LSTM, Time-Series Forecasting  
**Integration**: MarketFlow Analyzer (섹터 분석) - 완료

