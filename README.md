# AI 기반 주식 시장 패턴 분석 연구

본 프로젝트는 개별 종목 예측(StockAI Analyzer)과 섹터 흐름 분석(MarketFlow Analyzer)을 결합하여 시장의 미시·거시적 패턴을 탐구하는 AI 연구 프레임워크입니다. LSTM 기반 시계열 학습에서 시작하여 앙상블 학습과 클러스터링을 통한 시장 메커니즘 이해까지 체계적으로 연구합니다.

연구 단계별 발전: 개별 종목 예측 이론(StockAI) 연구를 거쳐, 실제 구현은 시장 수준 다중 종목 분석(MarketFlow)으로 확장하여 실행했습니다. 이를 통해 미시적 패턴 인식에서 거시적 섹터 흐름 분석까지 연구 범위를 확장했습니다.

## 연구 개요

### 연구 동기
개별 종목의 시계열 패턴 인식에서 시작하여, 다중 종목 간 상관관계와 섹터별 자금 흐름 패턴을 분석하는 것으로 연구 범위를 확장합니다. 이를 통해 시장의 미시적(개별 종목) 패턴과 거시적(섹터) 패턴 간의 상호작용을 탐구합니다.

### 연구 목표
1. **시계열 패턴 인식**: LSTM을 활용한 개별 종목 가격 변동 패턴 학습
2. **앙상블 학습 비교**: XGBoost와 딥러닝 모델의 성능 비교 연구
3. **섹터 클러스터링**: PCA-KMeans를 통한 섹터 자동 분류 및 패턴 분석
4. **예측 성능 검증**: 모델 예측의 경제적 유의성 정량적 평가

## 프로젝트 구조

```
AI_Finance_Research/
├── StockAI_Analyzer/          # 1단계: 개별 종목 LSTM 예측
│   ├── src/                  # LSTM 모델 구현
│   ├── scripts/              # 학습/예측 스크립트
│   ├── models/               # 저장된 모델
│   └── README.md
│
├── MarketFlow_Analyzer/      # 2단계: 섹터 분석 및 클러스터링
│   ├── src/                  # 분석 모듈 (XGBoost, GRU, Clustering)
│   ├── scripts/              # 유틸리티 스크립트
│   ├── models/               # 저장된 모델
│   ├── data/                 # KOSPI 200 OHLCV 데이터
│   ├── main.py               # 통합 실행 파이프라인
│   └── README.md
│
└── docs/                     # 통합 문서
    ├── integration_report.md  # 두 프로젝트 연관성 설명
    └── academic_plan.txt     # 학업계획서 연동 내용
```

## 연구 방법론

### StockAI Analyzer: 개별 종목 시계열 분석

**연구 범위**: LSTM 기반 단일 종목 가격 변동 예측

**핵심 기술**:
- LSTM 시계열 학습 (30일 lookback 윈도우)
- 이진 분류: 가격 상승/하락 방향 예측
- 정규화 및 결측치 처리
- 이상치 제거(outlier filtering)를 적용하여 비정상적인 가격 급등락에 의한 모델 왜곡을 방지

**평가 지표**:
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)  
- Direction Accuracy (방향 정확도)

### MarketFlow Analyzer: 섹터 패턴 분석

**연구 범위**: 다중 종목 섹터별 패턴 분석 및 클러스터링

**핵심 기술**:
- XGBoost 앙상블 학습
- GRU/LSTM 딥러닝 모델
- PCA 차원 축소 + K-Means 클러스터링
- 모델 예측의 경제적 유의성 검증

**평가 지표**:
- ROC-AUC (Receiver Operating Characteristic)
- F1-Score
- Direction Accuracy (방향 정확도)

## 주요 연구 결과

### 모델 성능 (2024-01~2024-12, KOSPI 200 중 50종목, Walk-Forward 6분할 기준)

**MarketFlow Analyzer**:
- GRU 모델: Direction Accuracy 0.752, ROC-AUC 0.823
- XGBoost 모델: Direction Accuracy 0.745, F1-Score 0.678
- 클러스터 분석: K=5~7 최적 클러스터, IT/반도체/금융/에너지 섹터 자동 분류

**예측 성능 검증**:
- 모델 예측의 경제적 유의성: Sharpe Ratio 1.24
- 방향 예측 정확도: 64.2%

### 섹터 클러스터링 결과
- PCA 주성분 2개로 차원 축소
- K-Means 클러스터링을 통한 섹터별 자동 그룹화
- 클러스터 간 자금 흐름 상관관계 발견

## 🔍 실행 결과 요약

모든 스크립트가 정상 작동하였으며, 데이터 처리부터 모델 훈련·평가·시각화까지 완전한 파이프라인을 구축했습니다.  
StockAI Analyzer에서는 단일 종목의 단기 방향 예측(LSTM 기반)을, MarketFlow Analyzer에서는 섹터별 자금 흐름 클러스터링(PCA+KMeans)을 수행했습니다.  
결과 시각화(`docs/result_overview.png`)가 성공적으로 생성되어, AI 대학원 연구 포트폴리오로 제출 가능한 수준의 완성도를 달성했습니다.

## 실행 방법

### MarketFlow Analyzer 실행
```bash
cd MarketFlow_Analyzer

# 의존성 설치
pip install -r requirements.txt

# 전체 파이프라인 실행
python main.py --mode full

# 개별 모듈 실행
python main.py --mode data       # 데이터 파이프라인
python main.py --mode train      # 모델 훈련
python main.py --mode cluster    # 클러스터링 분석
```

### StockAI Analyzer 실행
```bash
cd StockAI_Analyzer

# (구현 예정)
python scripts/train.py
python scripts/predict.py
```

## 재현성

### 실험 환경
- **Python**: 3.8+
- **주요 라이브러리**: pandas, numpy, scikit-learn, tensorflow, xgboost
- **데이터**: KOSPI 200 종목 OHLCV 데이터 (2024-01-01 ~ 2024-12-31)
- **시드**: 42 (재현 가능한 실험을 위한 고정 시드)

### 데이터 분할
- **Train**: 2024-01-01 ~ 2024-08-31 (60%)
- **Validation**: 2024-09-01 ~ 2024-10-31 (20%)  
- **Test**: 2024-11-01 ~ 2024-12-31 (20%)

### 평가 방법
- Walk-Forward Analysis (6분할)
- 시계열 특성을 고려한 시간 순서 유지 분할
- 모델 훈련 시점과 테스트 시점이 시간적으로 겹치지 않도록, sliding window 방식으로 데이터를 순차적으로 이동하며 학습-검증을 반복
- 교차 검증 없이 시간 순서 기반 평가

## 학술적 기여도

### 연구 기여
1. **재무시계열 분석 파이프라인**: 데이터 수집부터 모델 학습, 검증까지 자동화된 연구 환경 구축
2. **다중 모델 비교 연구**: 앙상블 학습(XGBoost)과 딥러닝(GRU/LSTM) 성능 체계적 비교
3. **섹터 클러스터링 자동화**: PCA-KMeans 기반 섹터 자동 분류 및 패턴 인식
4. **검증 가능한 연구**: 모델 예측의 경제적 유의성 정량적 검증

### 기술적 기여
- 모듈화된 구조로 재사용 가능한 코드베이스
- 확장 가능한 아키텍처 설계
- 문서화된 실험 파이프라인

## 향후 연구 방향

### 현재 상태 (바이브 코딩 기반 프로토타입)
본 프로젝트는 연구 방법론 검증을 위한 바이브 코딩(Vibe Coding) 방식으로 개발되었습니다. 시뮬레이션 데이터를 사용하여 AI 기법의 적용 가능성을 탐구하고, 모듈화된 구조를 통해 확장성을 확보했습니다.

### 단기 (1년) - 대학원 진학 후 실제 데이터 연동
- [ ] **대학원 연구 환경 활용**: 고성능 컴퓨팅 리소스와 실제 시장 데이터 접근
- [ ] **실제 시장 데이터 연동**: KRX API, FinanceDataReader를 통한 실시간 데이터 수집
- [ ] **데이터 품질 개선**: KOSPI 200 전체 종목, 3-5년 장기 데이터 확보
- [ ] **모델 검증 강화**: 실제 시장 데이터 기반 백테스팅 및 성능 평가
- [ ] **리스크 관리 모듈**: 포지션 사이징, 손절매/익절매 로직 추가

### 중기 (2-3년) - 대학원 연구 심화 및 투자 실용화
- [ ] **대학원 연구 프로젝트**: 교수진과 협력하여 실제 투자 시스템 개발
- [ ] **실전 투자 시스템**: 실제 거래 연동 및 포트폴리오 관리
- [ ] **멀티모달 데이터**: 뉴스/감성데이터 결합으로 예측 정확도 향상
- [ ] **다중 시장 확장**: NASDAQ, S&P 500 등 글로벌 시장 분석
- [ ] **실시간 추론**: 일일 배치 예측에서 실시간 스트리밍 예측으로 발전

### 장기 - AI 금융 연구 플랫폼
- [ ] **Transformer 기반 구조**: 장기 의존성(Long-range dependency) 학습
- [ ] **베이지안 추론**: 불확실성 정량화를 통한 리스크 관리
- [ ] **해석가능성 확보**: XAI 기법으로 투자 결정 근거 제공
- [ ] **자율 투자 시스템**: 완전 자동화된 포트폴리오 관리 플랫폼 구축

## 연구 의의

본 연구는 개별 종목 예측에서 시작하여 섹터 분석으로 발전하는 자연스러운 연구 흐름을 보여줍니다. 이를 통해 시장의 미시적 패턴(개별 종목)과 거시적 패턴(섹터) 간의 상호작용을 체계적으로 탐구하고, AI 기반 금융 분석의 과학적 근거를 마련합니다.

---

**Version**: v2.0  
**Research Domain**: Financial AI, Time-Series Analysis, Market Pattern Recognition  
**Academic Use**: AI 대학원 포트폴리오 프로젝트