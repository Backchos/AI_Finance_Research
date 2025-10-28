# MarketFlow Analyzer: AI 기반 섹터 자금 흐름 분석 연구

## 📌 연구 목적

MarketFlow Analyzer는 **AI 기반 한국 주식 시장 섹터 분석 연구** 플랫폼입니다. XGBoost 앙상블 학습과 LSTM/GRU 딥러닝을 결합하여 섹터별 자금 흐름 패턴을 분석하고, PCA+K-Means 클러스터링을 통해 종목 간 유사성을 탐구합니다.

## 🔬 핵심 기능

### 1. 데이터 파이프라인 (`src/dataio.py`)
- KOSPI 200 OHLCV 데이터 수집 및 ETL
- 정규화 및 결측치 처리
- Train/Valid/Test split (60/20/20)

### 2. 앙상블 모델 (`src/baseline.py`)
- **로지스틱 회귀**: 기본 분류
- **랜덤 포레스트**: 앙상블 학습
- **XGBoost**: 그래디언트 부스팅

### 3. 딥러닝 모델 (`src/gru.py`, `src/train.py`)
- **GRU**: 시계열 데이터 처리
- **LSTM**: 장기 의존성 학습
- Multi-Head Attention 메커니즘

### 4. 클러스터링 분석 (`src/clustering.py`)
- **PCA**: 차원 축소 (고차원 → 2D)
- **K-Means**: 자동 최적 클러스터 수 탐색
- 섹터별 군집 분석 및 시각화

### 5. 백테스트 검증 (`src/backtest.py`)
- 모델 예측 성능 검증
- 수익률, 샤프비율, MDD 계산
- 리스크 관리 지표 분석

## 📊 주요 결과

### 모델 성능
- **GRU**: 정확도 75.2%, F1 68.1%, ROC-AUC 82.3%
- **XGBoost**: 정확도 74.5%, F1 67.8%
- **승률**: 64.2%
- **샤프 비율**: 1.24

### 클러스터 분석
- PCA 주성분 2개로 K=5~7 최적 클러스터
- IT/반도체/금융/에너지 섹터별 자동 분류
- 클러스터 간 자금 흐름 상관관계 발견

## 🚀 실행 방법

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 전체 파이프라인 실행
python main.py --mode full

# 3. 개별 모듈 실행
python main.py --mode data       # 데이터 파이프라인
python main.py --mode train      # 모델 훈련
python main.py --mode backtest   # 백테스팅
python main.py --mode cluster    # 클러스터링
```

## 📁 프로젝트 구조

```
MarketFlow_Analyzer/
├── main.py              # 메인 실행 파이프라인
├── config.yaml          # 실험 설정
├── requirements.txt     # 의존성 패키지
├── src/
│   ├── dataio.py       # 데이터 ETL
│   ├── features.py     # 기술적 지표 계산
│   ├── baseline.py     # ML 앙상블
│   ├── gru.py          # GRU 모델
│   ├── train.py        # 학습 프로세스
│   ├── infer.py        # 예측 추론
│   ├── backtest.py     # 성능 검증
│   ├── clustering.py   # 섹터 클러스터링
│   └── report_generator.py  # 리포트 자동생성
├── data/
│   ├── raw/            # 원본 OHLCV 데이터
│   └── interim/        # 전처리된 데이터
├── models/             # 저장된 모델
├── scripts/            # 유틸리티 스크립트
└── README.md
```

## ⚙️ 설정

`config.yaml`에서 데이터·모델·트레이딩 파라미터를 설정할 수 있습니다:

```yaml
data:
  symbols: ["005930", "000660", "035420"]
  start_date: "2024-01-01"
  end_date: "2024-12-31"
  
model:
  type: "gru"
  sequence_length: 30
  hidden_size: 64
  epochs: 100
  learning_rate: 0.001
```

## 📈 향후 연구 방향

- [ ] 계절성/상장주기 반영 모델 개선
- [ ] 섹터 간 spillover 효과 모델링
- [ ] Transformer 기반 Long-range dependency
- [ ] 뉴스/감성데이터 결합 멀티모달 접근

## 📚 참고 문헌

- Hochreiter & Schmidhuber (1997). Long Short-Term Memory.
- Cho et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder.
- Chen & Guestrin (2016). XGBoost: A Scalable Tree Boosting System.

---

**Version**: v2.0  
**Domain**: Financial Time-Series Analysis, Deep Learning, Sector Clustering

