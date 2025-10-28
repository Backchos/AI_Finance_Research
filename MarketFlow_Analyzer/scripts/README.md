# MarketFlow Analyzer - Utility Scripts

이 디렉토리는 MarketFlow Analyzer의 유틸리티 스크립트들을 포함합니다.

## 사용 가능한 스크립트

### 1. download_data.py
주식 데이터 다운로드 스크립트

```bash
python scripts/download_data.py --symbols 005930,000660,035420
```

### 2. clean_data.py
데이터 정리 및 검증 스크립트

```bash
python scripts/clean_data.py --data_dir data/raw
```

## MarketFlow Analyzer 구조

- **`src/`**: 핵심 모듈 (데이터 처리, 모델 훈련, 평가)
- **`main.py`**: 통합 실행 파이프라인
- **`scripts/`**: 유틸리티 스크립트 (선택적)
- **`data/`**: 데이터 저장 디렉토리
- **`models/`**: 훈련된 모델 저장 디렉토리 (자동 생성)

## 주요 실행 방법

### 전체 파이프라인 실행
```bash
python main.py --mode full
```

### 개별 모듈 실행
```bash
python main.py --mode data       # 데이터 파이프라인
python main.py --mode train      # 모델 훈련
python main.py --mode cluster    # 클러스터링 분석
```

scripts/ 디렉토리는 **선택적**이며, 모든 핵심 기능은 `main.py`에서 통합 관리됩니다.
