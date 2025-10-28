#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SectorFlow Lite - 데이터 비교 및 분석 모듈
다중 종목, 다중 전략, 다중 모델 비교 기능 제공
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Tuple, Optional
import json
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

class DataComparator:
    """데이터 비교 및 분석 클래스"""
    
    def __init__(self):
        self.comparison_results = {}
        self.visualization_path = "reports/charts"
        os.makedirs(self.visualization_path, exist_ok=True)
    
    def compare_stocks(self, stock_data: Dict[str, pd.DataFrame], 
                      metrics: List[str] = None) -> pd.DataFrame:
        """
        다중 종목 비교
        
        Args:
            stock_data: {종목코드: DataFrame} 형태의 데이터
            metrics: 비교할 지표 리스트
            
        Returns:
            종목별 비교 결과 DataFrame
        """
        if metrics is None:
            metrics = ['close', 'volume', 'returns', 'volatility']
        
        comparison_data = []
        
        for symbol, df in stock_data.items():
            stock_info = {
                'Symbol': symbol,
                'Period': f"{df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')}",
                'Data_Points': len(df)
            }
            
            # 기본 지표 계산
            if 'close' in df.columns:
                stock_info['Start_Price'] = df['close'].iloc[0]
                stock_info['End_Price'] = df['close'].iloc[-1]
                stock_info['Total_Return'] = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
                stock_info['Max_Price'] = df['close'].max()
                stock_info['Min_Price'] = df['close'].min()
                stock_info['Price_Range'] = ((df['close'].max() - df['close'].min()) / df['close'].min()) * 100
            
            if 'volume' in df.columns:
                stock_info['Avg_Volume'] = df['volume'].mean()
                stock_info['Max_Volume'] = df['volume'].max()
                stock_info['Volume_Volatility'] = df['volume'].std() / df['volume'].mean()
            
            if 'returns' in df.columns:
                stock_info['Avg_Daily_Return'] = df['returns'].mean() * 100
                stock_info['Return_Volatility'] = df['returns'].std() * 100
                stock_info['Sharpe_Ratio'] = (df['returns'].mean() / df['returns'].std()) * np.sqrt(252)
                stock_info['Max_Drawdown'] = self._calculate_max_drawdown(df['returns'])
            
            comparison_data.append(stock_info)
        
        return pd.DataFrame(comparison_data)
    
    def compare_strategies(self, strategy_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """
        다중 전략 비교
        
        Args:
            strategy_results: {전략명: {지표: 값}} 형태의 결과
            
        Returns:
            전략별 비교 결과 DataFrame
        """
        comparison_data = []
        
        for strategy_name, results in strategy_results.items():
            strategy_info = {
                'Strategy': strategy_name,
                'Total_Return': results.get('total_return', 0) * 100,
                'Annualized_Return': results.get('annualized_return', 0) * 100,
                'Max_Drawdown': results.get('max_drawdown', 0) * 100,
                'Sharpe_Ratio': results.get('sharpe_ratio', 0),
                'Total_Trades': results.get('total_trades', 0),
                'Win_Rate': results.get('win_rate', 0) * 100,
                'Avg_Profit': results.get('avg_profit', 0),
                'Final_Capital': results.get('final_capital', 0)
            }
            
            # 추가 지표가 있는 경우
            if 'model_accuracy' in results:
                strategy_info['Model_Accuracy'] = results['model_accuracy'] * 100
            
            comparison_data.append(strategy_info)
        
        return pd.DataFrame(comparison_data)
    
    def compare_models(self, model_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """
        다중 모델 비교
        
        Args:
            model_results: {모델명: {지표: 값}} 형태의 결과
            
        Returns:
            모델별 비교 결과 DataFrame
        """
        comparison_data = []
        
        for model_name, results in model_results.items():
            model_info = {
                'Model': model_name,
                'Accuracy': results.get('accuracy', 0) * 100,
                'Precision': results.get('precision', 0) * 100,
                'Recall': results.get('recall', 0) * 100,
                'F1_Score': results.get('f1_score', 0) * 100,
                'ROC_AUC': results.get('roc_auc', 0) * 100,
                'Training_Time': results.get('training_time', 0),
                'Prediction_Time': results.get('prediction_time', 0)
            }
            
            comparison_data.append(model_info)
        
        return pd.DataFrame(comparison_data)
    
    def create_comparison_charts(self, comparison_df: pd.DataFrame, 
                               chart_type: str = 'performance',
                               save_path: str = None) -> str:
        """
        비교 차트 생성
        
        Args:
            comparison_df: 비교 데이터
            chart_type: 차트 타입 ('performance', 'risk', 'model')
            save_path: 저장 경로
            
        Returns:
            차트 파일 경로
        """
        if save_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_path = f"{self.visualization_path}/comparison_{chart_type}_{timestamp}.png"
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f' {chart_type.title()} 비교 분석', fontsize=16, fontweight='bold')
        
        if chart_type == 'performance':
            self._create_performance_charts(comparison_df, axes)
        elif chart_type == 'risk':
            self._create_risk_charts(comparison_df, axes)
        elif chart_type == 'model':
            self._create_model_charts(comparison_df, axes)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def _create_performance_charts(self, df: pd.DataFrame, axes):
        """성과 비교 차트 생성"""
        # 수익률 비교
        if 'Total_Return' in df.columns:
            axes[0, 0].bar(df.index, df['Total_Return'])
            axes[0, 0].set_title('총 수익률 비교 (%)')
            axes[0, 0].set_ylabel('수익률 (%)')
            axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 샤프 비율 비교
        if 'Sharpe_Ratio' in df.columns:
            axes[0, 1].bar(df.index, df['Sharpe_Ratio'])
            axes[0, 1].set_title('샤프 비율 비교')
            axes[0, 1].set_ylabel('샤프 비율')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 거래 수 비교
        if 'Total_Trades' in df.columns:
            axes[1, 0].bar(df.index, df['Total_Trades'])
            axes[1, 0].set_title('총 거래 수 비교')
            axes[1, 0].set_ylabel('거래 수')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 승률 비교
        if 'Win_Rate' in df.columns:
            axes[1, 1].bar(df.index, df['Win_Rate'])
            axes[1, 1].set_title('승률 비교 (%)')
            axes[1, 1].set_ylabel('승률 (%)')
            axes[1, 1].tick_params(axis='x', rotation=45)
    
    def _create_risk_charts(self, df: pd.DataFrame, axes):
        """리스크 비교 차트 생성"""
        # 최대 낙폭 비교
        if 'Max_Drawdown' in df.columns:
            axes[0, 0].bar(df.index, df['Max_Drawdown'])
            axes[0, 0].set_title('최대 낙폭 비교 (%)')
            axes[0, 0].set_ylabel('낙폭 (%)')
            axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 변동성 비교
        if 'Return_Volatility' in df.columns:
            axes[0, 1].bar(df.index, df['Return_Volatility'])
            axes[0, 1].set_title('변동성 비교 (%)')
            axes[0, 1].set_ylabel('변동성 (%)')
            axes[0, 1].tick_params(axis='x', rotation=45)
    
    def _create_model_charts(self, df: pd.DataFrame, axes):
        """모델 성능 비교 차트 생성"""
        # 정확도 비교
        if 'Accuracy' in df.columns:
            axes[0, 0].bar(df.index, df['Accuracy'])
            axes[0, 0].set_title('정확도 비교 (%)')
            axes[0, 0].set_ylabel('정확도 (%)')
            axes[0, 0].tick_params(axis='x', rotation=45)
        
        # F1 점수 비교
        if 'F1_Score' in df.columns:
            axes[0, 1].bar(df.index, df['F1_Score'])
            axes[0, 1].set_title('F1 점수 비교 (%)')
            axes[0, 1].set_ylabel('F1 점수 (%)')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # ROC AUC 비교
        if 'ROC_AUC' in df.columns:
            axes[1, 0].bar(df.index, df['ROC_AUC'])
            axes[1, 0].set_title('ROC AUC 비교 (%)')
            axes[1, 0].set_ylabel('ROC AUC (%)')
            axes[1, 0].tick_params(axis='x', rotation=45)
    
    def generate_comparison_report(self, comparison_df: pd.DataFrame,
                                 comparison_type: str = 'stocks') -> str:
        """
        비교 리포트 생성
        
        Args:
            comparison_df: 비교 데이터
            comparison_type: 비교 타입 ('stocks', 'strategies', 'models')
            
        Returns:
            리포트 문자열
        """
        report = f"""
 SectorFlow Lite - {comparison_type.title()} 비교 분석 리포트
{'='*80}

 생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
 분석 대상: {len(comparison_df)}개 항목

 상세 비교 결과
{comparison_df.to_string(index=False, float_format='%.3f')}

 주요 통계
"""
        
        # 수치형 컬럼에 대한 통계
        numeric_cols = comparison_df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in comparison_df.columns:
                report += f"""
{col}:
- 최고: {comparison_df[col].max():.3f}
- 최저: {comparison_df[col].min():.3f}
- 평균: {comparison_df[col].mean():.3f}
- 표준편차: {comparison_df[col].std():.3f}
"""
        
        # 순위 분석
        if 'Total_Return' in comparison_df.columns:
            best_performer = comparison_df.loc[comparison_df['Total_Return'].idxmax()]
            report += f"""
 최고 성과: {best_performer.get('Symbol', best_performer.get('Strategy', 'Unknown'))}
   - 수익률: {best_performer['Total_Return']:.2f}%
"""
        
        if 'Sharpe_Ratio' in comparison_df.columns:
            best_risk_adjusted = comparison_df.loc[comparison_df['Sharpe_Ratio'].idxmax()]
            report += f"""
⚖️ 최고 위험조정수익률: {best_risk_adjusted.get('Symbol', best_risk_adjusted.get('Strategy', 'Unknown'))}
   - 샤프 비율: {best_risk_adjusted['Sharpe_Ratio']:.3f}
"""
        
        return report
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        """최대 낙폭 계산"""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min() * 100
    
    def save_comparison_results(self, comparison_df: pd.DataFrame,
                              filename: str = None) -> str:
        """
        비교 결과 저장
        
        Args:
            comparison_df: 비교 데이터
            filename: 파일명
            
        Returns:
            저장된 파일 경로
        """
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"comparison_results_{timestamp}.csv"
        
        filepath = os.path.join("reports", filename)
        os.makedirs("reports", exist_ok=True)
        
        comparison_df.to_csv(filepath, index=False, encoding='utf-8-sig')
        
        return filepath

def create_sample_comparison_data():
    """샘플 비교 데이터 생성"""
    # 샘플 종목 데이터
    dates = pd.date_range('2024-01-01', '2024-12-31', freq='D')
    np.random.seed(42)
    
    stock_data = {}
    symbols = ['005930', '000660', '035420', '005380', '006400']
    
    for symbol in symbols:
        # 랜덤 가격 데이터 생성
        price = 100 + np.cumsum(np.random.normal(0, 0.02, len(dates)))
        volume = np.random.randint(1000000, 10000000, len(dates))
        returns = np.random.normal(0.001, 0.02, len(dates))
        
        df = pd.DataFrame({
            'close': price,
            'volume': volume,
            'returns': returns,
            'volatility': np.rolling_std(returns, 20)
        }, index=dates)
        
        stock_data[symbol] = df
    
    return stock_data

def main():
    """테스트용 메인 함수"""
    print(" SectorFlow Lite - 데이터 비교 모듈 테스트")
    print("="*60)
    
    # 1. 샘플 데이터 생성
    print("\n 샘플 데이터 생성 중...")
    stock_data = create_sample_comparison_data()
    print(f"   ✅ {len(stock_data)}개 종목 데이터 생성 완료")
    
    # 2. 비교기 초기화
    comparator = DataComparator()
    
    # 3. 종목 비교
    print("\n 종목 비교 분석 중...")
    stock_comparison = comparator.compare_stocks(stock_data)
    print("   ✅ 종목 비교 완료")
    
    # 4. 차트 생성
    print("\n 비교 차트 생성 중...")
    chart_path = comparator.create_comparison_charts(
        stock_comparison, 
        chart_type='performance'
    )
    print(f"   ✅ 차트 저장: {chart_path}")
    
    # 5. 리포트 생성
    print("\n 비교 리포트 생성 중...")
    report = comparator.generate_comparison_report(stock_comparison, 'stocks')
    print("   ✅ 리포트 생성 완료")
    
    # 6. 결과 저장
    print("\n 결과 저장 중...")
    csv_path = comparator.save_comparison_results(stock_comparison)
    print(f"   ✅ CSV 저장: {csv_path}")
    
    # 7. 결과 출력
    print("\n 종목 비교 결과:")
    print(stock_comparison.to_string(index=False, float_format='%.3f'))
    
    print(f"\n 상세 리포트:")
    print(report[:500] + "..." if len(report) > 500 else report)
    
    print("\n✅ 데이터 비교 모듈 테스트 완료!")
    return {
        'stock_comparison': stock_comparison,
        'chart_path': chart_path,
        'csv_path': csv_path,
        'report': report
    }

if __name__ == "__main__":
    results = main()




