import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import statsmodels.api as sm
import numpy as np

# --- 1. 페이지 설정 및 상수 ---
st.set_page_config(
    page_title="온라인 쇼핑 행동 분석",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 페이지 이름 상수화
PAGE_HOME = "프로젝트 개요"
PAGE_HYPOTHESIS = "가설 검증: 나이와 구매 금액"
PAGE_FACTORS = "심층 분석: 구매 금액의 진짜 동인"
PAGE_SEGMENTATION = "고객 패턴 분석: 연령대별 소비 행태"

# 차트 스타일 상수
CHART_TEMPLATE = "plotly_white"

# --- 2. 데이터 로딩 및 전처리 ---
try:
    # CSV 파일을 읽어옵니다.
    df = pd.read_csv('Ecommerce_Consumer_Behavior_Analysis_Data.csv')
    
    # 컬럼명을 분석하기 쉬운 형태로 표준화합니다.
    df.columns = df.columns.str.replace(' ', '_').str.lower()
    
    # ⭐ [오류 해결] purchase_amount 컬럼을 문자열에서 숫자로 변환합니다.
    # '$' 기호를 제거하고, 공백을 없앤 뒤, 숫자(float) 타입으로 변경합니다.
    df['purchase_amount'] = df['purchase_amount'].str.replace('$', '', regex=False).str.strip().astype(float)

    # 비어있는 데이터 행을 제거합니다.
    df.dropna(inplace=True)
    
except FileNotFoundError:
    st.error("'Ecommerce_Consumer_Behavior_Analysis_Data.csv' 파일을 찾을 수 없습니다. main.py와 같은 폴더에 파일이 있는지 확인하세요.")
    st.stop()
except Exception as e:
    st.error(f"데이터 처리 중 오류가 발생했습니다: {e}")
    st.stop()


# --- 3. 페이지 렌더링 함수들 ---

def render_home_page(df: pd.DataFrame):
    """'프로젝트 개요' 페이지를 렌더링합니다."""
    st.title("🛒 가설 검증: 나이는 온라인 쇼핑의 핵심 동인이었는가?")
    st.markdown("---")
    st.header("프로젝트 목표")
    st.write("본 프로젝트는 **\"중장년층은 청년층보다 온라인 쇼핑을 덜 할 것이다\"** 라는 통념적 가설에서 출발했습니다. 데이터 분석을 통해 이 가설이 타당한지 검증하고, 나아가 실제 온라인 구매 행동에 영향을 미치는 핵심 요인이 무엇인지 밝혀내는 것을 목표로 합니다.")
    st.header("핵심 분석 결론 (Executive Summary)")
    st.write("데이터 분석 결과, **나이와 구매 금액 사이에는 통계적으로 유의미한 관계가 없음**을 발견했습니다. 즉, '나이가 많을수록 온라인 쇼핑을 적게 한다'는 초기 가설은 데이터에 의해 지지되지 않았습니다. 오히려 **'어떤 카테고리의 상품을 구매하는가'**와 같은 행동 변수가 구매 금액에 더 큰 영향을 미치는 것으로 나타났습니다. 또한, 연령대별로 평균 구매액은 비슷하지만 '고가 상품을 가끔 구매'하거나 '소액 상품을 자주 구매'하는 등 **소비 패턴에는 질적인 차이**가 존재함을 확인했습니다.")
    st.markdown("---")
    st.header("데이터 개요")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("성별 분포")
        gender_counts = df['gender'].value_counts()
        fig = px.pie(gender_counts, values=gender_counts.values, names=gender_counts.index, title="고객 성별 분포", hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(template=CHART_TEMPLATE, title_x=0.5)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("연령대 분포")
        fig = px.histogram(df, x='age', nbins=30, title="고객 연령 분포", marginal="box")
        fig.update_layout(template=CHART_TEMPLATE, title_x=0.5)
        st.plotly_chart(fig, use_container_width=True)

def render_hypothesis_page(df: pd.DataFrame):
    """'가설 검증' 페이지를 렌더링합니다."""
    st.header("📊 가설 1: 나이와 구매 금액의 관계 분석")
    st.write("보고서의 핵심 가설인 '나이와 구매 금액의 관계'를 시각적, 통계적 방법으로 심층 검증합니다.")
    st.markdown("---")
    st.subheader("1. 시각적 분석: 산점도와 추세선")
    fig_scatter = px.scatter(df, x='age', y='purchase_amount', title="나이와 구매 금액의 관계 (산점도)", trendline="ols", trendline_color_override="red", labels={'age': '나이', 'purchase_amount': '구매 금액 (USD)'})
    fig_scatter.update_layout(template=CHART_TEMPLATE, title_x=0.5)
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.info("산점도에 데이터가 광범위하게 퍼져 있으며, **거의 수평에 가까운 OLS 추세선**은 나이와 구매 금액 간에 뚜렷한 선형 관계가 없음을 시각적으로 보여줍니다.")
    st.markdown("---")
    st.subheader("2. 통계적 분석: 두 연령 집단 간 평균 구매액 비교 (T-test)")
    st.write("사용자가 정의한 두 연령 집단의 평균 구매 금액에 통계적으로 유의미한 차이가 있는지 검증합니다.")
    st.sidebar.subheader("분석 집단 정의")
    min_age, max_age = int(df['age'].min()), int(df['age'].max())
    group1_ages = st.sidebar.slider('🔵 집단 1 (청년층) 연령 범위', min_age, max_age, (20, 35))
    group2_ages = st.sidebar.slider('🔴 집단 2 (중장년층) 연령 범위', min_age, max_age, (45, 60))
    group1 = df[(df['age'] >= group1_ages[0]) & (df['age'] <= group1_ages[1])]['purchase_amount']
    group2 = df[(df['age'] >= group2_ages[0]) & (df['age'] <= group2_ages[1])]['purchase_amount']
    if len(group1) < 2 or len(group2) < 2:
        st.warning("선택된 연령 범위에 데이터가 충분하지 않아 분석을 수행할 수 없습니다. 범위를 조정해주세요.")
        return
    t_stat, p_value = stats.ttest_ind(group1, group2, equal_var=False)
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label=f"집단 1 평균 구매액 ({group1_ages[0]}-{group1_ages[1]}세)", value=f"${group1.mean():.2f}")
        st.metric(label=f"집단 2 평균 구매액 ({group2_ages[0]}-{group2_ages[1]}세)", value=f"${group2.mean():.2f}")
        st.metric(label="p-value", value=f"{p_value:.4f}")
    with col2:
        if p_value < 0.05:
            st.error(f"**결론 (p < 0.05):** 두 집단 간 평균 구매 금액에 **통계적으로 유의미한 차이가 있습니다.**")
        else:
            st.success(f"**결론 (p >= 0.05):** 두 집단 간 평균 구매 금액에 **통계적으로 유의미한 차이가 없습니다.**")
        st.write("p-value는 두 집단의 평균이 우연히 다를 확률을 의미합니다. 일반적으로 0.05보다 작을 때 '통계적으로 유의미하다'고 판단합니다.")
    st.markdown("---")
    st.subheader("3. 예측 모델 분석: 단순 선형 회귀분석")
    st.markdown("`구매 금액 ~ 나이` 모델을 통해 나이가 구매 금액을 얼마나 잘 설명하는지 확인합니다.")
    X = sm.add_constant(df['age'])
    y = df['purchase_amount']
    model = sm.OLS(y, X).fit()
    r_squared = model.rsquared
    p_value_age = model.pvalues['age']
    st.write(f"**모델의 설명력 (R-squared):** `{r_squared:.4f}`")
    st.write(f"**나이 변수의 p-value:** `{p_value_age:.4f}`")
    st.info(f"**분석:**\n- **R-squared 값**이 0에 매우 가까워, 이 모델은 구매 금액의 변동성을 거의 설명하지 못합니다.\n- **나이 변수의 p-value**가 0.05보다 훨씬 크므로, 나이는 구매 금액에 통계적으로 유의미한 영향을 미치지 않습니다.\n- **결론적으로, 통계 모델 또한 '나이'만으로는 구매 금액을 예측할 수 없음을 명확히 보여줍니다.**")

def render_factors_page(df: pd.DataFrame):
    """'심층 분석' 페이지를 렌더링합니다."""
    st.header("💡 심층 분석: 구매 금액에 영향을 미치는 진짜 요인들")
    st.write("'나이'가 아니라면, 어떤 변수들이 구매 금액에 유의미한 영향을 미칠까요? 다중 선형 회귀분석을 통해 탐색합니다.")
    st.markdown("`구매 금액 ~ 나이 + 카테고리 + 구매 빈도 + 성별`")
    st.markdown("---")
    df_model = pd.get_dummies(df.copy(), columns=['purchase_category', 'frequency_of_purchase', 'gender'], drop_first=True, dtype=int)
    X_cols = ['age'] + [col for col in df_model.columns if col.startswith(('purchase_category_', 'frequency_of_purchase_', 'gender_'))]
    X_multi = sm.add_constant(df_model[X_cols])
    y = df_model['purchase_amount']
    model_multi = sm.OLS(y, X_multi).fit()
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("다중 회귀분석 결과 요약")
        st.text(model_multi.summary())
    with col2:
        st.subheader("변수별 영향력 시각화 (회귀 계수)")
        coeffs = pd.DataFrame({'coefficient': model_multi.params, 'p_value': model_multi.pvalues}).drop('const')
        coeffs['significant'] = coeffs['p_value'] < 0.05
        coeffs = coeffs.sort_values('coefficient', ascending=False)
        fig = px.bar(coeffs, x='coefficient', y=coeffs.index, orientation='h', color='significant', color_discrete_map={True: 'salmon', False: 'lightgrey'}, labels={'coefficient': '계수 (구매 금액에 미치는 영향)', 'y': '변수'}, title="각 변수가 구매 금액에 미치는 영향")
        fig.update_layout(template=CHART_TEMPLATE, title_x=0.5)
        st.plotly_chart(fig, use_container_width=True)
    st.info("**분석:**\n- **나이(age):** 여전히 p-value가 높아 통계적으로 유의미하지 않습니다 (회색 막대).\n- **구매 카테고리(purchase_category):** 일부 카테고리는 구매 금액에 유의미한 양(+) 또는 음(-)의 영향을 미칩니다 (붉은색 막대).\n- **결론: 고객의 나이보다 *무엇을 사는지(카테고리)*가 구매 금액을 예측하는 데 훨씬 중요한 변수임을 알 수 있습니다.**")

def render_segmentation_page(df: pd.DataFrame):
    """'고객 패턴 분석' 페이지를 렌더링합니다."""
    st.header("🧩 고객 패턴 분석: 연령대별 소비 행태")
    st.write("평균 구매액만으로는 고객을 이해하기 어렵습니다. '구매 가치'와 '구매 빈도'를 기준으로 고객을 4개의 그룹으로 분류하고, 연령대별 분포를 통해 소비 '패턴'의 차이를 분석합니다.")
    st.markdown("---")
    median_purchase = df['purchase_amount'].median()
    high_freq_list = df['frequency_of_purchase'].value_counts().nlargest(3).index.tolist()
    df_seg = df.copy()
    df_seg['value_segment'] = np.where(df_seg['purchase_amount'] > median_purchase, '고가치', '저가치')
    df_seg['freq_segment'] = np.where(df_seg['frequency_of_purchase'].isin(high_freq_list), '고빈도', '저빈도')
    conditions = [(df_seg['freq_segment'] == '고빈도') & (df_seg['value_segment'] == '고가치'), (df_seg['freq_segment'] == '저빈도') & (df_seg['value_segment'] == '고가치'), (df_seg['freq_segment'] == '고빈도') & (df_seg['value_segment'] == '저가치')]
    choices = ['챔피언', '큰 손 고객', '열성 고객']
    df_seg['customer_segment'] = np.select(conditions, choices, default='잠재 고객')
    age_conditions = [df_seg['age'].between(20, 35), df_seg['age'].between(45, 60)]
    age_choices = ['청년층 (20-35세)', '중장년층 (45-60세)']
    df_seg['age_group'] = np.select(age_conditions, age_choices, default='그 외')
    seg_dist = df_seg[df_seg['age_group'] != '그 외'].groupby(['age_group', 'customer_segment']).size().reset_index(name='count')
    st.subheader("연령 그룹별 고객 세그먼트 분포")
    fig = px.bar(seg_dist, x='age_group', y='count', color='customer_segment', title='연령 그룹별 고객 세그먼트 분포', labels={'count': '고객 수', 'age_group': '연령 그룹', 'customer_segment': '고객 세그먼트'}, barmode='group', template=CHART_TEMPLATE, color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, use_container_width=True)
    st.info("**분석:**\n- 이 차트는 두 연령 그룹의 '소비 패턴' 차이를 보여줍니다. 예를 들어, 청년층은 '열성 고객'(자주, 소액 구매)의 비중이 높고, 중장년층은 '큰 손 고객'(가끔, 고액 구매)의 비중이 높을 수 있습니다.\n- **결론: 평균 구매 금액이 비슷하더라도, 연령대에 따라 주로 소비하는 방식(패턴)이 다를 수 있음을 의미합니다. 이는 연령대별로 다른 마케팅 전략이 필요함을 시사합니다.**")

# --- 4. 메인 앱 실행 로직 ---
def main():
    """Streamlit 앱을 실행하는 메인 함수"""
    st.sidebar.title("분석 메뉴")
    page = st.sidebar.radio(
        "페이지 선택",
        [PAGE_HOME, PAGE_HYPOTHESIS, PAGE_FACTORS, PAGE_SEGMENTATION]
    )

    page_functions = {
        PAGE_HOME: render_home_page,
        PAGE_HYPOTHESIS: render_hypothesis_page,
        PAGE_FACTORS: render_factors_page,
        PAGE_SEGMENTATION: render_segmentation_page
    }

    page_functions[page](df)

if __name__ == "__main__":
    main()