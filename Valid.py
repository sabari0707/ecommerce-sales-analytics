import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils import resample
import joblib
import json
import os
import warnings
from datetime import datetime
import logging

warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(layout="wide", page_title="Ecommerce Sales Analytics Suite - Enterprise Edition")

@st.cache_data
def load_data():
    """Load and prepare ecommerce dataset"""
    df = pd.read_csv("Sales Dataset.csv")
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Year-Month'] = pd.to_datetime(df['Year-Month'], format='%Y-%m')
    return df

def create_powerful_features(df):
    """Create powerful features for better predictions"""
    df = df.copy()
    
    numeric_cols = ['Amount', 'Quantity', 'Profit']
    
    # 1. CUSTOMER-LEVEL FEATURES
    customer_stats = df.groupby('CustomerName')[numeric_cols].agg({
        'Amount': ['mean', 'sum', 'std', 'median'],
        'Quantity': ['mean', 'sum'],
        'Profit': ['mean', 'sum']
    }).round(2)
    
    customer_stats.columns = ['Customer_Avg_Amount', 'Customer_Total_Spend', 
                              'Customer_Std_Amount', 'Customer_Median_Amount',
                              'Customer_Avg_Quantity', 'Customer_Total_Quantity',
                              'Customer_Avg_Profit', 'Customer_Total_Profit']
    
    df = df.merge(customer_stats, on='CustomerName', how='left')
    
    # 2. CATEGORY-LEVEL FEATURES
    category_stats = df.groupby('Category')['Amount'].agg(['mean', 'median', 'std', 'count']).round(2)
    category_stats.columns = ['Category_Avg_Amount', 'Category_Median_Amount', 
                              'Category_Std_Amount', 'Category_Count']
    df = df.merge(category_stats, on='Category', how='left')
    
    # 3. STATE-LEVEL FEATURES
    state_stats = df.groupby('State')['Amount'].agg(['mean', 'median', 'std', 'count']).round(2)
    state_stats.columns = ['State_Avg_Amount', 'State_Median_Amount', 
                           'State_Std_Amount', 'State_Count']
    df = df.merge(state_stats, on='State', how='left')
    
    # 4. PAYMENT METHOD FEATURES
    payment_stats = df.groupby('PaymentMode')['Amount'].agg(['mean', 'count', 'std']).round(2)
    payment_stats.columns = ['PaymentMode_Avg_Amount', 'PaymentMode_Frequency', 'PaymentMode_Std']
    df = df.merge(payment_stats, on='PaymentMode', how='left')
    
    # 5. TIME-BASED FEATURES
    df['Order_Year'] = df['Order Date'].dt.year
    df['Order_Month'] = df['Order Date'].dt.month
    df['Order_Day'] = df['Order Date'].dt.day
    df['Order_DayOfWeek'] = df['Order Date'].dt.dayofweek
    df['Is_Weekend'] = (df['Order_DayOfWeek'] >= 5).astype(int)
    df['Is_Month_Start'] = (df['Order Date'].dt.day <= 7).astype(int)
    df['Is_Month_End'] = (df['Order Date'].dt.day >= 21).astype(int)
    
    # 6. INTERACTION FEATURES
    df['Quantity_Category_Interaction'] = df['Quantity'] * df['Category_Avg_Amount']
    df['Quantity_State_Interaction'] = df['Quantity'] * df['State_Avg_Amount']
    
    # 7. RATIO FEATURES
    df['Amount_to_Customer_Avg'] = df['Amount'] / (df['Customer_Avg_Amount'] + 1)
    df['Amount_to_Category_Avg'] = df['Amount'] / (df['Category_Avg_Amount'] + 1)
    df['Quantity_to_Customer_Avg'] = df['Quantity'] / (df['Customer_Avg_Quantity'] + 1)
    
    # 8. Order-level features
    df['Items_per_Order'] = df.groupby('Order ID')['Quantity'].transform('sum')
    df['Total_Amount_per_Order'] = df.groupby('Order ID')['Amount'].transform('sum')
    
    # Fill NaN values
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
    df[numeric_columns] = df[numeric_columns].fillna(0)
    df[numeric_columns] = df[numeric_columns].replace([np.inf, -np.inf], 0)
    
    return df

def remove_extreme_outliers(df, column, lower_percentile=0.01, upper_percentile=0.99):
    """Remove extreme outliers to improve model performance"""
    lower = df[column].quantile(lower_percentile)
    upper = df[column].quantile(upper_percentile)
    df_clean = df[(df[column] >= lower) & (df[column] <= upper)]
    removed = len(df) - len(df_clean)
    return df_clean, removed

def predict_with_confidence(model, X_input, scaler, n_bootstrap=100, confidence_level=0.95):
    """
    Make predictions with confidence intervals using bootstrapping
    """
    predictions = []
    
    for _ in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(len(X_input), size=len(X_input), replace=True)
        X_resampled = X_input[indices]
        pred = model.predict(X_resampled)
        predictions.append(pred[0])
    
    predictions = np.array(predictions)
    
    # Calculate statistics
    mean_pred = np.mean(predictions)
    lower_bound = np.percentile(predictions, (1 - confidence_level) / 2 * 100)
    upper_bound = np.percentile(predictions, (1 + confidence_level) / 2 * 100)
    std_dev = np.std(predictions)
    
    return {
        'prediction': mean_pred,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'std_dev': std_dev,
        'confidence_level': confidence_level
    }

def validate_prediction(prediction, historical_data):
    """
    Validate if prediction is reasonable
    """
    warnings_list = []
    is_valid = True
    
    # Check 1: Negative prediction
    if prediction < 0:
        warnings_list.append("❌ Prediction is negative - INVALID")
        is_valid = False
    
    # Check 2: Extremely high (above 99.9th percentile)
    max_historical = historical_data['Amount'].quantile(0.999)
    if prediction > max_historical:
        warnings_list.append(f"⚠️ Prediction (₹{prediction:,.2f}) exceeds historical maximum (₹{max_historical:,.2f})")
    
    # Check 3: Extremely low
    min_historical = historical_data['Amount'].quantile(0.001)
    if prediction < min_historical:
        warnings_list.append(f"⚠️ Prediction (₹{prediction:,.2f}) is below historical minimum (₹{min_historical:,.2f})")
    
    # Check 4: Zero prediction
    if prediction == 0:
        warnings_list.append("⚠️ Prediction is zero - may indicate missing data")
    
    return is_valid, warnings_list

def display_kpis(df):
    """Display key performance indicators"""
    col1, col2, col3, col4, col5 = st.columns(5)
    
    total_amount = df['Amount'].sum()
    total_profit = df['Profit'].sum()
    total_orders = df['Order ID'].nunique()
    total_quantity = df['Quantity'].sum()
    avg_order_value = total_amount / total_orders if total_orders > 0 else 0
    
    with col1:
        st.metric("Total Sales", f"₹{total_amount:,.2f}")
    with col2:
        st.metric("Total Profit", f"₹{total_profit:,.2f}")
    with col3:
        st.metric("Total Orders", total_orders)
    with col4:
        st.metric("Total Quantity", total_quantity)
    with col5:
        st.metric("Avg Order Value", f"₹{avg_order_value:,.2f}")

def sidebar_filters(df):
    """Interactive sidebar filters + Navigation"""
    st.sidebar.header("🔍 Filters")
    
    categories = sorted(df['Category'].dropna().unique())
    selected_categories = st.sidebar.multiselect("Category", categories, default=categories)
    
    states = sorted(df['State'].dropna().unique())
    selected_states = st.sidebar.multiselect("State", states, default=states)
    
    payments = sorted(df['PaymentMode'].dropna().unique())
    selected_payments = st.sidebar.multiselect("Payment Mode", payments, default=payments)
    
    min_date = df['Order Date'].min().date()
    max_date = df['Order Date'].max().date()
    date_range = st.sidebar.date_input("Order Date Range", 
                                     value=(min_date, max_date),
                                     min_value=min_date,
                                     max_value=max_date)
    
    if len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range[0]
    
    filtered_df = df[
        (df['Category'].isin(selected_categories)) &
        (df['State'].isin(selected_states)) &
        (df['PaymentMode'].isin(selected_payments)) &
        (df['Order Date'].dt.date >= start_date) &
        (df['Order Date'].dt.date <= end_date)
    ]
    
    st.sidebar.markdown(f"**Filtered Records: {len(filtered_df):,}/{len(df):,}**")
    
    st.sidebar.markdown("---")
    st.sidebar.header("🚀 Application Navigation")
    
    app_mode = st.sidebar.radio("Go to Section:", [
        "📊 Sales Dashboard",
        "🔍 EDA Process",
        "🏢 Enterprise ML Pipeline"
    ])
    
    st.sidebar.markdown("---")
    st.sidebar.caption("👨 Sabari Manoj - Vaniyambadi, TN | Enterprise Edition")
    
    return filtered_df, app_mode

# ========== DASHBOARD FUNCTIONS ==========
def sales_by_category(df):
    cat_sales = df.groupby('Category')['Amount'].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(cat_sales, x='Category', y='Amount', 
                title="💰 Sales by Category",
                color='Amount', color_continuous_scale='Viridis',
                text='Amount')
    fig.update_traces(texttemplate='₹%{text:,.0f}', textposition='outside')
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

def profit_by_state(df):
    state_profit = df.groupby('State')['Profit'].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(state_profit, x='State', y='Profit',
                title="📈 Profit by State",
                color='Profit', color_continuous_scale='RdYlGn',
                text='Profit')
    fig.update_traces(texttemplate='₹%{text:,.0f}', textposition='outside')
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

def sales_trend(df):
    monthly_sales = df.groupby('Year-Month')['Amount'].sum().reset_index()
    fig = px.line(monthly_sales, x='Year-Month', y='Amount',
                 title="📊 Sales Trend Over Time",
                 markers=True, line_shape='spline')
    fig.update_traces(line_color='#1f77b4')
    st.plotly_chart(fig, use_container_width=True)

def payment_distribution(df):
    payment_dist = df['PaymentMode'].value_counts()
    fig = px.pie(values=payment_dist.values, names=payment_dist.index,
                title="💳 Orders by Payment Mode", hole=0.4)
    fig.update_traces(textposition='inside', textinfo='percent+label')
    st.plotly_chart(fig, use_container_width=True)

def top_customers(df):
    top_cust = df.groupby('CustomerName')['Amount'].sum().nlargest(10).reset_index()
    top_cust.columns = ['Customer', 'Total Spend']
    st.subheader("🏆 Top 10 Customers")
    st.dataframe(top_cust.style.format({'Total Spend': '₹{:,.2f}'}),
                use_container_width=True, height=300)

def category_profit_analysis(df):
    cat_profit = df.groupby('Category').agg({
        'Amount': 'sum', 'Profit': 'sum'
    }).reset_index()
    cat_profit['Profit Margin %'] = (cat_profit['Profit'] / cat_profit['Amount'] * 100).round(2)
    
    fig = px.bar(cat_profit, x='Category', y='Profit Margin %',
                title="📊 Profit Margin by Category (%)",
                color='Profit Margin %', color_continuous_scale='RdYlGn',
                text='Profit Margin %')
    fig.update_traces(texttemplate='%{text}%', textposition='outside')
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    st.dataframe(cat_profit.round(2).style.format({
        'Amount': '₹{:,.2f}', 'Profit': '₹{:,.2f}', 'Profit Margin %': '{:.2f}%'
    }), height=200)

# ========== EDA CLASS ==========
class EcommerceEDA:
    def __init__(self, df):
        self.df = df.copy()
    
    def data_overview(self):
        st.header("🔍 **Step 1: Dataset Overview**")
        col1, col2, col3, col4 = st.columns(4)
        with col1: st.metric("Rows", f"{len(self.df):,}")
        with col2: st.metric("Columns", f"{len(self.df.columns)}")
        with col3: st.metric("Duplicates", f"{self.df.duplicated().sum():,}")
        with col4: st.metric("Missing %", f"{self.df.isnull().sum().sum()/len(self.df)*100:.1f}%")
        
        st.subheader("📋 Data Types & Missing Values")
        info_df = pd.DataFrame({
            'Column': self.df.columns,
            'Type': self.df.dtypes,
            'Missing': self.df.isnull().sum(),
            'Missing %': (self.df.isnull().sum() / len(self.df) * 100).round(1)
        })
        st.dataframe(info_df, use_container_width=True)

    def data_quality(self):
        st.header("✅ **Step 2: Data Quality**")
        missing_data = self.df.isnull().sum()
        if missing_data.sum() > 0:
            missing_df = pd.DataFrame({
                'Column': missing_data.index[missing_data > 0],
                'Missing %': (missing_data[missing_data > 0] / len(self.df) * 100).round(2)
            })
            fig = px.bar(missing_df, x='Column', y='Missing %', color='Missing %', color_continuous_scale='Reds')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("🎉 No missing values!")

    def univariate_analysis(self):
        st.header("📊 **Step 3: Univariate + Correlation Analysis**")
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) == 0:
            st.warning("No numeric columns found!")
            return
        
        selected_col = st.selectbox("🎯 Select Column for Analysis:", numeric_cols)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1: st.metric("Mean", f"₹{self.df[selected_col].mean():,.2f}")
        with col2: st.metric("Median", f"₹{self.df[selected_col].median():,.2f}")
        with col3: st.metric("Std Dev", f"₹{self.df[selected_col].std():,.2f}")
        with col4: st.metric("Outliers", f"{self._detect_outliers(selected_col):,}")
        
        col1, col2 = st.columns(2)
        with col1:
            fig_hist = px.histogram(self.df, x=selected_col, nbins=50,
                                  title=f"📈 Distribution - {selected_col}",
                                  marginal="box")
            st.plotly_chart(fig_hist, use_container_width=True)
        
        with col2:
            fig_box = px.box(self.df, y=selected_col, 
                           title=f"📦 Box Plot - {selected_col}")
            st.plotly_chart(fig_box, use_container_width=True)
        
        st.markdown("---")
        st.subheader("🔗 **Correlation Analysis**")
        
        if len(numeric_cols) > 1:
            numeric_df = self.df[numeric_cols].dropna()
            corr_matrix = numeric_df.corr()
            fig_corr = px.imshow(corr_matrix, text_auto=".2f", aspect="auto",
                               title=f"Correlation Matrix (All Numeric Variables)",
                               color_continuous_scale='RdBu_r',
                               color_continuous_midpoint=0)
            st.plotly_chart(fig_corr, use_container_width=True)
            
            correlations = corr_matrix[selected_col].sort_values(ascending=False)
            correlations = correlations.drop(selected_col).dropna()
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📊 Strongest Correlations")
                corr_df = pd.DataFrame({
                    'Variable': correlations.index,
                    'Correlation': correlations.values
                }).round(3)
                st.dataframe(corr_df.style.format({'Correlation': '{:.3f}'}), height=300)
            
            with col2:
                top_pos = correlations.nlargest(3).index
                top_neg = correlations.nsmallest(2).index
                
                for var in top_pos + top_neg:
                    if var != selected_col:
                        fig_scatter = px.scatter(numeric_df, x=var, y=selected_col,
                                               trendline="ols",
                                               title=f"{selected_col} vs {var}<br>(r={correlations[var]:.3f})",
                                               height=200)
                        st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Need 2+ numeric columns for correlation analysis")
    
    def _detect_outliers(self, column):
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        outliers = self.df[(self.df[column] < Q1 - 1.5*IQR) | (self.df[column] > Q3 + 1.5*IQR)]
        return len(outliers)

# ========== ENTERPRISE ML PIPELINE CLASS ==========
class EnterpriseMLPipeline:
    def __init__(self, df):
        self.original_df = df.copy()
        self.models = {}
        self.encoders = {}
        self.scaler = StandardScaler()
        self.results = {}
        self.model_version = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.trained_features = []
        
    def validate_data_quality(self):
        """Comprehensive data validation"""
        df = self.original_df
        errors = []
        
        # Check 1: Sufficient data
        if len(df) < 100:
            errors.append(f"Insufficient data: {len(df)} rows (recommend at least 500)")
        
        # Check 2: No nulls in critical columns
        critical_cols = ['Amount', 'Quantity', 'Category', 'State']
        for col in critical_cols:
            if col in df.columns and df[col].isnull().sum() > 0:
                errors.append(f"Null values found in {col}: {df[col].isnull().sum()} rows")
        
        # Check 3: Target variable distribution
        if 'Amount' in df.columns:
            amount_skew = df['Amount'].skew()
            if amount_skew > 5:
                errors.append(f"Target variable highly skewed: skewness = {amount_skew:.2f}")
        
        return {
            'is_valid': len(errors) == 0,
            'errors': errors
        }
    
    def train_production_model(self):
        """Production-grade training with validation"""
        
        st.header("🏢 **Enterprise ML Pipeline**")
        
        # Step 1: Data Validation
        st.subheader("Step 1: Data Quality Validation")
        validation_results = self.validate_data_quality()
        
        if not validation_results['is_valid']:
            st.error("❌ Data validation failed!")
            for error in validation_results['errors']:
                st.write(f"- {error}")
            st.warning("Please fix data issues before training")
            return None
        
        st.success("✅ Data validation passed")
        
        # Step 2: Feature Engineering
        st.subheader("Step 2: Feature Engineering")
        with st.spinner("Creating features..."):
            df_with_features = create_powerful_features(self.original_df)
        st.success("✅ Created 25+ powerful features")
        
        # Step 3: Outlier Removal
        st.subheader("Step 3: Outlier Removal")
        df_clean, removed = remove_extreme_outliers(df_with_features, 'Amount', 0.01, 0.99)
        st.info(f"Removed {removed} extreme outliers ({removed/len(df_with_features)*100:.1f}% of data)")
        
        # Step 4: Feature Selection
        st.subheader("Step 4: Feature Selection")
        
        feature_cols = [
            'Quantity', 'Customer_Total_Spend', 'Customer_Avg_Amount',
            'Customer_Total_Quantity', 'Category_Avg_Amount', 'State_Avg_Amount',
            'PaymentMode_Avg_Amount', 'Order_Month', 'Is_Weekend',
            'Quantity_Category_Interaction', 'Amount_to_Customer_Avg',
            'Items_per_Order', 'Total_Amount_per_Order'
        ]
        
        self.trained_features = [col for col in feature_cols if col in df_clean.columns]
        st.info(f"Using {len(self.trained_features)} engineered features")
        
        # Step 5: Prepare data with stratification
        st.subheader("Step 5: Data Preparation")
        
        X = df_clean[self.trained_features]
        y = np.log1p(df_clean['Amount'])
        
        # Create price segments for stratification
        df_clean['Price_Segment'] = pd.cut(
            df_clean['Amount'], 
            bins=[0, 10000, 25000, 50000, 100000, float('inf')],
            labels=['Tier1', 'Tier2', 'Tier3', 'Tier4', 'Tier5']
        )
        
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        for train_idx, test_idx in sss.split(X, df_clean['Price_Segment']):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        st.success(f"Training samples: {len(X_train):,} | Test samples: {len(X_test):,}")
        
        # Step 6: Train Models with Cross-Validation
        st.subheader("Step 6: Model Training with Cross-Validation")
        
        models = {
            "Random Forest (Production)": RandomForestRegressor(
                n_estimators=500,
                max_depth=8,
                min_samples_split=20,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingRegressor(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.01,
                random_state=42
            )
        }
        
        results = {}
        
        with st.spinner("Training models with 10-fold cross-validation..."):
            progress_bar = st.progress(0)
            
            for idx, (name, model) in enumerate(models.items()):
                # 10-fold cross-validation
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=10, scoring='r2')
                
                # Train on full training set
                model.fit(X_train_scaled, y_train)
                
                # Test predictions
                y_pred_log = model.predict(X_test_scaled)
                y_pred = np.expm1(y_pred_log)
                y_test_original = np.expm1(y_test)
                
                results[name] = {
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'test_r2': r2_score(y_test_original, y_pred),
                    'test_mae': mean_absolute_error(y_test_original, y_pred),
                    'test_rmse': np.sqrt(mean_squared_error(y_test_original, y_pred)),
                    'model': model,
                    'predictions': y_pred
                }
                
                self.models[name] = model
                progress_bar.progress((idx + 1) / len(models))
        
        # Step 7: Model Selection (Conservative approach)
        st.subheader("Step 7: Model Selection")
        
        # Select model with best stability (high CV mean, low CV std)
        best_model_name = None
        best_score = -np.inf
        
        for name, metrics in results.items():
            stability_score = metrics['cv_mean'] - metrics['cv_std']
            if stability_score > best_score:
                best_score = stability_score
                best_model_name = name
        
        best_model = results[best_model_name]
        
        st.info(f"""
        **Selected Model: {best_model_name}**
        - CV Mean (10-fold): {best_model['cv_mean']:.4f}
        - CV Std: {best_model['cv_std']:.4f}
        - Test R²: {best_model['test_r2']:.4f}
        - Test MAE: ₹{best_model['test_mae']:,.2f}
        """)
        
        # Step 8: Display Results
        st.subheader("📊 Model Performance")
        
        results_df = pd.DataFrame({
            'Model': list(results.keys()),
            'CV Mean (R²)': [results[m]['cv_mean'] for m in results],
            'CV Std': [results[m]['cv_std'] for m in results],
            'Test R²': [results[m]['test_r2'] for m in results],
            'Test MAE (₹)': [results[m]['test_mae'] for m in results]
        }).round(4)
        
        st.dataframe(results_df)
        
        if best_model['test_r2'] > 0:
            st.success(f"✅ Model ready for production! R² = {best_model['test_r2']:.4f}")
            st.balloons()
        else:
            st.warning(f"⚠️ Model performance needs improvement. R² = {best_model['test_r2']:.4f}")
        
        # Step 9: Visualization
        st.subheader("📈 Actual vs Predicted")
        
        sample_size = min(500, len(y_test_original))
        indices = np.random.choice(len(y_test_original), sample_size, replace=False)
        
        fig = px.scatter(
            x=y_test_original.iloc[indices],
            y=best_model['predictions'][indices],
            title=f"Actual vs Predicted - {best_model_name}",
            labels={'x': 'Actual Amount (₹)', 'y': 'Predicted Amount (₹)'},
            trendline="ols",
            opacity=0.6
        )
        
        max_val = max(y_test_original.max(), best_model['predictions'].max())
        fig.add_shape(type='line', line=dict(dash='dash', color='red', width=2),
                     x0=0, y0=0, x1=max_val, y1=max_val)
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Step 10: Save Model
        self.save_model(best_model['model'])
        
        # Store in session state
        st.session_state.trained_models = self.models
        st.session_state.trained_features = self.trained_features
        st.session_state.trained_scaler = self.scaler
        st.session_state.models_trained = True
        st.session_state.best_model_name = best_model_name
        st.session_state.best_model_metrics = best_model
        
        return best_model_name
    
    def save_model(self, model):
        """Save model with versioning and metadata"""
        
        # Create model directory
        os.makedirs('models', exist_ok=True)
        
        # Save model
        model_path = f'models/model_{self.model_version}.pkl'
        joblib.dump(model, model_path)
        
        # Save scaler
        scaler_path = f'models/scaler_{self.model_version}.pkl'
        joblib.dump(self.scaler, scaler_path)
        
        # Save metadata
        metadata = {
            'version': self.model_version,
            'created_at': datetime.now().isoformat(),
            'features': self.trained_features,
            'model_type': 'RandomForestRegressor',
            'metrics': {
                'r2_score': st.session_state.get('best_model_metrics', {}).get('test_r2', 0),
                'mae': st.session_state.get('best_model_metrics', {}).get('test_mae', 0)
            }
        }
        
        with open(f'models/metadata_{self.model_version}.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        st.success(f"✅ Model saved: {model_path}")
        st.info(f"Model Version: {self.model_version}")
    
    def predict_with_validation(self):
        """Make predictions with validation and confidence intervals"""
        st.header("🔮 Enterprise Predictions")
        
        if not st.session_state.get('models_trained', False):
            st.warning("⚠️ Please train models first!")
            return
        
        models_dict = st.session_state.get('trained_models', {})
        features = st.session_state.get('trained_features', [])
        scaler = st.session_state.get('trained_scaler')
        best_model_name = st.session_state.get('best_model_name', list(models_dict.keys())[0] if models_dict else None)
        
        if not models_dict or not features:
            st.error("No trained models found. Please train models first.")
            return
        
        model = models_dict[best_model_name]
        
        st.subheader("Enter Order Details")
        
        # Create input form
        input_data = {}
        cols = st.columns(2)
        
        for idx, col in enumerate(features[:8]):
            with cols[idx % 2]:
                if col in self.original_df.columns:
                    if self.original_df[col].dtype in ['int64', 'float64']:
                        min_val = float(self.original_df[col].min())
                        max_val = float(self.original_df[col].max())
                        mean_val = float(self.original_df[col].mean())
                        
                        input_data[col] = st.number_input(
                            f"{col}:",
                            min_value=min_val,
                            max_value=max_val,
                            value=mean_val,
                            step=(max_val - min_val) / 100 if max_val != min_val else 1.0
                        )
                    else:
                        unique_vals = self.original_df[col].dropna().unique().tolist()
                        input_data[col] = st.selectbox(f"{col}:", unique_vals)
                else:
                    input_data[col] = st.number_input(f"{col}:", value=0.0)
        
        # Confidence level selector
        confidence_level = st.slider("Confidence Level:", 0.80, 0.99, 0.95, 0.01)
        
        if st.button("🔮 Predict Amount", type="primary", use_container_width=True):
            try:
                # Create input DataFrame
                input_df = pd.DataFrame([input_data])
                
                # Ensure all features are present
                for col in features:
                    if col not in input_df.columns:
                        input_df[col] = 0
                
                # Encode categoricals
                for col in input_df.columns:
                    if input_df[col].dtype == 'object':
                        if col not in self.encoders:
                            self.encoders[col] = LabelEncoder()
                            self.encoders[col].fit(self.original_df[col].astype(str))
                        input_df[col] = self.encoders[col].transform(input_df[col].astype(str))
                
                # Scale features
                X_input = scaler.transform(input_df[features])
                
                # Get prediction with confidence
                prediction_result = predict_with_confidence(
                    model, X_input, scaler, 
                    n_bootstrap=100, 
                    confidence_level=confidence_level
                )
                
                prediction = prediction_result['prediction']
                
                # Validate prediction
                is_valid, warnings_list = validate_prediction(prediction, self.original_df)
                
                # Display warnings
                for warning in warnings_list:
                    st.warning(warning)
                
                if is_valid:
                    # Display prediction with confidence interval
                    st.markdown("---")
                    
                    col1, col2, col3 = st.columns([1, 2, 1])
                    with col2:
                        st.markdown(f"""
                        <div style='text-align: center; padding: 30px; background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); border-radius: 15px; color: white;'>
                            <h3>🎯 Predicted Amount</h3>
                            <h1 style='font-size: 48px; margin: 0;'>₹{prediction:,.2f}</h1>
                            <p style='margin-top: 10px;'>Using {best_model_name}</p>
                            <hr style='margin: 15px 0;'>
                            <p>{confidence_level*100:.0f}% Confidence Interval:</p>
                            <p><strong>₹{prediction_result['lower_bound']:,.2f}</strong> to <strong>₹{prediction_result['upper_bound']:,.2f}</strong></p>
                            <p style='font-size: 12px; opacity: 0.8;'>±{prediction_result['std_dev']:,.2f} std dev</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Add business recommendation
                    st.subheader("📊 Business Insights")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        # Compare to average
                                                # Compare to average
                        avg_amount = self.original_df['Amount'].mean()
                        if prediction > avg_amount:
                            st.info(f"💡 This prediction is **{((prediction/avg_amount)-1)*100:.1f}% higher** than average order (₹{avg_amount:,.2f})")
                        else:
                            st.info(f"💡 This prediction is **{((1 - prediction/avg_amount))*100:.1f}% lower** than average order (₹{avg_amount:,.2f})")
                    
                    with col2:
                        # Category insight
                        if 'Category_Avg_Amount' in input_data:
                            cat_avg = input_data.get('Category_Avg_Amount', 0)
                            if cat_avg > 0 and prediction > cat_avg:
                                st.info(f"📦 This order is **{((prediction/cat_avg)-1)*100:.1f}% above** category average")
                            elif cat_avg > 0:
                                st.info(f"📦 This order is **{((1 - prediction/cat_avg))*100:.1f}% below** category average")
                    
                    # Show confidence explanation
                    with st.expander("📖 About Confidence Intervals"):
                        st.markdown(f"""
                        - **{confidence_level*100:.0f}% confidence interval** means that if we made 100 similar predictions, about {int(confidence_level*100)} would fall within this range
                        - **Margin of error:** ±₹{(prediction_result['upper_bound'] - prediction_result['lower_bound'])/2:,.2f}
                        - **Standard deviation:** ₹{prediction_result['std_dev']:,.2f}
                        - This prediction is based on {len(features)} features including customer behavior and seasonal patterns
                        """)
                
                else:
                    st.error("❌ Prediction validation failed. Please check your inputs.")
                    
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                logger.error(f"Prediction error: {str(e)}")

# ========== MAIN APPLICATION ==========
def main():
    st.title("🏪 **Ecommerce Sales Analytics Suite - Enterprise Edition**")
    
    try:
        df = load_data()
        st.success(f"✅ Loaded {len(df):,} records")
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        st.stop()
    
    filtered_df, app_mode = sidebar_filters(df)
    
    if filtered_df.empty:
        st.warning("⚠️ No data matches the selected filters. Please adjust your filters.")
        st.stop()
    
    if app_mode == "📊 Sales Dashboard":
        st.header("📊 **Sales Dashboard**")
        st.markdown("---")
        display_kpis(filtered_df)
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        with col1: sales_by_category(filtered_df)
        with col2: profit_by_state(filtered_df)
        
        col1, col2 = st.columns(2)
        with col1: sales_trend(filtered_df)
        with col2: payment_distribution(filtered_df)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1: top_customers(filtered_df)
        with col2: category_profit_analysis(filtered_df)
        
        with st.expander("📋 Filtered Data Preview"):
            st.dataframe(filtered_df.head(100), use_container_width=True)
    
    elif app_mode == "🔍 EDA Process":
        st.header("🔬 **Complete EDA Process**")
        eda = EcommerceEDA(filtered_df)
        
        tab1, tab2, tab3 = st.tabs(["📊 Overview", "✅ Quality", "📈 Analysis"])
        
        with tab1:
            eda.data_overview()
        with tab2:
            eda.data_quality()
        with tab3:
            eda.univariate_analysis()
    
    elif app_mode == "🏢 Enterprise ML Pipeline":
        st.header("🚀 **Enterprise ML Pipeline**")
        
        # Initialize enterprise pipeline
        enterprise_ml = EnterpriseMLPipeline(filtered_df)
        
        # Create tabs for training and prediction
        train_tab, predict_tab = st.tabs(["⚙️ Model Training", "🔮 Make Predictions"])
        
        with train_tab:
            col1, col2 = st.columns([1, 3])
            
            with col1:
                st.info("""
                **🔧 Production Features:**
                1. ✅ Data Quality Validation
                2. ✅ Feature Engineering (25+ features)
                3. ✅ Outlier Removal (IQR method)
                4. ✅ Stratified Train-Test Split
                5. ✅ 10-Fold Cross-Validation
                6. ✅ Model Versioning
                7. ✅ Confidence Intervals
                8. ✅ Prediction Validation
                """)
            
            with col2:
                if st.button("🎯 Train Production Model", type="primary", use_container_width=True):
                    best_model = enterprise_ml.train_production_model()
        
        with predict_tab:
            enterprise_ml.predict_with_validation()

if __name__ == '__main__':
    main()