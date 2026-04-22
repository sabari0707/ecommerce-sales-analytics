import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(layout="wide", page_title="Ecommerce Sales Analytics Suite")

@st.cache_data
def load_data():
    """Load and prepare ecommerce dataset"""
    df = pd.read_csv("Sales Dataset.csv")
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Year-Month'] = pd.to_datetime(df['Year-Month'], format='%Y-%m')
    return df

def create_powerful_features(df):
    """
    Create features that predict sales amount
    """
    df = df.copy()
    
    # Select only numeric columns for aggregations
    numeric_cols = ['Amount', 'Quantity', 'Profit']
    
    # 1. CUSTOMER-LEVEL FEATURES (Most important!)
    customer_stats = df.groupby('CustomerName')[numeric_cols].agg({
        'Amount': ['mean', 'sum', 'std', 'median'],
        'Quantity': ['mean', 'sum'],
        'Profit': ['mean', 'sum']
    }).round(2)
    
    # Flatten column names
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
    df['Order_Hour'] = df['Order Date'].dt.hour if 'Order Date' in df else 12
    df['Is_Weekend'] = (df['Order_DayOfWeek'] >= 5).astype(int)
    df['Is_Month_Start'] = (df['Order Date'].dt.day <= 7).astype(int)
    df['Is_Month_End'] = (df['Order Date'].dt.day >= 21).astype(int)
    
    # 6. INTERACTION FEATURES (Powerful combinations)
    df['Quantity_Category_Interaction'] = df['Quantity'] * df['Category_Avg_Amount']
    df['Quantity_State_Interaction'] = df['Quantity'] * df['State_Avg_Amount']
    
    # 7. RATIO AND PERCENTAGE FEATURES
    df['Amount_to_Customer_Avg'] = df['Amount'] / (df['Customer_Avg_Amount'] + 1)
    df['Amount_to_Category_Avg'] = df['Amount'] / (df['Category_Avg_Amount'] + 1)
    df['Quantity_to_Customer_Avg'] = df['Quantity'] / (df['Customer_Avg_Quantity'] + 1)
    
    # 8. Order-level features
    df['Items_per_Order'] = df.groupby('Order ID')['Quantity'].transform('sum')
    df['Total_Amount_per_Order'] = df.groupby('Order ID')['Amount'].transform('sum')
    
    # Fill NaN for numeric columns
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
    
    # Fill remaining NaN with 0 for numeric columns only
    df[numeric_columns] = df[numeric_columns].fillna(0)
    
    # Remove infinite values
    df[numeric_columns] = df[numeric_columns].replace([np.inf, -np.inf], np.nan)
    df[numeric_columns] = df[numeric_columns].fillna(0)
    
    return df

def remove_extreme_outliers(df, column, lower_percentile=0.01, upper_percentile=0.99):
    """Remove extreme outliers to improve model performance"""
    lower = df[column].quantile(lower_percentile)
    upper = df[column].quantile(upper_percentile)
    df_clean = df[(df[column] >= lower) & (df[column] <= upper)]
    removed = len(df) - len(df_clean)
    return df_clean, removed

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
        "🤖 ML Pipeline"
    ])
    
    st.sidebar.markdown("---")
    st.sidebar.caption("👨 Sabari Manoj - Vaniyambadi, TN")
    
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

# ========== ML PIPELINE CLASS ==========
class MLPipeline:
    def __init__(self, df):
        self.original_df = df.copy()
        self.models = {}
        self.encoders = {}
        self.scaler = StandardScaler()
        self.results = {}
        
    def train_models(self):
        """Train models with feature engineering"""
        
        st.header("🚀 **ML Pipeline - With Feature Engineering**")
        
        # Step 1: Create powerful features
        st.subheader("Step 1: Creating Powerful Features")
        with st.spinner("Creating engineered features..."):
            df_with_features = create_powerful_features(self.original_df)
            st.success("✅ Created 25+ powerful features!")
            
            # Show new features
            new_features = [col for col in df_with_features.columns if col not in self.original_df.columns]
            st.write(f"**New features added:** {', '.join(new_features[:15])}")
        
        # Step 2: Remove outliers
        st.subheader("Step 2: Removing Extreme Outliers")
        df_clean, removed = remove_extreme_outliers(df_with_features, 'Amount', 0.01, 0.99)
        st.info(f"Removed {removed} extreme outliers ({removed/len(df_with_features)*100:.1f}% of data)")
        
        # Step 3: Select best features
        st.subheader("Step 3: Feature Selection")
        
        # Use engineered features that actually predict Amount
        feature_cols = [
            'Quantity',
            'Customer_Total_Spend',
            'Customer_Avg_Amount',
            'Customer_Total_Quantity',
            'Category_Avg_Amount',
            'State_Avg_Amount',
            'PaymentMode_Avg_Amount',
            'Order_Month',
            'Is_Weekend',
            'Quantity_Category_Interaction',
            'Amount_to_Customer_Avg',
            'Items_per_Order',
            'Total_Amount_per_Order',
        ]
        
        # Keep only features that exist
        available_features = [col for col in feature_cols if col in df_clean.columns]
        
        st.info(f"Using {len(available_features)} engineered features")
        st.write("**Features being used:**")
        for i, feat in enumerate(available_features[:10]):
            st.write(f"{i+1}. {feat}")
        
        # Step 4: Prepare data
        X = df_clean[available_features]
        y = df_clean['Amount']
        
        # Step 5: Log transform target
        st.subheader("Step 4: Target Transformation")
        y_log = np.log1p(y)
        st.info("Applied log transformation to target variable (Amount)")
        
        # Step 6: Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_log, test_size=0.2, random_state=42
        )
        
        # Step 7: Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Step 8: Train models
        st.subheader("Step 5: Training Models")
        
        models = {
            "Random Forest (Recommended)": RandomForestRegressor(
                n_estimators=200, 
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            ),
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(
                max_depth=8,
                min_samples_split=10,
                random_state=42
            ),
            "K-Neighbors": KNeighborsRegressor(n_neighbors=10, weights='distance'),
            "Support Vector (SVR)": SVR(kernel='rbf', C=10.0, epsilon=0.1)
        }
        
        results = {}
        
        with st.spinner("Training models... This may take a moment"):
            progress_bar = st.progress(0)
            
            for idx, (name, model) in enumerate(models.items()):
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Predict (in original scale)
                y_pred_log = model.predict(X_test_scaled)
                y_pred = np.expm1(y_pred_log)
                y_test_original = np.expm1(y_test)
                
                # Calculate metrics
                r2 = r2_score(y_test_original, y_pred)
                mae = mean_absolute_error(y_test_original, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
                mape = np.mean(np.abs((y_test_original - y_pred) / (y_test_original + 1))) * 100
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
                
                results[name] = {
                    'R² Score': r2,
                    'MAE (₹)': mae,
                    'RMSE (₹)': rmse,
                    'MAPE (%)': mape,
                    'CV Mean': cv_scores.mean(),
                    'CV Std': cv_scores.std(),
                    'model': model,
                    'predictions': y_pred
                }
                
                self.models[name] = model
                progress_bar.progress((idx + 1) / len(models))
        
        # Step 9: Display results
        st.subheader("📊 MODEL PERFORMANCE")
        
        results_df = pd.DataFrame(results).T.round(2)
        results_df = results_df.sort_values('R² Score', ascending=False)
        
        # Highlight positive R² scores
        def color_r2(val):
            if val > 0.3:
                return 'background-color: #90EE90'
            elif val > 0:
                return 'background-color: #FFE4B5'
            else:
                return 'background-color: #FFB6C1'
        
        st.dataframe(results_df[['R² Score', 'MAE (₹)', 'RMSE (₹)', 'MAPE (%)', 'CV Mean']]
                    .style.applymap(color_r2, subset=['R² Score'])
                    .format({'R² Score': '{:.4f}', 'MAE (₹)': '₹{:.2f}', 
                            'RMSE (₹)': '₹{:.2f}', 'MAPE (%)': '{:.2f}%'}))
        
        # Check results
        best_model = results_df.index[0]
        best_r2 = results_df.loc[best_model, 'R² Score']
        
        st.markdown("---")
        
        if best_r2 > 0:
            st.success(f"✅ **SUCCESS! R² Score: {best_r2:.4f}**")
            st.balloons()
            st.markdown("""
            **What was applied:**
            - Customer-level features (total spend, average order)
            - Category and state averages
            - Log transformation to target variable
            - Outlier removal
            - Interaction features
            """)
        else:
            st.warning(f"⚠️ R² Score: {best_r2:.4f}")
            st.info("""
            **Suggestions:**
            1. Try Classification instead of Regression
            2. Predict 'Profit' instead of 'Amount'
            3. Use more aggressive outlier removal
            """)
        
        # Best model details
        st.subheader(f"🏆 Best Model: {best_model}")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("R² Score", f"{results[best_model]['R² Score']:.4f}")
        with col2:
            st.metric("MAE", f"₹{results[best_model]['MAE (₹)']:,.2f}")
        with col3:
            st.metric("Cross-Validation R²", f"{results[best_model]['CV Mean']:.4f}")
        
        # Visualization
        st.subheader("📈 Actual vs Predicted Sales")
        
        # Sample data for visualization (limit to 500 points for performance)
        sample_size = min(500, len(y_test_original))
        indices = np.random.choice(len(y_test_original), sample_size, replace=False)
        
        fig = px.scatter(
            x=y_test_original.iloc[indices], 
            y=results[best_model]['predictions'][indices],
            title=f"Actual vs Predicted Amount - {best_model} (R² = {best_r2:.3f})",
            labels={'x': 'Actual Amount (₹)', 'y': 'Predicted Amount (₹)'},
            trendline="ols",
            opacity=0.6
        )
        
        # Add perfect prediction line
        max_val = max(y_test_original.max(), results[best_model]['predictions'].max())
        fig.add_shape(type='line', line=dict(dash='dash', color='red', width=2),
                     x0=0, y0=0, x1=max_val, y1=max_val)
        
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        if hasattr(results[best_model]['model'], 'feature_importances_'):
            st.subheader("📊 Feature Importance")
            importance_df = pd.DataFrame({
                'Feature': available_features,
                'Importance': results[best_model]['model'].feature_importances_
            }).sort_values('Importance', ascending=False)
            
            fig_imp = px.bar(importance_df.head(10), 
                           x='Importance', y='Feature',
                           orientation='h', 
                           title="Top 10 Most Important Features",
                           color='Importance', 
                           color_continuous_scale='Viridis',
                           height=400)
            st.plotly_chart(fig_imp, use_container_width=True)
        
        # Store models for prediction
        st.session_state.trained_models = self.models
        st.session_state.trained_features = available_features
        st.session_state.trained_scaler = self.scaler
        st.session_state.models_trained = True
        
        return best_model
    
    def predict_new(self):
        """Make predictions with trained pipeline"""
        st.header("🔮 Make New Predictions")
        
        if not st.session_state.get('models_trained', False):
            st.warning("⚠️ Please train models first!")
            return
        
        models_dict = st.session_state.get('trained_models', {})
        features = st.session_state.get('trained_features', [])
        scaler = st.session_state.get('trained_scaler')
        
        if not models_dict or not features:
            st.error("No trained models found. Please train models first.")
            return
        
        model_name = st.selectbox("Select Model:", list(models_dict.keys()))
        model = models_dict[model_name]
        
        st.subheader("Enter Values for Prediction")
        
        # Create input form for each feature
        input_data = {}
        cols = st.columns(2)
        
        # Use original data for reference
        df_original = self.original_df
        
        for idx, col in enumerate(features[:10]):
            with cols[idx % 2]:
                if col in df_original.columns and df_original[col].dtype in ['int64', 'float64']:
                    # Numeric feature
                    min_val = float(df_original[col].min())
                    max_val = float(df_original[col].max())
                    mean_val = float(df_original[col].mean())
                    
                    input_data[col] = st.number_input(
                        f"{col}:",
                        min_value=min_val,
                        max_value=max_val,
                        value=mean_val,
                        step=(max_val - min_val) / 100 if max_val != min_val else 1.0
                    )
                elif col in df_original.columns:
                    # Categorical feature (if any)
                    unique_vals = df_original[col].dropna().unique().tolist()
                    input_data[col] = st.selectbox(f"{col}:", unique_vals)
                else:
                    # Engineered feature - use default
                    input_data[col] = st.number_input(f"{col}:", value=0.0)
        
        if st.button("🔮 Predict Amount", type="primary"):
            try:
                # Create input DataFrame
                input_df = pd.DataFrame([input_data])
                
                # Ensure all features are present
                for col in features:
                    if col not in input_df.columns:
                        input_df[col] = 0
                
                # Encode categoricals if any
                for col in input_df.columns:
                    if input_df[col].dtype == 'object':
                        if col not in self.encoders:
                            self.encoders[col] = LabelEncoder()
                            self.encoders[col].fit(df_original[col].astype(str))
                        input_df[col] = self.encoders[col].transform(input_df[col].astype(str))
                
                # Scale features
                X_input = scaler.transform(input_df[features])
                
                # Predict (log scale)
                prediction_log = model.predict(X_input)[0]
                prediction = np.expm1(prediction_log)
                
                # Display prediction
                st.markdown("---")
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.markdown(f"""
                    <div style='text-align: center; padding: 30px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; color: white;'>
                        <h3>🎯 Predicted Amount</h3>
                        <h1 style='font-size: 48px; margin: 0;'>₹{prediction:,.2f}</h1>
                        <p style='margin-top: 10px;'>Using {model_name}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")

# ========== MAIN APPLICATION ==========
def main():
    st.title("🏪 **Ecommerce Sales Analytics Suite**")
    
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
    
    elif app_mode == "🤖 ML Pipeline":
        st.header("🚀 **ML Pipeline**")
        
        # Initialize pipeline
        ml_pipeline = MLPipeline(filtered_df)
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            st.info("""
            **Techniques Applied:**
            1. ✅ Customer-level features
            2. ✅ Category/State averages
            3. ✅ Log transformation
            4. ✅ Outlier removal
            5. ✅ Interaction features
            """)
        
        with col2:
            if st.button("🎯 Train Models", type="primary", use_container_width=True):
                best_model = ml_pipeline.train_models()
        
        # Prediction section after training
        if st.session_state.get('models_trained', False):
            st.markdown("---")
            ml_pipeline.predict_new()

if __name__ == '__main__':
    main()