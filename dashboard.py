import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(layout="wide", page_title="Ecommerce Sales Analytics Suite")

@st.cache_data
def load_data():
    df = pd.read_csv("Sales Dataset.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Year-Month"] = pd.to_datetime(df["Year-Month"], format="%Y-%m")
    return df

def create_powerful_features(df):
    df = df.copy()

    customer_stats = df.groupby("CustomerName").agg({
        "Amount": ["mean", "sum", "std", "median"],
        "Quantity": ["mean", "sum"],
        "Profit": ["mean", "sum"]
    }).round(2)

    customer_stats.columns = [
        "Customer_Avg_Amount", "Customer_Total_Spend",
        "Customer_Std_Amount", "Customer_Median_Amount",
        "Customer_Avg_Quantity", "Customer_Total_Quantity",
        "Customer_Avg_Profit", "Customer_Total_Profit"
    ]
    df = df.merge(customer_stats, on="CustomerName", how="left")

    category_stats = df.groupby("Category")["Amount"].agg(["mean", "median", "std", "count"]).round(2)
    category_stats.columns = ["Category_Avg_Amount", "Category_Median_Amount", "Category_Std_Amount", "Category_Count"]
    df = df.merge(category_stats, on="Category", how="left")

    state_stats = df.groupby("State")["Amount"].agg(["mean", "median", "std", "count"]).round(2)
    state_stats.columns = ["State_Avg_Amount", "State_Median_Amount", "State_Std_Amount", "State_Count"]
    df = df.merge(state_stats, on="State", how="left")

    payment_stats = df.groupby("PaymentMode")["Amount"].agg(["mean", "count"]).round(2)
    payment_stats.columns = ["PaymentMode_Avg_Amount", "PaymentMode_Frequency"]
    df = df.merge(payment_stats, on="PaymentMode", how="left")

    df["Order_Year"] = df["Order Date"].dt.year
    df["Order_Month"] = df["Order Date"].dt.month
    df["Order_Day"] = df["Order Date"].dt.day
    df["Order_DayOfWeek"] = df["Order Date"].dt.dayofweek
    df["Is_Weekend"] = (df["Order_DayOfWeek"] >= 5).astype(int)

    df["Quantity_Category_Interaction"] = df["Quantity"] * df["Category_Avg_Amount"]
    df["Quantity_State_Interaction"] = df["Quantity"] * df["State_Avg_Amount"]

    df["Amount_to_Customer_Avg"] = df["Amount"] / (df["Customer_Avg_Amount"] + 1)
    df["Amount_to_Category_Avg"] = df["Amount"] / (df["Category_Avg_Amount"] + 1)

    df["Items_per_Order"] = df.groupby("Order ID")["Quantity"].transform("sum")
    df["Total_Amount_per_Order"] = df.groupby("Order ID")["Amount"].transform("sum")

    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], 0).fillna(0)
    return df

def cap_outliers(df, column):
    df = df.copy()
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df[column] = df[column].clip(lower=lower, upper=upper)
    return df, lower, upper

def display_kpis(df):
    c1, c2, c3, c4, c5 = st.columns(5)
    total_amount = df["Amount"].sum()
    total_profit = df["Profit"].sum()
    total_orders = df["Order ID"].nunique()
    total_quantity = df["Quantity"].sum()
    avg_order_value = total_amount / total_orders if total_orders > 0 else 0

    with c1:
        st.metric("Total Sales", f"₹{total_amount:,.2f}")
    with c2:
        st.metric("Total Profit", f"₹{total_profit:,.2f}")
    with c3:
        st.metric("Total Orders", total_orders)
    with c4:
        st.metric("Total Quantity", total_quantity)
    with c5:
        st.metric("Avg Order Value", f"₹{avg_order_value:,.2f}")

def sidebar_filters(df):
    st.sidebar.header("🔍 Filters")

    categories = sorted(df["Category"].dropna().unique())
    states = sorted(df["State"].dropna().unique())
    payments = sorted(df["PaymentMode"].dropna().unique())

    selected_categories = st.sidebar.multiselect("Category", categories, default=categories)
    selected_states = st.sidebar.multiselect("State", states, default=states)
    selected_payments = st.sidebar.multiselect("Payment Mode", payments, default=payments)

    min_date = df["Order Date"].min().date()
    max_date = df["Order Date"].max().date()
    date_range = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range[0]

    filtered_df = df[
        (df["Category"].isin(selected_categories)) &
        (df["State"].isin(selected_states)) &
        (df["PaymentMode"].isin(selected_payments)) &
        (df["Order Date"].dt.date >= start_date) &
        (df["Order Date"].dt.date <= end_date)
    ]

    st.sidebar.markdown(f"**Filtered Records: {len(filtered_df):,}/{len(df):,}**")
    st.sidebar.markdown("---")
    st.sidebar.header("🚀 Navigation")
    app_mode = st.sidebar.radio("Go to Section:", ["📊 Sales Dashboard", "🔍 EDA Process", "🤖 ML Pipeline"])
    st.sidebar.markdown("---")
    st.sidebar.caption("👨 Sabari Manoj - Vaniyambadi, TN")
    return filtered_df, app_mode

def sales_by_category(df):
    cat_sales = df.groupby("Category")["Amount"].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(cat_sales, x="Category", y="Amount", title="💰 Sales by Category",
                 color="Amount", color_continuous_scale="Viridis", text="Amount")
    fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

def profit_by_state(df):
    state_profit = df.groupby("State")["Profit"].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(state_profit, x="State", y="Profit", title="📈 Profit by State",
                 color="Profit", color_continuous_scale="RdYlGn", text="Profit")
    fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

def sales_trend(df):
    monthly_sales = df.groupby("Year-Month")["Amount"].sum().reset_index()
    fig = px.line(monthly_sales, x="Year-Month", y="Amount", title="📊 Sales Trend Over Time", markers=True)
    st.plotly_chart(fig, use_container_width=True)

def payment_distribution(df):
    payment_dist = df["PaymentMode"].value_counts()
    fig = px.pie(values=payment_dist.values, names=payment_dist.index, title="💳 Orders by Payment Mode", hole=0.4)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig, use_container_width=True)

def top_customers(df):
    top_cust = df.groupby("CustomerName")["Amount"].sum().nlargest(10).reset_index()
    top_cust.columns = ["Customer", "Total Spend"]
    st.subheader("🏆 Top 10 Customers")
    st.dataframe(top_cust.style.format({"Total Spend": "₹{:,.2f}"}), use_container_width=True, height=300)

def category_profit_analysis(df):
    cat_profit = df.groupby("Category").agg({"Amount": "sum", "Profit": "sum"}).reset_index()
    cat_profit["Profit Margin %"] = (cat_profit["Profit"] / cat_profit["Amount"] * 100).round(2)

    fig = px.bar(cat_profit, x="Category", y="Profit Margin %",
                 title="📊 Profit Margin by Category (%)",
                 color="Profit Margin %", color_continuous_scale="RdYlGn",
                 text="Profit Margin %")
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(cat_profit.round(2).style.format({
        "Amount": "₹{:,.2f}", "Profit": "₹{:,.2f}", "Profit Margin %": "{:.2f}%"
    }), height=200)

class EcommerceEDA:
    def __init__(self, df):
        self.df = df.copy()

    def data_overview(self):
        st.header("🔍 **Step 1: Dataset Overview**")
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.metric("Rows", f"{len(self.df):,}")
        with c2: st.metric("Columns", f"{len(self.df.columns)}")
        with c3: st.metric("Duplicates", f"{self.df.duplicated().sum():,}")
        with c4: st.metric("Missing %", f"{self.df.isnull().sum().sum()/len(self.df)*100:.1f}%")

        st.subheader("📋 Data Types & Missing Values")
        info_df = pd.DataFrame({
            "Column": self.df.columns,
            "Type": self.df.dtypes,
            "Missing": self.df.isnull().sum(),
            "Missing %": (self.df.isnull().sum() / len(self.df) * 100).round(1)
        })
        st.dataframe(info_df, use_container_width=True)

    def data_quality(self):
        st.header("✅ **Step 2: Data Quality**")
        missing_data = self.df.isnull().sum()
        if missing_data.sum() > 0:
            missing_df = pd.DataFrame({
                "Column": missing_data.index[missing_data > 0],
                "Missing %": (missing_data[missing_data > 0] / len(self.df) * 100).round(2)
            })
            fig = px.bar(missing_df, x="Column", y="Missing %", color="Missing %", color_continuous_scale="Reds")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("🎉 No missing values!")

    def univariate_analysis(self):
        st.header("📊 **Step 3: Univariate + Correlation Analysis**")
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            st.warning("No numeric columns found!")
            return

        selected_col = st.selectbox("🎯 Select Column for Analysis:", numeric_cols)
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.metric("Mean", f"₹{self.df[selected_col].mean():,.2f}")
        with c2: st.metric("Median", f"₹{self.df[selected_col].median():,.2f}")
        with c3: st.metric("Std Dev", f"₹{self.df[selected_col].std():,.2f}")
        with c4: st.metric("Outliers", f"{self._detect_outliers(selected_col):,}")

        c1, c2 = st.columns(2)
        with c1:
            fig_hist = px.histogram(self.df, x=selected_col, nbins=50, title=f"📈 Distribution - {selected_col}", marginal="box")
            st.plotly_chart(fig_hist, use_container_width=True)
        with c2:
            fig_box = px.box(self.df, y=selected_col, title=f"📦 Box Plot - {selected_col}")
            st.plotly_chart(fig_box, use_container_width=True)

        st.markdown("---")
        st.subheader("🔗 **Correlation Analysis**")

        if len(numeric_cols) > 1:
            numeric_df = self.df[numeric_cols].dropna()
            corr_matrix = numeric_df.corr()
            fig_corr = px.imshow(corr_matrix, text_auto=".2f", aspect="auto",
                                 title="Correlation Matrix (All Numeric Variables)",
                                 color_continuous_scale="RdBu_r", color_continuous_midpoint=0)
            st.plotly_chart(fig_corr, use_container_width=True)

            correlations = corr_matrix[selected_col].sort_values(ascending=False).drop(selected_col, errors="ignore").dropna()

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("📊 Strongest Correlations")
                corr_df = pd.DataFrame({"Variable": correlations.index, "Correlation": correlations.values}).round(3)
                st.dataframe(corr_df.style.format({"Correlation": "{:.3f}"}), height=300)
            with c2:
                top_vars = list(correlations.nlargest(3).index) + list(correlations.nsmallest(2).index)
                shown = set()
                for var in top_vars:
                    if var != selected_col and var not in shown:
                        shown.add(var)
                        fig_scatter = px.scatter(numeric_df, x=var, y=selected_col, trendline="ols",
                                                 title=f"{selected_col} vs {var}<br>(r={correlations[var]:.3f})", height=200)
                        st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Need 2+ numeric columns for correlation analysis")

    def _detect_outliers(self, column):
        q1 = self.df[column].quantile(0.25)
        q3 = self.df[column].quantile(0.75)
        iqr = q3 - q1
        return len(self.df[(self.df[column] < q1 - 1.5 * iqr) | (self.df[column] > q3 + 1.5 * iqr)])

def main():
    st.title("🏪 Ecommerce Sales Analytics Suite")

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

    if "base_df" not in st.session_state:
        st.session_state.base_df = filtered_df.copy()
    if "ml_df" not in st.session_state:
        st.session_state.ml_df = st.session_state.base_df.copy()
    if "feature_engineering_applied" not in st.session_state:
        st.session_state.feature_engineering_applied = False
    if "outliers_capped" not in st.session_state:
        st.session_state.outliers_capped = False
    if "models_trained" not in st.session_state:
        st.session_state.models_trained = False
    if "last_results" not in st.session_state:
        st.session_state.last_results = pd.DataFrame()

    if app_mode == "📊 Sales Dashboard":
        st.header("📊 **Sales Dashboard**")
        st.markdown("---")
        display_kpis(filtered_df)
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            sales_by_category(filtered_df)
            sales_trend(filtered_df)
        with c2:
            profit_by_state(filtered_df)
            payment_distribution(filtered_df)
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            top_customers(filtered_df)
        with c2:
            category_profit_analysis(filtered_df)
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

        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Outlier Detection",
            "🔧 Feature Engineering",
            "🎯 Model Training",
            "🔮 Predictions"
        ])

        with tab1:
            st.header("Outlier Detection & Treatment")
            current_data = st.session_state.ml_df.copy()
            numeric_cols = current_data.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                selected_col = st.selectbox("Select column to check for outliers:", numeric_cols, key="outlier_col")
                q1 = current_data[selected_col].quantile(0.25)
                q3 = current_data[selected_col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers = current_data[(current_data[selected_col] < lower) | (current_data[selected_col] > upper)]

                c1, c2, c3 = st.columns(3)
                with c1: st.metric("Lower Bound", f"{lower:.2f}")
                with c2: st.metric("Upper Bound", f"{upper:.2f}")
                with c3: st.metric("Outliers Found", len(outliers))

                fig = px.box(current_data, y=selected_col, title=f"Distribution of {selected_col}")
                fig.add_hline(y=lower, line_dash="dash", line_color="red")
                fig.add_hline(y=upper, line_dash="dash", line_color="red")
                st.plotly_chart(fig, use_container_width=True)

                if st.button("✂️ Cap Outliers", key="cap_btn"):
                    st.session_state.ml_df = current_data.copy()
                    st.session_state.ml_df, _, _ = cap_outliers(st.session_state.ml_df, selected_col)
                    st.session_state.outliers_capped = True
                    st.success(f"✅ Capped {len(outliers)} outliers in {selected_col}!")
                    st.rerun()

        with tab2:
            st.header("Feature Engineering")
            c1, c2 = st.columns(2)

            with c1:
                if st.button("🔧 Apply Feature Engineering", type="primary", use_container_width=True):
                    st.session_state.ml_df = create_powerful_features(st.session_state.ml_df)
                    st.session_state.feature_engineering_applied = True
                    st.success("✅ Feature engineering applied successfully!")
                    st.rerun()

            with c2:
                if st.button("🔄 Reset to Original Data", use_container_width=True):
                    st.session_state.ml_df = st.session_state.base_df.copy()
                    st.session_state.feature_engineering_applied = False
                    st.session_state.outliers_capped = False
                    st.session_state.models_trained = False
                    st.session_state.last_results = pd.DataFrame()
                    st.success("✅ Reset to original data!")
                    st.rerun()

            current_data = st.session_state.ml_df
            if st.session_state.feature_engineering_applied:
                st.success(f"✅ Feature engineering applied! Total columns: {len(current_data.columns)}")
            else:
                st.warning("⚠️ Feature engineering not applied yet")

            with st.expander("Preview Current Data"):
                st.dataframe(current_data.head(10))
                st.info(f"Shape: {current_data.shape[0]} rows × {current_data.shape[1]} columns")

        with tab3:
            st.header("Model Training")
            current_data = st.session_state.ml_df.copy()
            problem_type = st.radio("Select Problem Type:", ["Regression", "Classification"], horizontal=True)

            if problem_type == "Regression":
                target_options = [t for t in ["Amount", "Profit", "Quantity"] if t in current_data.columns]
                target = st.selectbox("Select Target Variable:", target_options)
            else:
                categorical_cols = current_data.select_dtypes(include=["object"]).columns.tolist()
                target = st.selectbox("Select Target Variable:", categorical_cols)

            exclude_cols = [target, "Order ID", "CustomerName", "Order Date", "Year-Month"]
            available_features = [col for col in current_data.columns if col not in exclude_cols]

            default_features = ["Quantity", "Customer_Total_Spend", "Customer_Avg_Amount", "Order_Month"] if st.session_state.feature_engineering_applied else ["Quantity", "Category", "State", "PaymentMode"]
            default_selected = [f for f in default_features if f in available_features]
            features = st.multiselect("Select Features:", available_features, default=default_selected)

            st.subheader("Select Models")
            c1, c2 = st.columns(2)
            selected_models = []
            with c1:
                if st.checkbox("Random Forest", value=True):
                    selected_models.append("rf")
                if st.checkbox("Linear/Logistic Regression", value=True):
                    selected_models.append("lr")
            with c2:
                if st.checkbox("Decision Tree", value=False):
                    selected_models.append("dt")
                if st.checkbox("K-Neighbors", value=False):
                    selected_models.append("knn")

            if st.button("🚀 Train Models", type="primary", use_container_width=True):
                if not features:
                    st.error("Please select at least one feature!")
                else:
                    df_encoded = current_data.copy()
                    for col in features:
                        if df_encoded[col].dtype == "object":
                            le = LabelEncoder()
                            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

                    X = df_encoded[features]

                    if problem_type == "Regression":
                        y = df_encoded[target]
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                        scaler = StandardScaler()
                        X_train = scaler.fit_transform(X_train)
                        X_test = scaler.transform(X_test)

                        results = {}
                        if "rf" in selected_models:
                            rf = RandomForestRegressor(n_estimators=100, random_state=42)
                            rf.fit(X_train, y_train)
                            y_pred = rf.predict(X_test)
                            results["Random Forest"] = {
                                "R² Score": r2_score(y_test, y_pred),
                                "MAE": mean_absolute_error(y_test, y_pred),
                                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))
                            }
                        if "lr" in selected_models:
                            lr = LinearRegression()
                            lr.fit(X_train, y_train)
                            y_pred = lr.predict(X_test)
                            results["Linear Regression"] = {
                                "R² Score": r2_score(y_test, y_pred),
                                "MAE": mean_absolute_error(y_test, y_pred),
                                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))
                            }
                        if "dt" in selected_models:
                            dt = DecisionTreeRegressor(random_state=42)
                            dt.fit(X_train, y_train)
                            y_pred = dt.predict(X_test)
                            results["Decision Tree"] = {
                                "R² Score": r2_score(y_test, y_pred),
                                "MAE": mean_absolute_error(y_test, y_pred),
                                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))
                            }
                        if "knn" in selected_models:
                            knn = KNeighborsRegressor()
                            knn.fit(X_train, y_train)
                            y_pred = knn.predict(X_test)
                            results["K-Neighbors"] = {
                                "R² Score": r2_score(y_test, y_pred),
                                "MAE": mean_absolute_error(y_test, y_pred),
                                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))
                            }

                        results_df = pd.DataFrame(results).T.sort_values("R² Score", ascending=False).round(4)
                        st.subheader("📊 Model Performance")
                        st.dataframe(results_df)

                        if not results_df.empty:
                            best_model = results_df.index[0]
                            best_r2 = results_df.loc[best_model, "R² Score"]
                            st.success(f"🏆 Best Model: {best_model} (R² = {best_r2:.4f})")

                    else:
                        y = current_data[target]
                        if y.dtype == "object":
                            le = LabelEncoder()
                            y = le.fit_transform(y)

                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                        scaler = StandardScaler()
                        X_train = scaler.fit_transform(X_train)
                        X_test = scaler.transform(X_test)

                        results = {}
                        if "rf" in selected_models:
                            rf = RandomForestClassifier(n_estimators=100, random_state=42)
                            rf.fit(X_train, y_train)
                            y_pred = rf.predict(X_test)
                            results["Random Forest"] = {
                                "Accuracy": accuracy_score(y_test, y_pred),
                                "F1 Score": f1_score(y_test, y_pred, average="weighted")
                            }
                        if "lr" in selected_models:
                            lr = LogisticRegression(max_iter=1000, random_state=42)
                            lr.fit(X_train, y_train)
                            y_pred = lr.predict(X_test)
                            results["Logistic Regression"] = {
                                "Accuracy": accuracy_score(y_test, y_pred),
                                "F1 Score": f1_score(y_test, y_pred, average="weighted")
                            }

                        results_df = pd.DataFrame(results).T.sort_values("Accuracy", ascending=False).round(4)
                        st.dataframe(results_df)

                        if not results_df.empty:
                            best_model = results_df.index[0]
                            st.success(f"🏆 Best Model: {best_model}")

                    st.session_state.models_trained = True
                    st.session_state.last_results = results_df

        with tab4:
            st.header("Make Predictions")
            if not st.session_state.get("models_trained", False):
                st.warning("⚠️ Please train models first in the Model Training tab!")
            else:
                st.info("Model training complete! You can now make predictions.")
                st.dataframe(st.session_state.get("last_results", pd.DataFrame()))

    st.sidebar.caption("👨 Sabari Manoj - Vaniyambadi, TN")

if __name__ == "__main__":
    main()