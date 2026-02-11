import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn import metrics
from vega_datasets import data as vega_data

st.set_page_config(page_title="Data Visualization App", layout="wide")

st.title("Interactive Data Analysis")

# Sidebar for navigation
analysis_type = st.sidebar.selectbox(
    "Choose Analysis",
    ["Cars Dataset (Regression)", "Reviews Dataset (Categorical)"]
)

if analysis_type == "Cars Dataset (Regression)":
    st.header("Cars Dataset Analysis")

    # Load data
    @st.cache_data
    def load_cars_data():
        return vega_data.cars()

    cr = load_cars_data()

    if st.checkbox("Show Raw Data"):
        st.write(cr)

    st.subheader("Descriptive Statistics")
    st.write(cr.describe())

    # Data Preprocessing (matching notebook)
    # The notebook fills NA with mean for the target variable 'Miles_per_Gallon'
    # Actually the notebook fills NA for y (Miles_per_Gallon) with y.mean().
    # And X is Weight_in_lbs.

    st.subheader("Linear Regression Model")

    # Select variables for regression (making it interactive)
    target_col = 'Miles_per_Gallon'
    feature_col = 'Weight_in_lbs'

    # Allow user to choose different columns if they want, but default to notebook's choice
    numeric_cols = cr.select_dtypes(include=np.number).columns.tolist()

    col1, col2 = st.columns(2)
    with col1:
        feature_col = st.selectbox("Select Feature (X)", numeric_cols, index=numeric_cols.index('Weight_in_lbs') if 'Weight_in_lbs' in numeric_cols else 0)
    with col2:
        target_col = st.selectbox("Select Target (y)", numeric_cols, index=numeric_cols.index('Miles_per_Gallon') if 'Miles_per_Gallon' in numeric_cols else 0)

    # Prepare data
    # Drop rows where feature or target is NaN?
    # Notebook approach: y = y.fillna(y.mean())
    # Note: Notebook converts to numpy array, reshapes.

    df_reg = cr[[feature_col, target_col]].copy()

    # Handle missing values as per notebook logic (filling target with mean)
    # But usually better to drop. I'll follow notebook logic for consistency if possible,
    # but filling target with mean is questionable.
    # Let's fill NA for visualization purposes or just dropna for cleaner regression.
    # The notebook explicitly does: y = y.fillna(y.mean())

    if df_reg[target_col].isnull().any():
        st.info(f"Filling missing values in {target_col} with mean (as per notebook logic).")
        df_reg[target_col] = df_reg[target_col].fillna(df_reg[target_col].mean())

    # Also handle X missing values? Notebook checks 'Weight_in_lbs' has no NaNs.
    if df_reg[feature_col].isnull().any():
        st.warning(f"Feature {feature_col} has missing values. Dropping rows with missing features.")
        df_reg = df_reg.dropna(subset=[feature_col])

    X = df_reg[feature_col].values.reshape(-1, 1)
    y = df_reg[target_col].values.reshape(-1, 1)

    # Train Test Split
    test_size = st.slider("Test Size Ratio", 0.1, 0.5, 0.25)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # Model
    linear_reg = linear_model.LinearRegression()
    linear_reg.fit(X_train, y_train)
    y_test_pred = linear_reg.predict(X_test)

    # Metrics
    st.write("### Model Performance")
    mae = metrics.mean_absolute_error(y_test, y_test_pred)
    mse = metrics.mean_squared_error(y_test, y_test_pred)
    rmse = np.sqrt(mse)
    r2 = metrics.explained_variance_score(y_test, y_test_pred)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("MSE", f"{mse:.2f}")
    col3.metric("RMSE", f"{rmse:.2f}")
    col4.metric("R2 Score", f"{r2:.2f}")

    # Plotting
    st.subheader("Regression Plot")
    fig, ax = plt.subplots()

    # Scatter plot of test data
    ax.scatter(X_test, y_test, color='green', label='Actual Test Data')

    # Regression line
    ax.plot(X_test, y_test_pred, color='red', linewidth=2, label='Prediction')

    ax.set_xlabel(feature_col)
    ax.set_ylabel(target_col)
    ax.set_title(f"{target_col} vs {feature_col}")
    ax.legend()

    st.pyplot(fig)

    # Prediction Widget
    st.subheader("Make a Prediction")
    input_val = st.number_input(f"Enter {feature_col}", value=float(df_reg[feature_col].mean()))
    prediction = linear_reg.predict([[input_val]])
    st.success(f"Predicted {target_col}: {prediction[0][0]:.2f}")

elif analysis_type == "Reviews Dataset (Categorical)":
    st.header("Reviews Dataset Analysis")

    try:
        df = pd.read_csv('20191002-reviews.csv')

        if st.checkbox("Show Raw Data"):
            st.write(df.head(20))

        st.subheader("Dataset Info")
        st.write(f"Total Reviews: {len(df)}")
        st.write(f"Total Categories: {df['category'].nunique()}")

        st.subheader("Category Distribution")
        category_counts = df['category'].value_counts()

        # Display as table
        st.dataframe(category_counts)

        # Plot
        fig, ax = plt.subplots()
        category_counts.plot(kind='bar', ax=ax)
        ax.set_title("Total Penjualan Barang (Reviews per Category)")
        ax.set_ylabel("Count")
        ax.set_xlabel("Category")
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)

        # Filter by Category
        st.subheader("Filter by Category")
        selected_category = st.selectbox("Select Category", df['category'].unique())
        filtered_df = df[df['category'] == selected_category]

        st.write(f"Reviews in {selected_category}: {len(filtered_df)}")
        st.write(filtered_df.head())

        # Rating Distribution for selected category
        st.subheader(f"Rating Distribution for {selected_category}")
        fig2, ax2 = plt.subplots()
        sns.countplot(x='rating', data=filtered_df, ax=ax2)
        st.pyplot(fig2)

    except FileNotFoundError:
        st.error("20191002-reviews.csv not found. Please ensure data is extracted.")
