import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from datetime import datetime

# --- SETTINGS ---
st.set_page_config(page_title=" AI Data cleaningkit ", layout="wide")
st.title("🛡️ AI Data cleaningkit")

# --- 1. DATA INGESTION ---
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel", type=['csv', 'xlsx'])

if uploaded_file:
    # Load data
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    # --- 2. DATA CLEANING ENGINE ---
    with st.sidebar.expander("🛠️ Data Cleaning Tools"):
        if st.button("Auto-Clean & Standardize"):
            # Clean numeric columns
            for col in ['Unit Price', 'Quantity', 'Discount %']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Standardize Text
            text_cols = df.select_dtypes(include=['object']).columns
            df[text_cols] = df[text_cols].apply(lambda x: x.str.strip().str.title())
            
            # Handle Dates
            if 'Order Date' in df.columns:
                df['Order Date'] = pd.to_datetime(df['Order Date'])
            
            df = df.dropna(axis=1, how='all')
            st.success("Data Cleaned!")

    # --- 3. MAIN TABS ---
    tab_data, tab_viz, tab_ml = st.tabs(["📋 Data Preview", "📊 Visual Analytics", "🧠 Machine Learning"])

    with tab_data:
        st.write("### Dataset Preview")
        st.dataframe(df.head(10))
        st.write(f"**Shape:** {df.shape[0]} rows, {df.shape[1]} columns")

    with tab_viz:
        viz_type = st.selectbox("Select Chart Category", [
            "Comparison", "Trends Over Time", "Distribution", 
            "Relationship/Correlation", "Part-to-Whole", "Geospatial"
        ])

        # Pre-calculate some helpful columns for charts
        if 'Unit Price' in df.columns and 'Quantity' in df.columns:
            df['Total_Sales'] = df['Unit Price'] * df['Quantity']

        # --- COMPARISON ---
        if viz_type == "Comparison":
            c1, c2 = st.columns(2)
            with c1:
                st.write("#### Bar & Column Chart")
                fig1 = px.bar(df, x='Region', y='Quantity', color='Product', barmode='group', title="Quantity by Region")
                st.plotly_chart(fig1)
            
            with c2:
                st.write("#### Radar Chart")
                # Aggregating metrics per product
                radar_df = df.groupby('Product')[['Quantity', 'Discount %']].mean().reset_index()
                fig2 = px.line_polar(radar_df, r='Quantity', theta='Product', line_close=True, title="Product Metrics")
                st.plotly_chart(fig2)

            st.write("#### Bullet Graph (Performance vs Target)")
            fig3 = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = df['Quantity'].sum(),
                delta = {'reference': 500},
                title = {'text': "Total Units Sold vs Target (500)"},
                gauge = {'axis': {'range': [None, 1000]}, 'bar': {'color': "darkblue"}}
            ))
            st.plotly_chart(fig3)

        # --- TRENDS ---
        elif viz_type == "Trends Over Time":
            if 'Order Date' in df.columns:
                trend_df = df.groupby('Order Date')['Quantity'].sum().reset_index()
                
                st.write("#### Line & Area Chart")
                fig4 = px.line(trend_df, x='Order Date', y='Quantity', title="Sales Trend Line")
                st.plotly_chart(fig4)
                
                fig5 = px.area(trend_df, x='Order Date', y='Quantity', title="Sales Volume Area")
                st.plotly_chart(fig5)
            else:
                st.error("Please ensure your data has an 'Order Date' column.")

        # --- DISTRIBUTION ---
        elif viz_type == "Distribution":
            st.write("#### Histogram & Box Plot")
            c1, c2 = st.columns(2)
            with c1:
                fig6 = px.histogram(df, x='Unit Price', nbins=20, title="Price Distribution")
                st.plotly_chart(fig6)
            with c2:
                fig7 = px.box(df, x='Region', y='Unit Price', color='Region', title="Price Variance by Region")
                st.plotly_chart(fig7)
            
            st.write("#### Violin Plot")
            fig8 = px.violin(df, y='Quantity', x='Product', box=True, points="all", title="Quantity Density per Product")
            st.plotly_chart(fig8)

        # --- RELATIONSHIP ---
        elif viz_type == "Relationship/Correlation":
            st.write("#### Bubble Chart (Relationship)")
            fig9 = px.scatter(df, x='Unit Price', y='Quantity', size='Discount %', color='Product', 
                             hover_name='Customer Name', title="Price vs Quantity (Bubble Size = Discount)")
            st.plotly_chart(fig9)
            
            st.write("#### Heatmap (Correlation)")
            corr = df.select_dtypes(include=[np.number]).corr()
            fig10 = px.imshow(corr, text_auto=True, title="Feature Correlation Heatmap")
            st.plotly_chart(fig10)

        # --- PART-TO-WHOLE ---
        elif viz_type == "Part-to-Whole":
            c1, c2 = st.columns(2)
            with c1:
                st.write("#### Donut Chart")
                fig11 = px.pie(df, names='Region', values='Quantity', hole=0.5, title="Sales Share by Region")
                st.plotly_chart(fig11)
            with c2:
                st.write("#### Treemap")
                fig12 = px.treemap(df, path=['Region', 'Product'], values='Quantity', title="Hierarchy of Sales")
                st.plotly_chart(fig12)
            
            st.write("#### Sunburst Diagram")
            fig13 = px.sunburst(df, path=['Region', 'Salesperson Name', 'Product'], values='Quantity', title="Drilldown: Region > Staff > Product")
            st.plotly_chart(fig13)

        # --- GEOSPATIAL ---
        elif viz_type == "Geospatial":
            st.info("Note: Real maps require Latitude/Longitude. Using 'Region' Heatmap as a substitute.")
            geo_df = df.groupby('Region')['Quantity'].sum().reset_index()
            fig14 = px.bar(geo_df, x='Region', y='Quantity', color='Quantity', title="Regional Performance Density")
            st.plotly_chart(fig14)

    # --- 4. MACHINE LEARNING ENGINE ---
    with tab_ml:
        st.subheader("🤖 Predictive Modeling")
        target_col = st.selectbox("Select Target Variable (What to predict?)", df.select_dtypes(include=[np.number]).columns)
        
        if st.button("🚀 Train Model & Show Accuracy"):
            # Prepare data
            ml_df = df.copy().dropna(subset=[target_col])
            
            # Auto-Encode text
            le = LabelEncoder()
            for col in ml_df.select_dtypes(include=['object']).columns:
                ml_df[col] = le.fit_transform(ml_df[col].astype(str))
            
            # Numeric columns check
            num_df = ml_df.select_dtypes(include=[np.number])
            
            X = num_df.drop(columns=[target_col])
            y = num_df[target_col]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            model = RandomForestRegressor()
            model.fit(X_train, y_train)
            
            preds = model.predict(X_test)
            score = r2_score(y_test, preds) if 'r2_score' in globals() else model.score(X_test, y_test)
            
            st.metric("Model Accuracy", f"{score:.2%}")
            
            # ML Comparison Chart (Actual vs Predicted)
            comp_fig = px.scatter(x=y_test, y=preds, labels={'x': 'Actual', 'y': 'Predicted'}, title="Accuracy: Actual vs Predicted")
            comp_fig.add_shape(type="line", x0=y_test.min(), y0=y_test.min(), x1=y_test.max(), y1=y_test.max(), line=dict(color="Red", dash="dot"))
            st.plotly_chart(comp_fig)

else:
    st.info("Waiting for file upload... Please upload the 'orders.csv' file.")