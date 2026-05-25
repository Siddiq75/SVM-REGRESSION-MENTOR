import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVR

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

st.set_page_config(
    page_title="SVM Regression",
    layout="wide"
)

st.title(
    "📈 Automatic SVM Regression (RBF Kernel)"
)

dataset_option=st.sidebar.radio(

    "Dataset Source",

    [

        "Upload Dataset",

        "Use Existing Dataset"

    ]

)

df=None

if dataset_option=="Upload Dataset":

    uploaded_file=st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file:

        df=pd.read_csv(
            uploaded_file
        )

else:

    folder="data"

    files=[]

    if os.path.exists(folder):

        files=[

            f for f in os.listdir(folder)

            if f.endswith(".csv")

        ]

    if len(files)>0:

        selected=st.selectbox(
            "Choose Dataset",
            files
        )

        df=pd.read_csv(
            os.path.join(
                folder,
                selected
            )
        )

if df is not None:

    st.dataframe(
        df.head()
    )

    target=st.selectbox(
        "Select Target Column",
        df.columns
    )

    if st.button(
        "Train Model"
    ):

        data=df.copy()

        data=data.drop_duplicates()

        for col in data.columns:

            if data[col].dtype=="object":

                encoder=LabelEncoder()

                data[col]=encoder.fit_transform(
                    data[col].astype(str)
                )

            else:

                data[col]=data[col].fillna(
                    data[col].median()
                )


        X=data.drop(
            target,
            axis=1
        )

        y=data[target]

        scaler=StandardScaler()

        X=scaler.fit_transform(X)

        X_train,X_test,y_train,y_test=(

            train_test_split(

                X,
                y,
                test_size=0.2,
                random_state=42
            )
        )

        model=SVR(
            kernel='rbf'
        )

        model.fit(
            X_train,
            y_train
        )

        pred=model.predict(
            X_test
        )

        rmse=np.sqrt(

            mean_squared_error(
                y_test,
                pred
            )
        )

        mae=mean_absolute_error(
            y_test,
            pred
        )

        r2=r2_score(
            y_test,
            pred
        )

        accuracy=max(
            0,
            r2*100
        )

        a,b,c,d=st.columns(4)

        a.metric(
            "RMSE",
            round(rmse,3)
        )

        b.metric(
            "MAE",
            round(mae,3)
        )

        c.metric(
            "R²",
            round(r2,3)
        )

        d.metric(
            "Accuracy",
            f"{accuracy:.2f}%"
        )

        fig,ax=plt.subplots()

        ax.scatter(
            y_test,
            pred
        )

        ax.plot(
            [y_test.min(),y_test.max()],
            [y_test.min(),y_test.max()],
            'r--'
        )

        st.pyplot(fig)