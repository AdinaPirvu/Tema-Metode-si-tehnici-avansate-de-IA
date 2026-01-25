import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit.components.v1 as components  

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.base import BaseEstimator, TransformerMixin


from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    roc_auc_score, roc_curve,
    mean_absolute_error, mean_squared_error, r2_score
)

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


st.set_page_config(page_title="EDA cu Streamlit", layout="wide")


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)

def _is_categorical(s: pd.Series) -> bool:

    return (
        pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or pd.api.types.is_categorical_dtype(s)
        or pd.api.types.is_bool_dtype(s)
    )

def _to_numeric_series(s: pd.Series) -> pd.Series:
    """
    Încearcă să transforme o serie în numeric, robust la:
    - virgule ca separatori de mii (ex: "1,234")
    - spații
    - valori tip "NA"
    """
    if pd.api.types.is_numeric_dtype(s):
        return s

    s2 = s.astype(str).str.strip()


    s2 = s2.replace(
        {
            "": np.nan,
            "NA": np.nan,
            "N/A": np.nan,
            "nan": np.nan,
            "NaN": np.nan,
            "None": np.nan,
        }
    )

    s2 = s2.str.replace(",", "", regex=False)

    return pd.to_numeric(s2, errors="coerce")

def _is_numeric_like(s: pd.Series, threshold: float = 0.8) -> bool:
    """
    Pentru coloane object: dacă o mare parte din valori pot fi convertite la numeric,
    o considerăm numerică (de ex. Age citită ca text).
    threshold = proporția minimă (din non-null) care trebuie să fie numerică.
    """
    if pd.api.types.is_numeric_dtype(s):
        return True

    if not _is_categorical(s):
        return False

    num = _to_numeric_series(s)
    non_null = s.notna().sum()
    if non_null == 0:
        return False

    ok = num.notna().sum()
    return (ok / non_null) >= threshold

@st.cache_data(show_spinner=False)
def load_file(uploaded_file):
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
       
        encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
        seps_to_try = [",", ";", "\t", "|"]

        last_err = None

        for enc in encodings_to_try:
            for sep in seps_to_try:
                try:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding=enc, sep=sep, engine="python")

                   
                    if df.shape[1] == 1 and sep != ",":
                        continue

                    return df
                except Exception as e:
                    last_err = e

        raise ValueError(
            "Nu am putut citi CSV-ul. Probabil are encoding/separator neobișnuit.\n"
            f"Ultima eroare: {last_err}"
        )

    elif name.endswith(".xlsx") or name.endswith(".xls"):
        uploaded_file.seek(0)
        return pd.read_excel(uploaded_file)

    else:
        raise ValueError("Format neacceptat. Încarcă CSV sau Excel.")


def iqr_outliers(series: pd.Series) -> pd.Series:
    """Returnează mască booleană pentru outlieri IQR (True = outlier)."""
    s = series.dropna()
    if s.empty:
        return pd.Series(False, index=series.index)

    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0 or pd.isna(iqr):
        return pd.Series(False, index=series.index)

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return (series < lower) | (series > upper)


st.sidebar.title("EDA cu Streamlit")
page = st.sidebar.radio(
    "Selectează secțiunea:",
    [
        "1) Încărcare & Filtrare",
        "2) Overview & Missing",
        "3) Numeric: Histogramă + Box",
        "4) Categoric: Frecvențe",
        "5) Corelații & Outlieri (IQR)",
        "6) ML: Train & Compare",
    ],
)

if "prev_page" not in st.session_state:
    st.session_state.prev_page = page

if page != st.session_state.prev_page:

    components.html(
        """
        <script>
        const main = window.parent.document.querySelector('section.main');
        if (main) { main.scrollTo(0, 0); }
        window.parent.scrollTo(0, 0);
        </script>
        """,
        height=0,
    )
    st.session_state.prev_page = page

# ----------------------------
# CERINȚA 1: upload + filtrare
# ----------------------------
st.sidebar.markdown("---")
uploaded = st.sidebar.file_uploader(
    "Încarcă fișier CSV/Excel",
    type=["csv", "xlsx", "xls"],
    help="CERINȚA 1: încărcare CSV sau Excel",
)

if uploaded is None:
    st.info("Încarcă un fișier CSV/Excel din sidebar ca să începi.")
    st.stop()

try:
    df = load_file(uploaded)
    st.success(f"Fișierul a fost citit corect: **{uploaded.name}**")
except Exception as e:
    st.error(f"Eroare la citirea fișierului: {e}")
    st.stop()

# Afișare primele 10 rânduri
st.subheader("Primele 10 rânduri")
st.dataframe(df.head(10), use_container_width=True)

# ----------------------------
# Identificare coloane numerice / categorice
# - numeric_cols include și coloane "numeric-like" (object convertibil)
# - cat_cols exclude numeric-like
# ----------------------------
numeric_cols = []
cat_cols = []

for c in df.columns:
    if _is_numeric(df[c]) or _is_numeric_like(df[c], threshold=0.8):
        numeric_cols.append(c)
    elif _is_categorical(df[c]):
        cat_cols.append(c)


st.subheader("Filtrare date (slidere numerice + multiselect categorice)")

df_filtered = df.copy()
rows_before = len(df_filtered)

# ----------------------------
# Slidere pentru numerice
# - min/max din datele convertite numeric
# ----------------------------
if numeric_cols:
    st.markdown("### Filtrare coloane numerice")
    with st.expander("Deschide pentru slidere numerice", expanded=True):
        for col in numeric_cols:
            col_series = _to_numeric_series(df_filtered[col])

            valid = col_series.dropna()
            if valid.empty:
                st.caption(f"{col}: nu are valori numerice valide, slider omis.")
                continue

            col_min = float(valid.min())
            col_max = float(valid.max())

            if col_min == col_max:
                st.caption(f"{col}: valoare constantă ({col_min}), slider omis.")
                continue

            rng = col_max - col_min
            step = rng / 200 if rng > 0 else 1.0
            if pd.api.types.is_integer_dtype(col_series.dropna()):
                step = max(1.0, np.floor(step))

            lo, hi = st.slider(
                f"{col} (min-max)",
                min_value=col_min,
                max_value=col_max,
                value=(col_min, col_max),
                step=float(step),
            )

            mask = col_series.isna() | col_series.between(lo, hi, inclusive="both")
            df_filtered = df_filtered[mask]


if cat_cols:
    st.markdown("### Filtrare coloane categorice")
    with st.expander("Deschide pentru filtre categorice", expanded=True):
        cat_col = st.selectbox("Alege coloana categorică:", cat_cols)
        values = sorted(df[cat_col].dropna().astype(str).unique().tolist())

        selected_values = st.multiselect(
            f"Alege valori pentru {cat_col}:",
            options=values,
            default=[],
        )

        if selected_values:
            df_filtered = df_filtered[df_filtered[cat_col].astype(str).isin(selected_values)]

rows_after = len(df_filtered)

c1, c2 = st.columns(2)
c1.metric("Rânduri înainte filtrare", rows_before)
c2.metric("Rânduri după filtrare", rows_after)

st.subheader("Dataframe filtrat")
st.dataframe(df_filtered, use_container_width=True)

work_df = df_filtered

# ----------------------------
# CERINȚA 2: overview + missing + stats
# ----------------------------
if page == "2) Overview & Missing":
    st.header("2) Overview & Missing")

    st.metric("Dimensiune (rânduri × coloane)", f"{work_df.shape[0]} × {work_df.shape[1]}")

    st.subheader("Tipuri de date pe coloane")
    dtypes_df = pd.DataFrame({"Coloană": work_df.columns, "Tip": work_df.dtypes.astype(str).values})
    st.dataframe(dtypes_df, use_container_width=True)

    st.subheader("Valori lipsă")
    missing_count = work_df.isna().sum()
    missing_pct = (missing_count / len(work_df) * 100) if len(work_df) > 0 else missing_count * 0

    miss_df = pd.DataFrame(
        {"Coloană": missing_count.index, "Lipsă": missing_count.values, "Procent (%)": missing_pct.values}
    ).sort_values("Lipsă", ascending=False)

    cols_with_missing = miss_df[miss_df["Lipsă"] > 0]
    if cols_with_missing.empty:
        st.success("Nu există valori lipsă în datele filtrate.")
    else:
        st.dataframe(cols_with_missing, use_container_width=True)

        fig = px.bar(
            cols_with_missing,
            x="Coloană",
            y="Procent (%)",
            title="Procent valori lipsă pe coloană",
            text="Lipsă",
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Statistici descriptive (numerice)")
    num_df = pd.DataFrame({c: _to_numeric_series(work_df[c]) for c in numeric_cols if c in work_df.columns})

    if num_df.shape[1] == 0:
        st.warning("Nu există coloane numerice în datele filtrate.")
    else:
        desc = num_df.describe().T
        desc["median"] = num_df.median(numeric_only=True)
        cols_order = ["count", "mean", "median", "std", "min", "25%", "50%", "75%", "max"]
        desc = desc[[c for c in cols_order if c in desc.columns]]
        st.dataframe(desc, use_container_width=True)

# ----------------------------
# CERINȚA 3: numeric hist + bins + box + stats
# ----------------------------
if page == "3) Numeric: Histogramă + Box":
    st.header("3) Numeric: Histogramă + Box Plot")

    if not numeric_cols:
        st.warning("Nu există coloane numerice în datele filtrate.")
    else:
        col = st.selectbox("Selectează coloana numerică:", numeric_cols)
        bins = st.slider("Număr de bins", min_value=10, max_value=100, value=30)

        s = _to_numeric_series(work_df[col])
        tmp = work_df.copy()
        tmp[col] = s

        fig_h = px.histogram(tmp, x=col, nbins=bins, title=f"Histogramă: {col} (bins={bins})")
        st.plotly_chart(fig_h, use_container_width=True)

        fig_b = px.box(tmp, y=col, points="outliers", title=f"Box plot: {col}")
        st.plotly_chart(fig_b, use_container_width=True)

        s2 = s.dropna()
        c1, c2, c3 = st.columns(3)
        c1.metric("Medie", f"{s2.mean():.4f}" if len(s2) else "N/A")
        c2.metric("Mediană", f"{s2.median():.4f}" if len(s2) else "N/A")
        c3.metric("Deviație standard", f"{s2.std():.4f}" if len(s2) else "N/A")

# ----------------------------
# CERINȚA 4: categoric frecvențe + tabel
# ----------------------------
if page == "4) Categoric: Frecvențe":
    st.header("4) Categoric: Frecvențe")

    if not cat_cols:
        st.warning("Nu există coloane categorice în datele filtrate.")
    else:
        col = st.selectbox("Selectează coloana categorică:", cat_cols)
        s = work_df[col].astype(str).fillna("NaN")

        freq_abs = s.value_counts(dropna=False)
        freq_pct = (freq_abs / len(s) * 100).round(2) if len(s) else freq_abs * 0
        freq_df = pd.DataFrame(
            {"Categorie": freq_abs.index, "Frecvență": freq_abs.values, "Procent (%)": freq_pct.values}
        )

        fig = px.bar(freq_df, x="Categorie", y="Frecvență", title=f"Frecvențe: {col}", text="Frecvență")
        fig.update_traces(textposition="outside")
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Tabel frecvențe (absolute + procente)")
        st.dataframe(freq_df, use_container_width=True)

# ----------------------------
# CERINȚA 5: corelații + scatter + pearson + IQR outlieri + vizualizare
# ----------------------------
if page == "5) Corelații & Outlieri (IQR)":
    st.header("5) Corelații & Outlieri (IQR)")

    if len(numeric_cols) < 2:
        st.warning("Ai nevoie de cel puțin 2 coloane numerice pentru corelație/scatter.")
    else:
        num_df = pd.DataFrame({c: _to_numeric_series(work_df[c]) for c in numeric_cols if c in work_df.columns})

        if num_df.shape[1] < 2:
            st.warning("Nu sunt suficiente coloane numerice valide după conversie.")
        else:
            corr = num_df.corr(numeric_only=True)

            fig_hm = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                title="Heatmap corelație (Pearson) - coloane numerice",
            )
            st.plotly_chart(fig_hm, use_container_width=True)

            c1, c2 = st.columns(2)
            x = c1.selectbox("Variabila X:", list(num_df.columns), index=0)
            y = c2.selectbox("Variabila Y:", list(num_df.columns), index=1)

            pearson = (
                num_df[[x, y]].dropna().corr(method="pearson").iloc[0, 1]
                if num_df[[x, y]].dropna().shape[0] > 1
                else np.nan
            )
            st.metric("Coeficient Pearson (X,Y)", f"{pearson:.4f}" if pd.notna(pearson) else "N/A")

            st.subheader("Detecție outlieri (IQR) pe coloane numerice")
            out_rows = []
            for col in num_df.columns:
                mask = iqr_outliers(num_df[col])
                n_out = int(mask.sum())
                pct_out = (n_out / len(num_df) * 100) if len(num_df) else 0.0
                out_rows.append({"Coloană": col, "Outlieri": n_out, "Procent (%)": round(pct_out, 2)})

            out_df = pd.DataFrame(out_rows).sort_values("Outlieri", ascending=False)
            st.dataframe(out_df, use_container_width=True)

            st.subheader("Vizualizare outlieri pe scatter")
            scatter_df = num_df[[x, y]].copy()
            scatter_df["Outlier_IQR"] = iqr_outliers(num_df[x]) | iqr_outliers(num_df[y])

            fig_sc = px.scatter(
                scatter_df,
                x=x,
                y=y,
                color="Outlier_IQR",
                title=f"Scatter: {x} vs {y} (Outlieri marcați prin IQR)",
                hover_data=[x, y],
            )
            st.plotly_chart(fig_sc, use_container_width=True)


# ----------------------------
# 6) ML: Train & Compare (Partea 1–5)
# ----------------------------
if page == "6) ML: Train & Compare":
    st.header("6) ML: Train & Compare")

    if work_df is None or work_df.empty:
        st.warning("Nu există date (work_df e gol). Încarcă fișier și/sau ajustează filtrele.")
        st.stop()

    # ============================================================
    # Helper: Outlier clipper (IQR) - în PIPELINE (fit pe train)
    # ============================================================
    class IQRClipper(BaseEstimator, TransformerMixin):
        def __init__(self, cols=None, factor=1.5):
            self.cols = cols
            self.factor = factor
            self.bounds_ = {}

        def fit(self, X, y=None):
            # X poate fi DataFrame
            if self.cols is None:
                self.cols = list(X.columns)
            self.bounds_ = {}
            for c in self.cols:
                s = pd.to_numeric(pd.Series(X[c]), errors="coerce")
                s = s.dropna()
                if s.empty:
                    continue
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                if pd.isna(iqr) or iqr == 0:
                    continue
                lo = q1 - self.factor * iqr
                hi = q3 + self.factor * iqr
                self.bounds_[c] = (float(lo), float(hi))
            return self

        def transform(self, X):
            X_out = X.copy()
            for c, (lo, hi) in self.bounds_.items():
                s = pd.to_numeric(pd.Series(X_out[c]), errors="coerce")
                X_out[c] = s.clip(lo, hi)
            return X_out

    # ----------------------------
    # Partea 1 — Problem Setup
    # ----------------------------
    st.subheader("Problem Setup")

    all_cols = list(work_df.columns)
    target_col = st.selectbox("Alege coloana țintă (target):", options=all_cols)

    default_features = [c for c in all_cols if c != target_col]

    feature_mode = st.radio(
        "Selectarea feature-urilor:",
        options=["Select all (minus target)", "Select manual", "Exclude columns"],
        horizontal=True,
    )

    if feature_mode == "Select all (minus target)":
        feature_cols = default_features
    elif feature_mode == "Select manual":
        feature_cols = st.multiselect("Alege feature-uri:", options=default_features, default=default_features)
    else:
        exclude_cols = st.multiselect("Alege coloane de exclus:", options=default_features, default=[])
        feature_cols = [c for c in default_features if c not in exclude_cols]

    if not feature_cols:
        st.error("Trebuie să alegi cel puțin un feature.")
        st.stop()

    X = work_df[feature_cols].copy()
    y = work_df[target_col].copy()

    # Detectare automată tip problemă + override manual
    y_numeric = pd.api.types.is_numeric_dtype(y)
    nunique = y.nunique(dropna=True)
    auto_task = "Regression" if (y_numeric and nunique > 15) else "Classification"
    task = st.selectbox(
        "Tip problemă:",
        ["Classification", "Regression"],
        index=0 if auto_task == "Classification" else 1
    )

    # Curățare target
    if task == "Regression":
        y = _to_numeric_series(y)
        keep = y.notna()
        X, y = X.loc[keep].copy(), y.loc[keep].copy()
    else:
        # clasificare: facem string pentru clase
        keep = y.notna()
        X, y = X.loc[keep].copy(), y.loc[keep].astype(str).copy()

    # eliminăm rândurile cu NaN în X sau y
    valid_rows = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()


    # ----------------------------
    # Partea 2 — Preprocessing Pipeline
    # ----------------------------
    st.subheader("Preprocessing Pipeline")

    # Separare numeric / categoric pe feature-uri (numeric-like inclus)
    num_cols_ml = [c for c in X.columns if _is_numeric(X[c]) or _is_numeric_like(X[c], threshold=0.8)]
    cat_cols_ml = [c for c in X.columns if c not in num_cols_ml]

    # Cerință: imputare + scalare configurable
    imput_num = st.selectbox("Imputare numerică:", ["mean", "median", "most_frequent"], index=1)
    imput_cat = st.selectbox("Imputare categorică:", ["most_frequent", "constant"], index=0)
    scaler_opt = st.selectbox("Scalare numerică:", ["None", "StandardScaler", "MinMaxScaler"], index=1)

    # Opțional: outlieri / feature selection
    use_outlier_clip = st.checkbox("Opțional: eliminare outlieri (IQR clip pe numerice, în pipeline)", value=False)
    use_select_kbest = st.checkbox("Opțional: selecție features (SelectKBest)", value=False)

    if use_select_kbest:
        # după OneHot pot fi foarte multe feature-uri, dar SelectKBest merge pe matricea rezultată
        k = st.slider("K (features păstrate după preprocess):", 1, max(1, X.shape[1]), value=min(10, max(1, X.shape[1])))
    else:
        k = None

    # Numeric pipeline
    num_steps = [("imputer", SimpleImputer(strategy=imput_num))]
    if scaler_opt == "StandardScaler":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler_opt == "MinMaxScaler":
        num_steps.append(("scaler", MinMaxScaler()))
    numeric_pipe = Pipeline(steps=num_steps)

    # Categorical pipeline
    if imput_cat == "constant":
        cat_imputer = SimpleImputer(strategy="constant", fill_value="missing")
    else:
        cat_imputer = SimpleImputer(strategy="most_frequent")

    cat_pipe = Pipeline(steps=[
        ("imputer", cat_imputer),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols_ml),
            ("cat", cat_pipe, cat_cols_ml),
        ],
        remainder="drop"
    )

    # SelectKBest setup
    selector = None
    if use_select_kbest:
        score_func = f_classif if task == "Classification" else f_regression
        selector = SelectKBest(score_func=score_func, k=int(k))

    # ----------------------------
    # Partea 3 — Split
    # ----------------------------
    st.subheader("Train/Test Split")

    split_mode = st.radio(
        "Tip split:",
        ["Train/Test", "Train/Validation/Test"],
        horizontal=True
    )

    test_size = st.slider("Test size (%):", 10, 40, value=20, step=5) / 100.0
    val_size = 0.0
    if split_mode == "Train/Validation/Test":
        val_size = st.slider("Validation size (% din ce rămâne după test):", 10, 40, value=20, step=5) / 100.0

    random_state = st.number_input("random_state:", min_value=0, max_value=10_000, value=42, step=1)

    # Stratify doar la clasificare
    strat = y if (task == "Classification" and pd.Series(y).nunique() > 1) else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=int(random_state),
        stratify=strat
    )

    if split_mode == "Train/Validation/Test":
        # split suplimentar din train -> train/val
        strat2 = y_train if (task == "Classification" and pd.Series(y_train).nunique() > 1) else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=val_size,
            random_state=int(random_state),
            stratify=strat2
        )
        st.caption(f"Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    else:
        X_val, y_val = None, None
        st.caption(f"Split: train={len(X_train)}, test={len(X_test)}")

    # ----------------------------
    # Partea 4 — Modele + hiperparametri
    # ----------------------------
    st.subheader("Models")

    if task == "Classification":
        available = ["Logistic Regression", "Random Forest", "SVM (SVC)", "KNN", "Gradient Boosting"]
        default_models = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    else:
        available = ["Linear Regression", "Ridge", "Lasso", "Random Forest", "SVR", "Gradient Boosting"]
        # default DIVERS: liniar + ensemble + boosting
        default_models = ["Linear Regression", "Random Forest", "Gradient Boosting"]

    chosen = st.multiselect("Selectează 2–3 modele (sau mai multe):", available, default=default_models)

    if len(chosen) < 2:
        st.warning("Selectează minim 2 modele.")
        st.stop()

    # Hiperparametri minim 2–4 per model
    model_cfg = {}
    for m in chosen:
        with st.expander(f"Parametri: {m}", expanded=False):
            if task == "Classification":
                if m == "Logistic Regression":
                    C = st.number_input("C", 0.0001, 1000.0, 1.0, 0.1, key=f"{m}_C")
                    max_iter = st.number_input("max_iter", 100, 5000, 1000, 100, key=f"{m}_mi")
                    model_cfg[m] = {"C": float(C), "max_iter": int(max_iter)}
                elif m == "Random Forest":
                    n_estimators = st.number_input("n_estimators", 50, 1000, 300, 50, key=f"{m}_ne")
                    max_depth = st.number_input("max_depth (0=None)", 0, 50, 0, 1, key=f"{m}_md")
                    min_samples_split = st.number_input("min_samples_split", 2, 20, 2, 1, key=f"{m}_mss")
                    model_cfg[m] = {
                        "n_estimators": int(n_estimators),
                        "max_depth": None if max_depth == 0 else int(max_depth),
                        "min_samples_split": int(min_samples_split),
                    }
                elif m == "SVM (SVC)":
                    C = st.number_input("C", 0.0001, 1000.0, 1.0, 0.1, key=f"{m}_C")
                    kernel = st.selectbox("kernel", ["rbf", "linear", "poly"], key=f"{m}_k")
                    gamma = st.selectbox("gamma", ["scale", "auto"], key=f"{m}_g")
                    model_cfg[m] = {"C": float(C), "kernel": kernel, "gamma": gamma}
                elif m == "KNN":
                    n_neighbors = st.number_input("n_neighbors", 1, 100, 5, 1, key=f"{m}_nn")
                    weights = st.selectbox("weights", ["uniform", "distance"], key=f"{m}_w")
                    p = st.selectbox("p (1=Manhattan, 2=Euclidean)", [1, 2], index=1, key=f"{m}_p")
                    model_cfg[m] = {"n_neighbors": int(n_neighbors), "weights": weights, "p": int(p)}
                elif m == "Gradient Boosting":
                    n_estimators = st.number_input("n_estimators", 50, 1000, 300, 50, key=f"{m}_ne")
                    learning_rate = st.number_input("learning_rate", 0.001, 1.0, 0.1, 0.01, key=f"{m}_lr")
                    max_depth = st.number_input("max_depth", 1, 10, 3, 1, key=f"{m}_md2")
                    model_cfg[m] = {"n_estimators": int(n_estimators), "learning_rate": float(learning_rate), "max_depth": int(max_depth)}
            else:
                if m == "Linear Regression":
                    model_cfg[m] = {}
                elif m == "Ridge":
                    alpha = st.number_input("alpha", 0.0001, 1000.0, 1.0, 0.1, key=f"{m}_a")
                    model_cfg[m] = {"alpha": float(alpha)}
                elif m == "Lasso":
                    alpha = st.number_input("alpha", 0.0001, 10.0, 0.01, 0.01, key=f"{m}_a")
                    model_cfg[m] = {"alpha": float(alpha)}
                elif m == "Random Forest":
                    n_estimators = st.number_input("n_estimators", 50, 1000, 400, 50, key=f"{m}_ne")
                    max_depth = st.number_input("max_depth (0=None)", 0, 50, 0, 1, key=f"{m}_md")
                    min_samples_split = st.number_input("min_samples_split", 2, 20, 2, 1, key=f"{m}_mss")
                    model_cfg[m] = {
                        "n_estimators": int(n_estimators),
                        "max_depth": None if max_depth == 0 else int(max_depth),
                        "min_samples_split": int(min_samples_split),
                    }
                elif m == "SVR":
                    C = st.number_input("C", 0.0001, 1000.0, 1.0, 0.1, key=f"{m}_C")
                    kernel = st.selectbox("kernel", ["rbf", "linear", "poly"], key=f"{m}_k")
                    epsilon = st.number_input("epsilon", 0.0, 10.0, 0.1, 0.1, key=f"{m}_e")
                    model_cfg[m] = {"C": float(C), "kernel": kernel, "epsilon": float(epsilon)}
                elif m == "Gradient Boosting":
                    n_estimators = st.number_input("n_estimators", 50, 1000, 400, 50, key=f"{m}_ne")
                    learning_rate = st.number_input("learning_rate", 0.001, 1.0, 0.1, 0.01, key=f"{m}_lr")
                    max_depth = st.number_input("max_depth", 1, 10, 3, 1, key=f"{m}_md2")
                    model_cfg[m] = {"n_estimators": int(n_estimators), "learning_rate": float(learning_rate), "max_depth": int(max_depth)}

    # Metrică best model + averaging pentru clasificare
    if task == "Classification":
        avg_mode = st.selectbox("Averaging (Precision/Recall/F1):", ["weighted", "macro"], index=0)
        metric_choice = st.selectbox(
            "Metrică best model:",
            ["Accuracy", f"F1_{avg_mode}", f"Precision_{avg_mode}", f"Recall_{avg_mode}", "ROC_AUC (binary)"],
            index=0
        )
    else:
        metric_choice = st.selectbox("Metrică best model:", ["RMSE", "MAE", "R2"], index=0)

    train_btn = st.button("Train")

    def build_model(name, cfg):
        if task == "Classification":
            if name == "Logistic Regression":
                # solver auto ok pt majoritatea
                return LogisticRegression(**cfg)
            if name == "Random Forest":
                return RandomForestClassifier(**cfg, random_state=int(random_state))
            if name == "SVM (SVC)":
                return SVC(**cfg, probability=True)
            if name == "KNN":
                return KNeighborsClassifier(**cfg)
            if name == "Gradient Boosting":
                return GradientBoostingClassifier(**cfg, random_state=int(random_state))
        else:
            if name == "Linear Regression":
                return LinearRegression()
            if name == "Ridge":
                return Ridge(**cfg, random_state=int(random_state))
            if name == "Lasso":
                return Lasso(**cfg, random_state=int(random_state))
            if name == "Random Forest":
                return RandomForestRegressor(**cfg, random_state=int(random_state))
            if name == "SVR":
                return SVR(**cfg)
            if name == "Gradient Boosting":
                return GradientBoostingRegressor(**cfg, random_state=int(random_state))
        raise ValueError("Model necunoscut")

    if train_btn:
        rows = []
        trained = {}

        # definim pipeline "bază"
        # (outliers -> preprocess -> selectk -> model)
        outlier_step = []
        if use_outlier_clip and len(num_cols_ml) > 0:
            outlier_step = [("outliers", IQRClipper(cols=num_cols_ml, factor=1.5))]

        for name in chosen:
            model = build_model(name, model_cfg.get(name, {}))

            steps = []
            steps += outlier_step
            steps.append(("preprocess", preprocessor))
            if selector is not None:
                steps.append(("selectk", selector))
            steps.append(("model", model))

            pipe = Pipeline(steps=steps)

            pipe.fit(X_train, y_train)

            # evaluare pe TEST (cerință)
            y_pred = pipe.predict(X_test)

            if task == "Classification":
                acc = accuracy_score(y_test, y_pred)

                avg = avg_mode
                prec, rec, f1, _ = precision_recall_fscore_support(
                    y_test, y_pred, average=avg, zero_division=0
                )

                # ROC-AUC doar pt binary + predict_proba disponibil
                roc_auc = np.nan
                try:
                    if pd.Series(y_test).nunique() == 2:
                        proba = pipe.predict_proba(X_test)[:, 1]
                        roc_auc = roc_auc_score(y_test, proba)
                except Exception:
                    pass

                rows.append({
                    "Model": name,
                    "Accuracy": acc,
                    f"Precision_{avg}": prec,
                    f"Recall_{avg}": rec,
                    f"F1_{avg}": f1,
                    "ROC_AUC (binary)": roc_auc,
                })

                trained[name] = {
                    "pipeline": pipe,
                    "y_pred": y_pred,
                    "cm": confusion_matrix(y_test, y_pred)
                }

            else:
                mae = mean_absolute_error(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                rmse = float(np.sqrt(mse))
                r2 = r2_score(y_test, y_pred)

                rows.append({
                    "Model": name,
                    "MAE": mae,
                    "MSE": mse,
                    "RMSE": rmse,
                    "R2": r2,
                })

                trained[name] = {"pipeline": pipe, "y_pred": y_pred}

        results_df = pd.DataFrame(rows)
        st.session_state["ml_results"] = results_df
        st.session_state["ml_trained"] = trained
        st.session_state["ml_task"] = task
        st.session_state["ml_metric_choice"] = metric_choice
        st.success("Training + evaluare completă pe test.")

    # ----------------------------
    # Partea 5 — Evaluare + Comparație
    # ----------------------------
    if "ml_results" in st.session_state:
        st.subheader("Comparative Results (Test)")
        results_df = st.session_state["ml_results"].copy()
        st.dataframe(results_df, use_container_width=True)

        task_saved = st.session_state.get("ml_task", task)
        metric_choice_saved = st.session_state.get("ml_metric_choice", metric_choice)

        # Best model
        if task_saved == "Classification":
            # metricile mai mari sunt mai bune
            if metric_choice_saved in results_df.columns and results_df[metric_choice_saved].notna().any():
                best_idx = results_df[metric_choice_saved].astype(float).idxmax()
            else:
                best_idx = results_df["Accuracy"].astype(float).idxmax()
        else:
            # RMSE/MAE/MSE mai mic e mai bun, R2 mai mare e mai bun
            if metric_choice_saved in ["RMSE", "MAE", "MSE"]:
                best_idx = results_df[metric_choice_saved].astype(float).idxmin()
            else:
                best_idx = results_df["R2"].astype(float).idxmax()

        best_name = results_df.loc[best_idx, "Model"]
        st.info(f"🏆 Best model (după **{metric_choice_saved}**): **{best_name}**")

        # Vizualizări cerute (confusion matrix + ROC pentru clasificare)
        if task_saved == "Classification":
            st.subheader("Confusion Matrix (Best model)")
            cm = st.session_state["ml_trained"][best_name]["cm"]
            st.plotly_chart(
                px.imshow(cm, text_auto=True, title=f"Confusion Matrix — {best_name}"),
                use_container_width=True
            )

            # ROC curve doar dacă binary + proba disponibilă
            try:
                if pd.sSeries(y_test).nunique() == 2:
                    pipe = st.session_state["ml_trained"][best_name]["pipeline"]
                    proba = pipe.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, proba)
                    roc_df = pd.DataFrame({"FPR": fpr, "TPR": tpr})
                    st.plotly_chart(
                        px.line(roc_df, x="FPR", y="TPR", title=f"ROC Curve — {best_name}"),
                        use_container_width=True
                    )
            except Exception:
                st.caption("ROC indisponibil (nu e binary sau modelul nu are predict_proba).")
