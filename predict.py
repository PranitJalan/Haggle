# %%
import pandas as pb
import numpy
from lightgbm import LGBMRegressor, early_stopping
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_log_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer

# %%
table = pb.read_csv("train.csv")
test = pb.read_csv("test.csv")

answers = numpy.log1p(table["hours_spent"])
raw_value = table["hours_spent"]
project_ids = test["project_id"]

table = table.drop(columns=["hours_spent", "hours_bucket", "log_hours", "project_id"])
test = test.drop(columns="project_id")


# %%
column_names = table.select_dtypes(include="string").columns.to_list()
column_numbers = []
for column in table.columns:
    if column not in column_names:
        column_numbers.append(column)

# %%
for column_name in table.select_dtypes(include=["object", "bool"], exclude="str"):
    table[column_name] = table[column_name].astype("float64")
    test[column_name] = test[column_name].astype("float64")


table_lgb = table.copy()
test_lgb = test.copy()

for column_name in column_names:
    table[column_name] = table[column_name].fillna("Missing").astype("object")
    test[column_name] = test[column_name].fillna("Missing").astype("object")
    table_lgb[column_name] = table_lgb[column_name].astype("category")
    test_lgb[column_name] = test_lgb[column_name].astype(table_lgb[column_name].dtype)

# %%
splits = 5
kf = KFold(
    n_splits=splits,
    shuffle=True,
    random_state=30
)
answers_tab = numpy.load("local_tab.npy")

local = numpy.zeros(len(table))
answer = numpy.zeros(len(test))

local_ridge = numpy.zeros(len(table))
answer_ridge = numpy.zeros(len(test))

local_lgb =  numpy.zeros(len(table))
answer_lgb = numpy.zeros(len(test))

local_tab = numpy.zeros(len(table))
answer_tab = numpy.zeros(len(test))


# %%

for train_idx, test_idx in kf.split(table):
    # catBOost
    model = CatBoostRegressor(
        iterations=2000,
        l2_leaf_reg=5.0,
        random_state=30,
        verbose=True,
        one_hot_max_size=10,
        learning_rate=0.03
    )
    model.fit(
        X=table.iloc[train_idx],
        y=answers[train_idx],
        cat_features=column_names,
        eval_set=(table.iloc[test_idx], answers[test_idx]),
        early_stopping_rounds=100

    )
    local[test_idx] = model.predict(table.iloc[test_idx])
    answer += model.predict(test) / splits
    #ridge
    pipe_for_nums = Pipeline(steps=[
    ("filler", SimpleImputer(strategy="median")),
    ("logs", FunctionTransformer(numpy.log1p)),
    ("scaling", StandardScaler()),
    ])

    two_columns = ColumnTransformer([
        ("numbers", pipe_for_nums, column_numbers),
        ("category", OneHotEncoder(handle_unknown="ignore"), column_names)
    ]) 

    final_ridge = Pipeline([
        ("feature_enginnerring", two_columns),
        ("the_ai", Ridge(alpha=50.0))
    ])
    final_ridge.fit(table.iloc[train_idx], answers[train_idx])
    local_ridge[test_idx] = final_ridge.predict(table.iloc[test_idx])
    answer_ridge += final_ridge.predict(test) / splits

    #lightgbm
    model = LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.01,
        num_leaves=61,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=30,
        n_jobs=-1,
        verbostity=-1
    )
    model.fit(
        X=table_lgb.iloc[train_idx],
        y=answers[train_idx],
        eval_set=[(table_lgb.iloc[test_idx], answers[test_idx])],
        callbacks=[early_stopping(stopping_rounds=100, verbose=True)]
    )

    local_lgb[test_idx] = model.predict(table_lgb.iloc[test_idx])
    answer_lgb += model.predict(test_lgb) / splits

    model = CatBoostRegressor(
        iterations=2000,
        l2_leaf_reg=5.0,
        random_state=30,
        verbose=True,
        one_hot_max_size=10,
        learning_rate=0.03
    )
    model.fit(
        X=table.iloc[train_idx],
        y=answers_tab[train_idx],
        cat_features=column_names,
        eval_set=(table.iloc[test_idx], answers_tab[test_idx]),
        early_stopping_rounds=100

    )
    local_tab[test_idx] = model.predict(table.iloc[test_idx])
    answer_tab += model.predict(test) / splits
   

# %%
train_predictions = numpy.column_stack([local, local_lgb, local_ridge, local_tab])
test_predictions = numpy.column_stack([answer, answer_lgb, answer_ridge, answer_tab])


blend_local = numpy.zeros(len(table))
blend_answer = numpy.zeros(len(test))

for train_idx, test_idx in kf.split(train_predictions):
    blender = Ridge(alpha=10, positive=True, fit_intercept=False)
    blender.fit(train_predictions[train_idx], answers.iloc[train_idx])
    
    blend_local[test_idx] = blender.predict(train_predictions[test_idx])
    blend_answer += blender.predict(test_predictions) / splits
    print(blender.coef_)

score_tab = root_mean_squared_log_error(
    raw_value, numpy.clip(numpy.expm1(local_tab), 0.1, 140.7))
score_lgb = root_mean_squared_log_error(
    raw_value, numpy.clip(numpy.expm1(local_lgb), 0.1, 140.7))
score_cat_boost = root_mean_squared_log_error(
    raw_value, numpy.clip(numpy.expm1(local), 0.1, 140.7))

score_ridge = root_mean_squared_log_error(
    raw_value, numpy.clip(numpy.expm1(local_ridge), 0.1, 140.7))

score = root_mean_squared_log_error(
    raw_value, numpy.clip(numpy.expm1(blend_local), 0.1, 140.7))


blend_answer = numpy.expm1(blend_answer)
blend_answer = numpy.clip(blend_answer, 0.1, 140.7)
prediction = pb.DataFrame({
    "project_id": project_ids,
    "hours_spent" : blend_answer
})
prediction.to_csv("predictions.csv", index=False)

# %%
print(score_lgb)
print(score_cat_boost)
print(score_ridge)
print(score_tab)
print(score)


