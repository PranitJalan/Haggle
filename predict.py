# %%
import pandas as pb
import numpy
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_log_error
table = pb.read_csv("train.csv")
test = pb.read_csv("test.csv")
pb.set_option('display.max_columns', None)


answers = numpy.log1p(table["hours_spent"])
raw_value = table["hours_spent"]
project_ids = test["project_id"]

table = table.drop(columns=["hours_spent", "hours_bucket", "log_hours", "project_id"])
test = test.drop(columns="project_id")
# %%
category = (pb.get_dummies(table["project_category"])).astype("float64")
table = pb.concat([table, category], axis=1)
category = (pb.get_dummies(test["project_category"])).astype("float64")
test = pb.concat([test, category], axis=1)
test  = test.reindex(columns=table.columns, fill_value=0)
table = table.drop(columns="other")
test  = test.drop(columns="other")


# %%
category = (pb.get_dummies(table["commit_cadence"])).astype("float64")
table = pb.concat([table, category], axis=1)
category = (pb.get_dummies(test["commit_cadence"])).astype("float64")
test = pb.concat([test, category], axis=1)

# %%
category = (pb.get_dummies(table["primary_language"])).astype("float64")
table = pb.concat([table, category], axis=1)
category = (pb.get_dummies(test["primary_language"])).astype("float64")
test = pb.concat([test, category], axis=1)
test  = test.reindex(columns=table.columns, fill_value=0)
table = table.drop(columns="other")
test = test.drop(columns="other")
table = table.drop(columns="none")
test = test.drop(columns="none")

# %%
category = (pb.get_dummies(table["framework"])).astype("float64")
table = pb.concat([table, category], axis=1)
category = (pb.get_dummies(test["framework"])).astype("float64")
test = pb.concat([test, category], axis=1)

# %%

test  = test.reindex(columns=table.columns, fill_value=0)
column_names = table.select_dtypes(include="string").columns.to_list()

# %%
for column_name in table.select_dtypes(include=["object", "bool"], exclude="str"):
    table[column_name] = table[column_name].astype("float64")
    test[column_name] = test[column_name].astype("float64")

# %%



for column_name in column_names:
    table[column_name] = table[column_name].fillna("Missing").astype("object")
    test[column_name] = test[column_name].fillna("Missing").astype("object")


# %%

test  = test.reindex(columns=table.columns, fill_value=0)

# %%
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=30
)
local = numpy.zeros(len(table))
answer = numpy.zeros(len(test))
for train_idx, test_idx in kf.split(table):
    model = CatBoostRegressor(
        l2_leaf_reg=5.0,
        random_state=30,
        verbose=False
    )
    model.fit(
        X=table.iloc[train_idx],
        y=answers[train_idx],
        cat_features=column_names,
        eval_set=(table.iloc[test_idx], answers[test_idx]),
        early_stopping_rounds=100

    )
    local[test_idx] = model.predict(table.iloc[test_idx])
    answer += model.predict(test) / 5
score = root_mean_squared_log_error(
    raw_value, numpy.clip(numpy.expm1(local), 0.1, 140.7)
)
answer = numpy.expm1(answer)
answer = numpy.clip(answer, 0.1, 140.7)
prediction = pb.DataFrame({
    "project_id": project_ids,
    "hours_spent" : answer
})
prediction.to_csv("predictions.csv", index=False)


# %%
score
#table.columns


