# %%
import pandas as pb
import numpy
from xgboost import XGBRegressor
table = pb.read_csv("train.csv")
test = pb.read_csv("test.csv")
answers = numpy.log1p(table["hours_spent"])
table = table.drop(columns=["hours_spent", "hours_bucket", "log_hours", "project_id"])
column_names = table.select_dtypes(include="string").columns.to_list()
for column_name in column_names:
    table[column_name] = table[column_name].astype("category")
    test[column_name] = test[column_name].astype(table[column_name].dtype)
for column_name in test.select_dtypes(include="object").columns:
    test[column_name] = test[column_name].astype("float64")
column_names = table.select_dtypes(include="object").columns.to_list()
for column_name in column_names:
    table[column_name] = table[column_name].astype("float64")
    test[column_name] = test[column_name].astype("float64")


# %%
project_ids = test["project_id"]
test = test.drop(columns="project_id")

# %%
model = XGBRegressor(
    enable_categorical=True,
    tree_method="hist",
    random_state=30,
    n_jobs=-1
)
model.fit(X=table, y=answers)
answer = model.predict(X=test)
answer = numpy.expm1(answer)
answer = numpy.clip(answer, 0.1, 140.7)
prediction = pb.DataFrame({
    "project_id": project_ids,
    "hours_spent" : answer
})
prediction.to_csv("predictions.csv", index=False)


