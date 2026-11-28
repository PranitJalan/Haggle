# %%
import pandas as pb
import numpy
from catboost import CatBoostRegressor

table = pb.read_csv("train.csv")
test = pb.read_csv("test.csv")

# %%
answers = numpy.log1p(table["hours_spent"])
project_ids = test["project_id"]

table = table.drop(columns=["hours_spent", "hours_bucket", "log_hours", "project_id"])
test = test.drop(columns="project_id")

column_names = table.select_dtypes(include="string").columns.to_list()

for column_name in table.select_dtypes(include=["object", "bool"], exclude="str"):
    table[column_name] = table[column_name].astype("float64")
    test[column_name] = test[column_name].astype("float64")
for column_name in column_names:
    table[column_name] = table[column_name].fillna("Missing").astype("object")
    test[column_name] = test[column_name].fillna("Missing").astype("object")


# %%
model = CatBoostRegressor(
    verbose=False,
    random_seed=30,
)
model.fit(table, answers, cat_features=column_names)
answer = model.predict(test)
answer = numpy.expm1(answer)
answer = numpy.clip(answer, 0.1, 140.7)
prediction = pb.DataFrame({
    "project_id": project_ids,
    "hours_spent" : answer
})
prediction.to_csv("predictions.csv", index=False)
print(prediction)


